"""
A FinQA SFT LoRA measured on ViNumQA dev.

The adapter (Qwen/Qwen3-4B-Instruct-2507, LoRA r=16) was trained on English FinQA with
oracle evidence by kaggle/ace-finqa-sft-lora-step3.ipynb. ViNumQA has no gold evidence,
so here it gets the whole page in the notebook's "full" layout (Text / Table), and three
kNN examples from ViNumQA train in the notebook's example format. Prompt text, example
format and table rendering are copied from kaggle/archive (finqa_prompt.py,
build_sft_data.py, ace_finqa/prompting.py).

Variants: base (no adapter), sft, sft_repair (sft + one repair turn for programs that do
not run; the adapter never saw that turn in training).

    out/  <variant>.json, sft_eval.json, report.md
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .data import DATA_DIR, load_split
from .dsl import ea_match, execute, extract_program, pa_match, why_rejected
from .evaluate import mcnemar, write_json
from .retrieval import ExampleBank

ADAPTER_REPO = "DanielPK1412/finqa-sft-qwen3-4b-seed1-lora"   # root = checkpoint-80
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_NEW_TOKENS = 128                                          # as in the notebook's evaluation

# ---- copied from kaggle/archive/finqa_prompt.py -------------------------------------------------
STRATEGIES = [
    "RATIO", "PCT_CHANGE", "DIFF", "SUM", "AVERAGE", "SHARE_OF_SUM",
    "RATIO_SCALED", "SCALE", "TABLE_AGG", "COMPARE", "MULTI_STEP", "OTHER",
]  # fmt: skip

SYSTEM_TEMPLATE = """You write FinQA DSL programs that answer questions about financial reports.
Operations: add, subtract, multiply, divide, exp, greater(a, b) -> yes/no,
table_max / table_min / table_sum / table_average(row_label, none).
Arguments: numbers from the context, #N = result of step N (0-based), const_1 ... const_10,
const_12, const_100, const_1000, const_10000, const_100000, const_1000000, const_1000000000,
const_m1. Steps are flat and comma-separated, never nested. Answers are decimals (0.41, not 41).
Reply with exactly two lines:
Strategy: <one of {labels}>
Program: <program>

Rules:
{rules}"""

REPAIR_MESSAGE = """The program could not be executed: {reason}
Write a corrected answer in the same two-line format."""


def build_messages(question: str, context: str, rules=(), examples: str = "") -> list[dict]:
    system = SYSTEM_TEMPLATE.format(
        labels=", ".join(STRATEGIES), rules="\n".join(rules) if rules else "(none)"
    )
    shown = f"Solved examples:\n{examples}\n\n" if examples else ""
    user = f"{shown}Context:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---- copied from kaggle/archive/build_sft_data.py -----------------------------------------------
STEP_RE = re.compile(r"(add|subtract|multiply|divide|greater|exp|table_\w+)\s*\(([^()]*)\)", re.I)


def program_steps(program: str) -> list[tuple[str, str, str]]:
    steps = []
    for operation, arguments in STEP_RE.findall(program or ""):
        left, right = ([part.strip().lower() for part in arguments.split(",")] + ["", ""])[:2]
        steps.append((operation.lower(), left, right))
    return steps


def parent_strategy(program: str) -> str:
    steps = program_steps(program)
    ops = [step[0] for step in steps]
    if not ops:
        return "NONE"
    if any(op.startswith("table_") for op in ops):
        return "TABLE_AGG"
    if len(ops) >= 3 and not all(op == "add" for op in ops[:-1]):
        return "MULTI_STEP"
    single = {"greater": "COMPARE", "divide": "RATIO", "subtract": "DIFF", "multiply": "SCALE"}
    if len(ops) == 1 and ops[0] in single:
        return single[ops[0]]
    if all(op == "add" for op in ops):
        return "SUM"
    if ops == ["subtract", "divide"] and steps[1][1] == "#0" and steps[1][2] == steps[0][2]:
        return "PCT_CHANGE"
    if ops == ["divide", "subtract"] and steps[1][1:] == ("#0", "const_1"):
        return "PCT_CHANGE"
    if all(op == "add" for op in ops[:-1]) and ops[-1] == "divide":
        return "AVERAGE" if steps[-1][2].startswith("const_") else "SHARE_OF_SUM"
    if len(ops) == 2 and set(ops) <= {"multiply", "divide"}:
        return "RATIO_SCALED"
    return "OTHER"


def format_examples(hits) -> str:
    return "\n\n".join(
        f"Example {j}\nQuestion: {ex.question}\nStrategy: {parent_strategy(ex.program)}\n"
        f"Program: {ex.program}"
        for j, ex in enumerate(hits, 1)
    )


# ---- copied from kaggle/archive/ace_finqa/prompting.py ("full" context) --------------------------
def table_to_markdown(table) -> str:
    if not table:
        return ""
    width = max((len(row) for row in table), default=0)
    if width == 0:
        return ""
    rows = [[str(c).replace("$", "").replace(",", "").strip() for c in row] + [""] * (width - len(row))
            for row in table]
    return "\n".join(" | ".join(row) for row in [rows[0], ["---"] * width, *rows[1:]])


def full_context(raw: dict) -> str:
    pre = " ".join(str(v) for v in raw.get("pre_text", [])).strip()
    post = " ".join(str(v) for v in raw.get("post_text", [])).strip()
    text = " ".join(p for p in (pre, post) if p).strip()
    table = table_to_markdown(raw.get("table", []))
    parts = ([f"Text: {text}"] if text else []) + ([f"Table:\n{table}"] if table else [])
    return "\n".join(parts)


# ---- evaluation ------------------------------------------------------------------------------------
REPAIR_REASONS = {
    "no_program": "no 'Program:' line was found.",
    "nested": "an operation is nested inside another; write flat steps joined with #N.",
    "reference": "a #N refers to a step that does not exist yet (step i may only use #N with N < i).",
    "table": "the row label given to table_* matches no row; copy the first cell of a table row exactly.",
    "other": "wrong syntax, wrong number of arguments, a non-number argument, or a division by zero.",
}
STRATEGY_LINE = re.compile(r"^\s*Strategy:\s*([A-Z_]+)\s*$", re.M)


def score(item, raw: str) -> dict:
    program = extract_program(raw)
    value = execute(program, item.table) if program else None
    said = STRATEGY_LINE.search(raw or "")
    return {"qid": item.qid, "program": program, "value": value, "ea": ea_match(value, item.gold_val),
            "pa": pa_match(program, item.program), "raw": raw,
            "two_lines": bool(said) and bool(re.search(r"^\s*Program:", raw or "", re.M)),
            "plan_ok": parent_strategy(program or "") == parent_strategy(item.program),
            "said_plan": said.group(1) if said else None, "repaired": False}


def summarize(recs: list[dict]) -> dict:
    def part(rs):
        n = len(rs) or 1
        return {"n": len(rs), "ea": sum(r["ea"] for r in rs) / n, "pa": sum(r["pa"] for r in rs) / n}

    n = len(recs) or 1
    return {**part(recs), "finqa": part([r for r in recs if not r["qid"].startswith("masvn")]),
            "masvn": part([r for r in recs if r["qid"].startswith("masvn")]),
            "no_program": sum(not r["program"] for r in recs), "not_run": sum(r["value"] is None for r in recs),
            "two_line_format": sum(r["two_lines"] for r in recs) / n,
            "plan_accuracy": sum(r["plan_ok"] for r in recs) / n, "repaired": sum(r["repaired"] for r in recs)}


def render(rows: list[dict]) -> str:
    lines = ["# FinQA SFT LoRA on ViNumQA dev (full page context, 3 kNN examples from ViNumQA train)", "",
             f"Base {BASE_MODEL}, adapter {ADAPTER_REPO}, greedy, {MAX_NEW_TOKENS} new tokens.", "",
             "| Variant | EA | PA | EA FinQA-vi | EA masvn | ΔEA vs base (p) | Not run | 2-line format | Plan acc. |",
             "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        d = r.get("vs_base")
        delta = f"{100 * d['ea']:+.2f} ({d['p_value']:g})" if d else "-"
        lines.append(f"| {r['name']} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | {100 * r['finqa']['ea']:.2f} | "
                     f"{100 * r['masvn']['ea']:.2f} | {delta} | {r['not_run']} | "
                     f"{100 * r['two_line_format']:.0f}% | {100 * r['plan_accuracy']:.1f} |")
    return "\n".join(lines) + "\n"


def run_sft_eval(out_dir: str, model, limit: int = 0, commit=None, data_dir: Path = DATA_DIR) -> str:
    """model: prompt(messages, thinking) and generate(prompts, max_tokens, temperature, lora=None)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raws = json.loads((Path(data_dir) / "dev.json").read_text(encoding="utf-8"))
    items = load_split("dev", data_dir)
    bank = ExampleBank(load_split("train", data_dir), 3)
    if limit:
        raws, items = raws[:limit], items[:limit]
    assert all(str(r.get("id")) == it.qid for r, it in zip(raws, items))
    messages = [build_messages(it.question, full_context(r), [], format_examples(bank.nearest(it)))
                for r, it in zip(raws, items)]
    prompts = [model.prompt(m, False) for m in messages]

    rows, by_name = [], {}

    def finish(name, recs, t0):
        row = {"name": name, **summarize(recs), "minutes": round((time.time() - t0) / 60, 1)}
        if name != "base":
            m = mcnemar([r["ea"] for r in recs], [r["ea"] for r in by_name["base"]])
            row["vs_base"] = dict(m, ea=row["ea"] - rows[0]["ea"])
        by_name[name] = recs
        rows.append(row)
        write_json(out / f"{name}.json", recs)
        write_json(out / "sft_eval.json", rows)
        (out / "report.md").write_text(render(rows), encoding="utf-8")
        print(render(rows).splitlines()[-1], flush=True)
        if commit:
            commit()

    for name, lora in (("base", None), ("sft", "sft")):
        t0 = time.time()
        outs = model.generate(prompts, MAX_NEW_TOKENS, 0.0, lora=lora)
        finish(name, [score(it, o[0]) for it, o in zip(items, outs)], t0)

    t0 = time.time()
    recs = [dict(r) for r in by_name["sft"]]
    todo = [i for i, r in enumerate(recs) if r["value"] is None]
    if todo:
        fix = [model.prompt(messages[i] + [
            {"role": "assistant", "content": recs[i]["raw"].strip() or "(empty)"},
            {"role": "user", "content": REPAIR_MESSAGE.format(reason=REPAIR_REASONS[why_rejected(recs[i]["program"])])},
        ], False) for i in todo]
        for i, o in zip(todo, model.generate(fix, MAX_NEW_TOKENS, 0.0, lora="sft")):
            new = score(items[i], o[0])
            if new["value"] is not None:
                recs[i] = dict(new, raw=recs[i]["raw"] + "\n=== REPAIR ===\n" + o[0], repaired=True)
    finish("sft_repair", recs, t0)
    report = render(rows)
    print("\n" + report)
    return report


# ---- benchmark: the adapter with its best setup on several datasets ------------------------------
def oracle_context(raw: dict) -> str:
    """build_sft_data.oracle_context: gold text facts + header and gold table rows; table_0 references
    dropped; the whole page when nothing usable is cited."""
    gold = dict((raw.get("qa") or {}).get("gold_inds") or {})
    table = raw.get("table") or []
    texts = [str(v).strip() for k, v in gold.items() if str(k).startswith("text_")]
    ids = sorted({int(str(k).split("_", 1)[1]) for k in gold if str(k).startswith("table_")})
    ids = [i for i in ids if 0 < i < len(table)]
    parts = (["Text: " + " ".join(t for t in texts if t)] if texts else []) + (
        [f"Table:\n{table_to_markdown([table[0]] + [table[i] for i in ids])}"] if ids else [])
    return "\n".join(parts) if parts else full_context(raw)


BENCH_TASKS = [
    {"name": "vinumqa_dev", "data": "", "split": "dev", "context": "full"},
    {"name": "finqa_dev_oracle", "data": "finqa", "split": "dev", "context": "oracle"},  # = the model card setup
    {"name": "finqa_dev", "data": "finqa", "split": "dev", "context": "full"},
    {"name": "finqa_test", "data": "finqa", "split": "test", "context": "full"},
]


def run_sft_bench(out_dir: str, model, tasks=None, samples: int = 5, temperature: float = 0.7, limit: int = 0,
                  commit=None, data_root: Path = DATA_DIR.parent) -> str:
    """For each task: sft greedy, + repair, + self-consistency (samples answers, majority vote on the value)."""
    from .generator import vote

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks or BENCH_TASKS:
        t0 = time.time()
        data_dir = data_root / (task["data"] or "data")
        raws = json.loads((data_dir / f"{task['split']}.json").read_text(encoding="utf-8"))
        items = load_split(task["split"], data_dir)
        if limit:
            raws, items = raws[:limit], items[:limit]
        assert all(str(r.get("id")) == it.qid for r, it in zip(raws, items))
        bank = ExampleBank(load_split("train", data_dir), 3)
        ctx = oracle_context if task["context"] == "oracle" else full_context
        messages = [build_messages(it.question, ctx(r), [], format_examples(bank.nearest(it)))
                    for r, it in zip(raws, items)]
        prompts = [model.prompt(m, False) for m in messages]
        greedy = [score(it, o[0]) for it, o in zip(items, model.generate(prompts, MAX_NEW_TOKENS, 0.0, lora="sft"))]
        repaired = [dict(r) for r in greedy]
        todo = [i for i, r in enumerate(repaired) if r["value"] is None]
        if todo:
            fix = [model.prompt(messages[i] + [
                {"role": "assistant", "content": repaired[i]["raw"].strip() or "(empty)"},
                {"role": "user", "content": REPAIR_MESSAGE.format(
                    reason=REPAIR_REASONS[why_rejected(repaired[i]["program"])])}], False) for i in todo]
            for i, o in zip(todo, model.generate(fix, MAX_NEW_TOKENS, 0.0, lora="sft")):
                new = score(items[i], o[0])
                if new["value"] is not None:
                    repaired[i] = dict(new, raw=repaired[i]["raw"] + "\n=== REPAIR ===\n" + o[0], repaired=True)
        k = samples - 1
        sampled = model.generate([p for p in prompts for _ in range(k)], MAX_NEW_TOKENS, temperature, lora="sft")
        voted = []
        for j, (it, r) in enumerate(zip(items, repaired)):
            cands = [(r["program"], r["value"], True)]
            for raw, _, _ in sampled[j * k:(j + 1) * k]:
                program = extract_program(raw)
                cands.append((program, execute(program, it.table) if program else None, False))
            program, value, votes = vote(cands)
            v = dict(r, votes=votes)
            if program != r["program"]:
                v.update(program=program, value=value, ea=ea_match(value, it.gold_val), pa=pa_match(program, it.program),
                         plan_ok=parent_strategy(program or "") == parent_strategy(it.program))
            voted.append(v)
        for variant, recs in (("greedy", greedy), ("repair", repaired), (f"repair_sc{samples}", voted)):
            name = f"{task['name']}_{variant}"
            write_json(out / f"{name}.json", recs)
            row = {"name": name, "task": task, **summarize(recs)}
            if variant != "greedy":
                row["vs_base"] = dict(mcnemar([r["ea"] for r in recs], [r["ea"] for r in greedy]),
                                      ea=row["ea"] - sum(r["ea"] for r in greedy) / len(greedy))
            rows.append(row)
        rows[-1]["minutes"] = round((time.time() - t0) / 60, 1)
        write_json(out / "sft_bench.json", rows)
        report = render_bench(rows, samples)
        (out / "report.md").write_text(report, encoding="utf-8")
        print("\n".join(report.splitlines()[-3:]), flush=True)
        if commit:
            commit()
    return render_bench(rows, samples)


def render_bench(rows: list[dict], samples: int) -> str:
    lines = ["# FinQA SFT LoRA (checkpoint-80) benchmark", "",
             f"Base {BASE_MODEL} + {ADAPTER_REPO}; its own two-line prompt, 3 kNN examples from the dataset's "
             f"train split, greedy; repair = one repair turn; sc = {samples} answers (greedy + {samples - 1} at "
             "temperature 0.7), majority vote on the executed value. ΔEA is against greedy.", "",
             "| Run | n | EA | PA | ΔEA vs greedy (p) | Not run | Plan acc. |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        d = r.get("vs_base")
        delta = f"{100 * d['ea']:+.2f} ({d['p_value']:g})" if d else "-"
        lines.append(f"| {r['name']} | {r['n']} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | {delta} | "
                     f"{r['not_run']} | {100 * r['plan_accuracy']:.1f} |")
    return "\n".join(lines) + "\n"
