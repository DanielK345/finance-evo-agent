"""
executor/rsc.py - Retrieve-Solve-Check: how one question is answered when
Strategy.solver.kind == "rsc".

retrieve  k nearest train questions (Strategy.retrieval_config);
solve     greedy answer: short analysis, then a DSL program;
check     a program that does not run is rewritten once, told why;
vote      adaptive self-consistency: sample `early_stop` answers and draw the rest
          only for the questions where one of them differs from the greedy value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.evaluator.metrics import ea_match, execute, extract_program, why_rejected
from src.strategy.models import Strategy

from .retrieval import train_bank
from .rsc_prompt import build_messages, repair_turns


@dataclass
class Solved:
    program: Optional[str]
    value: Optional[float]
    raw_output: str
    input_tokens: int
    output_tokens: int
    calls: int = 1


def vote(cands: list[tuple]) -> tuple:
    """
    cands: (program, value, is_greedy). Majority vote on the value (EA tolerance); a tie goes to the
    group holding the greedy answer, whose program is then kept; otherwise the group's most common
    program. Returns (program, value, group sizes). With no runnable candidate: the greedy one.
    """
    groups: list[list] = []
    for program, value, greedy in cands:
        if value is None:
            continue
        group = next((g for g in groups if ea_match(value, g[0][1])), None)
        if group is None:
            groups.append(group := [])
        group.append((program, value, greedy))
    greedy = next(c for c in cands if c[2])
    if not groups:
        return greedy[0], greedy[1], []
    best = max(groups, key=lambda g: (len(g), any(m[2] for m in g)))
    sizes = sorted((len(g) for g in groups), reverse=True)
    if any(m[2] for m in best):
        return greedy[0], greedy[1], sizes
    programs = [m[0] for m in best]
    program = max(programs, key=programs.count)
    return program, next(m[1] for m in best if m[0] == program), sizes


def _run(text: str, table) -> tuple:
    program = extract_program(text)
    return program, execute(program, table) if program else None


def solve(strategy: Strategy, rows: list[dict], model, bank=None) -> list[Solved]:
    """rows: flat dataset rows (id, context, question, table). model: format_chat + generate_texts."""
    if not rows:
        return []
    cfg, retrieval = strategy.solver, strategy.retrieval_config
    if retrieval.enabled and bank is None:
        bank = train_bank()
    messages = [
        build_messages(
            r.get("context") or "", r.get("question") or "",
            bank.block(r.get("question") or "", str(r.get("id", i)), retrieval.top_k) if retrieval.enabled else "",
            strategy.prompt_template,
        )
        for i, r in enumerate(rows)
    ]
    prompts = [model.format_chat(m) for m in messages]
    tables = [r.get("table") or [] for r in rows]

    solved = []
    for (text, tin, tout), table in zip(model.generate_texts(prompts, cfg.max_new_tokens, 0.0), tables):
        solved.append(Solved(*_run(text, table), text, tin, tout))

    failed = [i for i, s in enumerate(solved) if s.value is None] if cfg.repair else []
    if failed:
        retries = [model.format_chat(messages[i] + repair_turns(solved[i].program, why_rejected(solved[i].program)))
                   for i in failed]
        for i, (text, tin, tout) in zip(failed, model.generate_texts(retries, cfg.max_new_tokens, 0.0)):
            s = solved[i]
            s.input_tokens, s.output_tokens, s.calls = s.input_tokens + tin, s.output_tokens + tout, s.calls + 1
            program, value = _run(text, tables[i])
            if value is not None:                               # otherwise keep the original answer
                s.program, s.value = program, value
                s.raw_output += "\n\n=== SỬA ===\n" + text

    if cfg.samples > 1:
        _vote(cfg, prompts, tables, solved, model)
    return solved


def _vote(cfg, prompts, tables, solved: list[Solved], model) -> None:
    k = cfg.samples - 1
    first = cfg.early_stop if 0 < cfg.early_stop < k else k
    drawn: list[list] = [[] for _ in prompts]

    def draw(indices: list[int], n: int) -> None:
        if not indices or n <= 0:
            return
        outs = model.generate_texts([prompts[i] for i in indices for _ in range(n)], cfg.max_new_tokens,
                                    cfg.sample_temperature)
        for j, (text, tin, tout) in enumerate(outs):
            i = indices[j // n]
            s = solved[i]
            s.input_tokens, s.output_tokens, s.calls = s.input_tokens + tin, s.output_tokens + tout, s.calls + 1
            drawn[i].append(_run(text, tables[i]))

    draw(list(range(len(prompts))), first)
    split = [i for i, s in enumerate(solved)
             if s.value is None or not all(v is not None and ea_match(v, s.value) for _, v in drawn[i])]
    draw(split, k - first)
    for s, samples in zip(solved, drawn):
        s.program, s.value, _ = vote([(s.program, s.value, True)] + [(p, v, False) for p, v in samples])
