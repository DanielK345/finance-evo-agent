"""
ace/evoace.py — The outer EvoAgent loop around the inner ACE pass.

Variants (docs/innovations/EVOAGENT_ACE_COMBINED.md, 4.7):

    control  evaluate a scaffold with an empty playbook on dev (rollout step 2)
    B        freeze the scaffold, run one inner ACE pass, evaluate (steps 4-5)
    A        full EvoACE: AFO parent -> propose scaffold -> smoke test ->
             (demotion check) -> inner pass with the parent's playbook as a warm
             start -> dev eval + empty-playbook control -> outer reflection on
             TRAIN signals -> promotion of proven bullets (step 7)

Selection uses dev only; reflection uses train only; test is predicted once
by `evaluate_checkpoint(..., split="test")`.

Output directory (one per seed):

    manifest.json  config.yaml  run.log  history.jsonl
    iter_XXX_strategy.json  iter_XXX_eval_{dev,dev_ctrl,train}.json  iter_XXX_reflection.json
    ace/iter_XXX/  (steps, curator, reflector calls, maintenance, playbook, checkpoints)
    best/  evoace_proof.json  report.md  learning_curve.pdf  gen_cache.jsonl
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from src.data import _load_json_split
from src.evaluator.metrics import check_gold
from src.strategy.helpers import make_ace_scaffold_vi, make_seed_strategy, make_vinumqa_scaffold_vi
from src.strategy.main import StrategyHistory
from src.strategy.models import CoTFormat, Reflection, RetrievalConfig, Strategy

from .clusters import ClusterSet
from .config import EvoACEConfig, load_config
from .curator import Candidate, Curator
from .examples import ExampleBank
from .loop import InnerPass, split_train, stratified_slice
from .playbook import Playbook
from .reflector import API_BACKENDS, InnerReflector, build_demotion_prompt, check_api_key, reflector_model_name
from .report import mcnemar, render_report, standard_error
from .retrieval import BulletRetriever, make_embedder
from .runner import GenCache, Item, Prediction, Runner, items_from_rows, summarize

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def setup_run_logging(out_dir: Path, level: str = "INFO") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    log_path = str((out_dir / "run.log").resolve())
    if not any(getattr(h, "baseFilename", None) == log_path for h in root.handlers):
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    if not any(isinstance(h, logging.StreamHandler) and not hasattr(h, "baseFilename") for h in root.handlers):
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        root.addHandler(sh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _gpu_name() -> Optional[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def config_hash(cfg: EvoACEConfig) -> str:
    return hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:12]


def load_items(cfg: EvoACEConfig, clusters: ClusterSet, data_dir: Path = DATA_DIR):
    style = cfg.data.context_style
    train = items_from_rows(_load_json_split(data_dir / "train.json", style), clusters)
    dev = items_from_rows(_load_json_split(data_dir / "dev.json", style))
    test = items_from_rows(_load_json_split(data_dir / "test.json", style))
    if cfg.data.dev_size:
        import random
        rng = random.Random(cfg.run.seed)
        dev = list(dev)
        rng.shuffle(dev)
        dev = dev[: cfg.data.dev_size]
    return train, dev, test


def build_model(cfg: EvoACEConfig, items: list[Item]):
    if cfg.model.backend == "fake":
        from .fake import FakeModel

        logger.warning("Using the offline FAKE model: numbers from this run say nothing about the real model.")
        return FakeModel({it.question: it.gold_program for it in items if it.gold_program})
    if cfg.model.backend != "sglang":
        raise ValueError(f"Unknown model backend {cfg.model.backend!r}")
    from src.model.main import QwenInference

    model = QwenInference(
        model_name_or_path=cfg.model.name,
        max_new_tokens=cfg.model.max_new_tokens_cot,
        temperature=0.0,
        gpu_memory_utilization=cfg.model.gpu_memory_utilization,
        max_model_len=cfg.model.max_model_len,
    )
    model.load()
    return model


def make_example_bank(cfg: EvoACEConfig, train: list[Item]) -> Optional[ExampleBank]:
    g = cfg.generation
    if g.examples <= 0:
        return None
    bank = ExampleBank(train, k=g.examples, filter_noisy=g.examples_filter_noisy)
    logger.info("Example bank: %d train questions (%d noisy gold left out), k=%d", len(bank), bank.n_filtered, g.examples)
    return bank


def make_runner(cfg: EvoACEConfig, model, scaffold: Strategy, retriever: BulletRetriever,
                cache: Optional[GenCache], examples: Optional[ExampleBank] = None) -> Runner:
    """The one place a generator Runner is built (training, control, dev/test evaluation)."""
    g = cfg.generation
    return Runner(model, scaffold, retriever, cache=cache, max_new_tokens=g.max_new_tokens,
                  max_new_tokens_cot=cfg.model.max_new_tokens_cot, repetition_penalty=g.repetition_penalty,
                  reasoning=g.reasoning, max_new_tokens_brief=g.max_new_tokens_brief, temperature=g.temperature,
                  examples=examples, repair=g.repair)


def apply_retrieval_cfg(scaffold: Strategy, cfg: EvoACEConfig) -> Strategy:
    r = cfg.retrieval
    scaffold.retrieval_config = RetrievalConfig(
        enabled=True,
        top_k=scaffold.retrieval_config.top_k,
        similarity_threshold=scaffold.retrieval_config.similarity_threshold,
        max_bullets=r.max_bullets, tier1_max=r.tier1_max, tier1_included=r.tier1_included,
        tier2_included=r.tier2_included, tier2_per_section=r.tier2_per_section,
        w_semantic=r.w_semantic, w_bm25=r.w_bm25, w_value=r.w_value, w_fresh=r.w_fresh,
    )
    return scaffold


def make_scaffold(cfg: EvoACEConfig, scaffold_path: Optional[str] = None) -> Strategy:
    source = f"path:{scaffold_path}" if scaffold_path else cfg.scaffold.source
    if source == "ace_vi":
        s = make_ace_scaffold_vi()
    elif source == "vinumqa_vi":
        s = make_vinumqa_scaffold_vi()
    elif source == "seed":
        s = make_seed_strategy()
    elif source.startswith("path:"):
        s = Strategy.from_json(Path(source[5:]).read_text(encoding="utf-8"))
        s.metadata.extra = dict(s.metadata.extra, scaffold=f"file:{Path(source[5:]).name}")
    else:
        raise ValueError(f"Unknown scaffold source {source!r}")
    if cfg.scaffold.cot_format:
        s.cot_format = CoTFormat(cfg.scaffold.cot_format)
    s.metadata.iteration = 0
    s.metadata.dev_accuracy = None
    s.metadata.train_accuracy = None
    return apply_retrieval_cfg(s, cfg)


def clone_scaffold(parent: Strategy, iteration: int) -> Strategy:
    """A fresh copy with a new id (the plain harness reused the parent object; see its known bug)."""
    s = copy.deepcopy(parent)
    s.id = str(uuid.uuid4())
    s.metadata.parent_id = parent.id
    s.metadata.iteration = iteration
    s.metadata.dev_accuracy = None
    s.metadata.train_accuracy = None
    s.metadata.extra = {k: v for k, v in parent.metadata.extra.items() if k in ("scaffold", "layout")}
    s.metadata.extra["fallback_copy_of"] = parent.id
    return s


def _per_question(items: list[Item], preds: list[Prediction]) -> list[dict]:
    by = {it.qid: it for it in items}
    out = []
    for p in preds:
        it = by.get(p.qid)
        out.append({
            "question_id": p.qid,
            "question": it.question if it else "",
            "gold_answer": it.gold_program if it else "",
            "gold_val": it.gold_val if it else None,
            "predicted_answer": p.program,
            "predicted_val": p.value,
            "is_correct": p.ea,
            "ea": p.ea,
            "pa": p.pa,
            "outcome": p.outcome,
            "plan_family": it.family if it else "",
            "bullet_ids": p.bullet_ids,
            "raw_output": p.raw,
            "output_tokens": p.output_tokens,
            "truncated": p.truncated,
            "repaired": p.repaired,
        })
    return out


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _save_eval(path: Path, split: str, scaffold: Strategy, items: list[Item], preds: list[Prediction], extra: Optional[dict] = None) -> dict:
    s = summarize(preds, items)
    data = {
        "strategy_id": scaffold.id,
        "split": split,
        "num_examples": s["n"],
        "num_correct": sum(p.ea for p in preds),
        "accuracy": s["ea"],
        "ea": s["ea"],
        "pa": s["pa"],
        "plan_accuracy": s.get("plan_accuracy"),
        "outcomes": s["outcomes"],
        "accuracy_by_type": s.get("ea_by_family", {}),
        "count_by_type": s.get("count_by_family", {}),
        "ea_by_steps": s.get("ea_by_steps", {}),
        "no_program": s["no_program"],
        "exec_fail": s.get("exec_fail"),
        "truncated": s.get("truncated"),
        "repaired": s.get("repaired"),
        "avg_output_tokens": s.get("avg_output_tokens"),
        **(extra or {}),
        "per_question": _per_question(items, preds),
    }
    _write_json(path, data)
    return s


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

class EvoACE:
    def __init__(
        self,
        cfg: EvoACEConfig,
        out_dir: Path,
        scaffold_path: Optional[str] = None,
        commit: Optional[Callable[[], None]] = None,
        git_commit: Optional[str] = None,
        model=None,
        data_dir: Path = DATA_DIR,
    ):
        self.cfg = cfg
        if cfg.run.variant != "control":
            check_api_key(cfg.reflector)  # fail before loading the model onto the GPU
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.scaffold_path = scaffold_path
        self.commit_fn = commit
        self.git_commit = git_commit or os.environ.get("EVOACE_GIT_COMMIT") or _git_commit()
        self.data_dir = Path(data_dir)
        self.clusters = ClusterSet.load()
        self.train_all, self.dev, self.test = load_items(cfg, self.clusters, self.data_dir)
        self.model = model if model is not None else build_model(cfg, self.train_all + self.dev)
        self.embedder = make_embedder(cfg.retrieval.embedder, cfg.retrieval.embedder_device)
        self.retriever = BulletRetriever(self.embedder)
        self.cache = GenCache(self.out / "gen_cache.jsonl") if cfg.cache.enabled else None
        self.examples = make_example_bank(cfg, self.train_all)
        self.history = StrategyHistory(self.out / "history.jsonl")
        if self.history.path.exists():
            self.history.load()
        _, self.holdout = split_train(self.train_all, cfg, cfg.run.seed)
        self.t0 = time.time()
        self._write_manifest()

    # -- bookkeeping -----------------------------------------------------------------
    def _elapsed(self) -> float:
        """Wall seconds summed over every (resumed) session of this run."""
        return self._wall_prior + time.time() - self.t0

    def commit(self) -> None:
        self.manifest["wall_seconds_total"] = round(self._elapsed(), 1)
        _write_json(self.out / "manifest.json", self.manifest)
        if self.commit_fn:
            try:
                self.commit_fn()
            except Exception as exc:
                logger.warning("Volume commit failed: %s", exc)

    def _write_manifest(self) -> None:
        import yaml

        (self.out / "config.yaml").write_text(yaml.safe_dump(self.cfg.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        path = self.out / "manifest.json"
        prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        manifest = {
            "run_name": self.cfg.run.name,
            "variant": self.cfg.run.variant,
            "seed": self.cfg.run.seed,
            "commit": self.git_commit,
            "config_hash": config_hash(self.cfg),
            "model": self.cfg.model.name if self.cfg.model.backend != "fake" else "fake-model",
            "model_backend": self.cfg.model.backend,
            "reflector_backend": self.cfg.reflector.backend,
            "reflector_model": reflector_model_name(self.cfg.reflector, self.cfg.model.name),
            "embedder": self.cfg.retrieval.embedder,
            "gpu": _gpu_name(),
            "python": platform.python_version(),
            "data_hashes": {f.name: _sha256(f) for f in sorted(self.data_dir.glob("*.json"))},
            "data_sizes": {"train": len(self.train_all), "dev": len(self.dev), "test": len(self.test),
                           "holdout": len(self.holdout)},
            "started_at": prev.get("started_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "resumes": prev.get("resumes", -1) + 1,
            "wall_seconds_total": prev.get("wall_seconds_total", 0.0),
        }
        self._wall_prior = float(manifest["wall_seconds_total"])
        _write_json(path, manifest)
        self.manifest = manifest

    def _runner(self, scaffold: Strategy) -> Runner:
        return make_runner(self.cfg, self.model, scaffold, self.retriever, self.cache, self.examples)

    def _reflector(self, log_path: Path) -> InnerReflector:
        return InnerReflector(self.cfg.reflector, model=self.model, log_path=log_path)

    # -- pieces of an outer iteration --------------------------------------------------
    def _slice(self, t: int) -> list[Item]:
        hold = {it.qid for it in self.holdout}
        pool = [it for it in self.train_all if it.qid not in hold]
        sl, _ = split_train(pool, self._cfg_no_holdout(), self.cfg.run.seed + 1000 * t)
        return sl

    def _cfg_no_holdout(self) -> EvoACEConfig:
        c = copy.deepcopy(self.cfg)
        c.data.holdout_size = 0
        return c

    def smoke_ok(self, scaffold: Strategy) -> tuple[bool, str]:
        """Up to 5 train questions, empty playbook: a program must be extractable and output must stay below 90% of the cap."""
        items = self.holdout[:5]
        runner = self._runner(scaffold)
        preds = runner.evaluate(items, None)
        if not any(p.program for p in preds):
            return False, "no program extracted"
        cap = runner.token_cap
        avg = sum(p.output_tokens for p in preds) / max(1, len(preds))
        if avg >= 0.9 * cap:
            return False, f"average output {avg:.0f} tokens is close to the cap {cap}"
        return True, ""

    def _cluster_ea(self, scaffold: Strategy) -> dict[str, float]:
        """Empty-playbook EA per cluster on the fixed held-out TRAIN questions (for demotion)."""
        preds = self._runner(scaffold).evaluate(self.holdout, None)
        acc: dict[str, list[int]] = {}
        by = {it.qid: it for it in self.holdout}
        for p in preds:
            c = by[p.qid].cluster
            acc.setdefault(c, [0, 0])
            acc[c][0] += int(p.ea)
            acc[c][1] += 1
        return {c: v[0] / v[1] for c, v in acc.items() if v[1] >= 3}

    def _propose(self, t: int, train_rows: list[dict]) -> tuple[Strategy, dict]:
        from src.harness.helpers import select_parent_strategy
        from src.proposer.main import propose_self

        oc = self.cfg.outer
        parent = select_parent_strategy(self.history, oc.afo_mode)
        info = {"parent_id": parent.id, "attempts": []}
        for attempt in range(oc.propose_attempts):
            try:
                proposed, meta_tokens = propose_self(self.history, self.model, parent_strategy_id=parent.id,
                                                     train_dataset=train_rows)
            except Exception as exc:
                logger.warning("Proposal attempt %d failed: %s", attempt + 1, exc)
                info["attempts"].append({"ok": False, "reason": f"proposer error: {type(exc).__name__}"})
                continue
            proposed.retrieval_config = copy.deepcopy(parent.retrieval_config)
            proposed.promoted_rules = list(parent.promoted_rules)
            proposed.metadata.iteration = t
            proposed.metadata.parent_id = parent.id
            proposed.metadata.token_cost_claude = meta_tokens
            proposed.metadata.extra = {"scaffold": "proposed"}
            ok, reason = self.smoke_ok(proposed)
            info["attempts"].append({"ok": ok, "reason": reason, "id": proposed.id})
            if ok:
                return proposed, info
        logger.warning("All %d proposals failed the smoke test; continuing with a copy of the parent.", oc.propose_attempts)
        info["fallback"] = True
        return clone_scaffold(parent, t), info

    def _outer_reflection(self, scaffold: Strategy, stats: dict) -> tuple[Reflection, int]:
        """Reflect on TRAIN-derived inner-loop signals only (never dev)."""
        lines = [
            "=== Tín hiệu từ vòng ACE bên trong (chỉ tập train) ===",
            f"EA train: {stats['train_ea']:.3f}, PA train: {stats['train_pa']:.3f} trên {stats['steps']} câu.",
            f"Phân bố chẩn đoán lỗi: {json.dumps(stats['diagnoses'], ensure_ascii=False)}",
            f"EA theo cụm: {json.dumps(stats['ea_by_cluster'], ensure_ascii=False)}",
            f"Độ chính xác chọn dạng chương trình (plan) theo họ: {json.dumps(stats['plan_accuracy_by_family'], ensure_ascii=False)}",
            "Các lỗi KHÔNG quy tắc cục bộ nào sửa được (thường là vấn đề toàn cục: định dạng, chọn công thức, đọc bối cảnh):",
        ]
        for u in stats["unfixed"][:6]:
            lines.append(f"  - [{u['diagnosis']}] {u['question']} | đúng: {u['gold']} | mô hình: {u['pred']} | lý do: {u['reason']}")
        rej = Counter(f"{r['stage']}: {r['reason'].split(':')[0]}" for r in stats["rejections"])
        lines.append(f"Quy tắc bị loại (giai đoạn: lý do): {dict(rej.most_common(6))}")
        if stats["tier1"]:
            lines.append("Quy tắc đã được chứng minh (Tier 1):")
            lines += [f"  - {b['text']} (lift {b['lift_ema']})" for b in stats["tier1"]]
        message = "\n".join(lines)
        meta_tokens = 0
        usage = {"backend": "rule", "model": "", "calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
        hypothesis = summary = None
        if self.cfg.outer.reflect_with_model:
            from src.reflector.models import ReflectionSchema
            from src.reflector.prompts import SYSTEM_REFLECT

            try:
                if self.cfg.reflector.backend in API_BACKENDS:
                    # The same API reflector as the inner loop. JSON mode needs an example of the format.
                    system = SYSTEM_REFLECT + (
                        '\n\nReturn one json object, for example: {"accuracy_by_type": {"subtraction": 0.5}, '
                        '"failure_patterns": ["..."], "hypothesis": "...", "summary": "..."}'
                    )
                    api = self._reflector(self.out / "ace" / f"iter_{scaffold.metadata.iteration:03d}" / "outer_reflector_calls.jsonl")
                    raw = api.complete(system, message, {"outer_iter": scaffold.metadata.iteration, "qid": "outer_reflection"},
                                       max_tokens=900) or ""
                    usage = api.stats()
                    meta_tokens = usage["tokens_in"] + usage["tokens_out"]
                else:
                    prompt = self.model.format_prompt(system_message=SYSTEM_REFLECT, user_message=message, enable_thinking=False)
                    raw = self.model.generate_text(prompt, max_new_tokens=512, temperature=0.0,
                                                   guided_json=ReflectionSchema.model_json_schema())
                    meta_tokens = self.model.count_tokens(message) + self.model.count_tokens(raw)
                data = ReflectionSchema(**json.loads(raw))
                hypothesis, summary = data.hypothesis, data.summary
                if usage["backend"] == "rule":
                    usage.update(backend=self.cfg.reflector.backend, calls=1)
            except Exception as exc:
                logger.warning("Outer reflection with the model failed (%s); using the deterministic summary.", type(exc).__name__)
        if not hypothesis:
            worst = min(stats["ea_by_cluster"], key=stats["ea_by_cluster"].get) if stats["ea_by_cluster"] else "?"
            top_diag = max(stats["diagnoses"], key=stats["diagnoses"].get) if stats["diagnoses"] else "?"
            hypothesis = f"Cụm yếu nhất là {worst}; lỗi phổ biến nhất là {top_diag}. Scaffold cần hướng dẫn toàn cục rõ hơn cho dạng này."
            summary = f"EA train {stats['train_ea']:.3f}; {stats['yields']['unfixed']} lỗi không sửa được bằng quy tắc cục bộ."
        refl = Reflection(
            strategy_id=scaffold.id,
            accuracy_by_type=stats["accuracy_by_type"],
            top_failures=stats["unfixed"][:5],
            hypothesis=hypothesis,
            summary=summary,
            raw_response=message,
        )
        self._outer_usage = usage
        return refl, meta_tokens

    def _promotions(self, playbook: Playbook, t: int) -> list[str]:
        """Tier-1 bullets proven over >= promote_min_iters outer iterations and retrieved often -> scaffold."""
        oc = self.cfg.outer
        rules = []
        for b in playbook.tier1():
            if t not in b.tier1_outer_iters:
                b.tier1_outer_iters.append(t)
        for b in list(playbook.tier1()):
            share = b.uses / max(1, self.cfg.data.train_slice * (t + 1))
            if len(b.tier1_outer_iters) >= oc.promote_min_iters and share >= oc.promote_min_retrieval_share:
                rules.append(b.text)
        return rules

    def _demotion(self, t: int, scaffold: Strategy, parent: Strategy, playbook: Playbook, hypothesis: str, ace_dir: Path) -> Optional[dict]:
        """A scaffold change that helps one cluster and hurts others becomes a candidate local rule."""
        oc = self.cfg.outer
        new_ea, old_ea = self._cluster_ea(scaffold), self._cluster_ea(parent)
        deltas = {c: new_ea[c] - old_ea[c] for c in new_ea if c in old_ea}
        up = {c: d for c, d in deltas.items() if d >= oc.demotion_min_delta}
        down = {c: d for c, d in deltas.items() if d <= -oc.demotion_min_delta}
        event = {"iteration": t, "deltas": {c: round(d, 4) for c, d in deltas.items()}, "up": list(up), "down": list(down)}
        if not (up and down) or not hypothesis:
            event["action"] = "none"
            return event
        best = max(up, key=up.get)
        reflector = self._reflector(ace_dir / "reflector_calls.jsonl")
        prompt = build_demotion_prompt(hypothesis, best, self.clusters, playbook, self.cfg.reflector)
        out = reflector.reflect([prompt], [{"step": 0, "outer_iter": t, "qid": "demotion", "cluster": best}])[0]
        event["cluster"] = best
        if not out or not out.get("new_strategy"):
            event["action"] = "no rule"
            return event
        cur = Curator(self.cfg, self.clusters, log_path=ace_dir / "curator.jsonl")
        cand = Candidate(rule=out["new_strategy"], cluster=best, diagnosis="wrong_operation",
                         error_type=str(out.get("error_type", "")), source_qid="demotion", step=0, outer_iter=t,
                         origin="demoted")
        ok, stage, reason = cur.precheck(cand, playbook)
        if ok:
            ok, reason = cur.dedup(cand, playbook)
            stage = "dedup"
        if ok:
            b = cur.insert(cand, playbook)
            cur.log(cand, "admitted", True, f"demoted scaffold change inserted as {b.id} (gate + dedup only)")
            event.update(action="inserted", bullet=b.id, rule=b.text)
        else:
            cur.log(cand, stage, False, reason)
            event.update(action="rejected", stage=stage, reason=reason, rule=cand.rule)
        return event

    # -- main -------------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        logger.info("EvoACE %s | variant %s | seed %d | out %s", cfg.run.name, cfg.run.variant, cfg.run.seed, self.out)
        if cfg.run.variant == "control":
            return self._run_control()
        T = 1 if cfg.run.variant == "B" else cfg.outer.T
        for t in range(len(self.history.strategies), T):
            self._iteration(t, T)
            self.commit()
        return self._finalize()

    def _iteration(self, t: int, T: int) -> None:
        cfg = self.cfg
        logger.info("=" * 70)
        logger.info("OUTER ITERATION %d / %d (variant %s)", t, T - 1, cfg.run.variant)
        logger.info("=" * 70)
        ace_dir = self.out / "ace" / f"iter_{t:03d}"
        ace_dir.mkdir(parents=True, exist_ok=True)
        start_path = ace_dir / "scaffold_start.json"
        warm_path = ace_dir / "warm_start"
        train_slice = self._slice(t)
        events: dict = {}
        if start_path.exists():
            scaffold = Strategy.from_json(start_path.read_text(encoding="utf-8"))
            playbook = Playbook.load(warm_path) if (warm_path / "playbook_meta.json").exists() else Playbook.empty(cfg.playbook.max_bullets)
            if (ace_dir / "outer_events.json").exists():
                events = json.loads((ace_dir / "outer_events.json").read_text(encoding="utf-8"))
            logger.info("Resuming outer iteration %d with saved scaffold %s.", t, scaffold.id[:8])
        else:
            if t == 0:
                scaffold = make_scaffold(cfg, self.scaffold_path)
                playbook = Playbook.empty(cfg.playbook.max_bullets)
            else:
                rows = [{"answer": it.gold_program, "context": it.context, "question": it.question} for it in train_slice]
                scaffold, events["proposal"] = self._propose(t, rows)
                parent = next(s for s in self.history.strategies if s.id == events["proposal"]["parent_id"])
                parent_dir = Path(parent.metadata.extra.get("playbook_dir", ""))
                playbook = Playbook.load(parent_dir) if (parent_dir / "playbook_meta.json").exists() else Playbook.empty(cfg.playbook.max_bullets)
                promoted = [r for r in parent.metadata.extra.get("promote_next", []) if r not in scaffold.promoted_rules]
                if promoted:
                    scaffold.promoted_rules = list(scaffold.promoted_rules) + promoted
                    for b in list(playbook):
                        if b.text in promoted:
                            playbook.remove(b.id)
                    events["promoted"] = promoted
                if cfg.outer.demotion and not events["proposal"].get("fallback"):
                    refl = self.history.reflections[self.history.strategies.index(parent)]
                    events["demotion"] = self._demotion(t, scaffold, parent, playbook,
                                                        refl.hypothesis if refl else "", ace_dir)
            playbook.save(warm_path)
            start_path.write_text(scaffold.to_json(), encoding="utf-8")
            _write_json(ace_dir / "outer_events.json", events)
            self.commit()

        runner = self._runner(scaffold)
        reflector = self._reflector(ace_dir / "reflector_calls.jsonl")
        inner = InnerPass(cfg, runner, reflector, self.clusters, playbook, train_slice, self.holdout, self.dev,
                          ace_dir, outer_iter=t, commit=self.commit_fn)
        stats = inner.run()
        selected: Playbook = stats.pop("_playbook")
        sel_dir = ace_dir / "selected"
        selected.save(sel_dir)

        # Dev: selection only, always next to the empty-playbook control on the same scaffold.
        dev_preds = runner.evaluate(self.dev, selected)
        ctrl_preds = runner.evaluate(self.dev, None)
        mc = mcnemar([p.ea for p in dev_preds], [p.ea for p in ctrl_preds])
        dev_s = _save_eval(self.out / f"iter_{t:03d}_eval_dev.json", "dev", scaffold, self.dev, dev_preds,
                           {"playbook_dir": str(sel_dir), "mcnemar_vs_control": mc})
        ctrl_s = _save_eval(self.out / f"iter_{t:03d}_eval_dev_ctrl.json", "dev_ctrl", scaffold, self.dev, ctrl_preds)
        _write_json(self.out / f"iter_{t:03d}_eval_train.json", {
            "strategy_id": scaffold.id, "split": "train", "num_examples": stats["steps"], "accuracy": stats["train_ea"],
            "ea": stats["train_ea"], "pa": stats["train_pa"], "accuracy_by_type": stats["ea_by_family"],
            "ea_by_cluster": stats["ea_by_cluster"], "outcomes": stats["outcomes"], "diagnoses": stats["diagnoses"],
            "note": "first attempt of each training question inside the inner pass (playbook as it was at that step)",
        })
        promote_next = self._promotions(selected, t) if cfg.run.variant == "A" else []
        selected.save(sel_dir)

        scaffold.metadata.iteration = t
        scaffold.metadata.dev_accuracy = dev_s["ea"]
        scaffold.metadata.train_accuracy = stats["train_ea"]
        scaffold.metadata.token_cost_qwen = stats["runner"]["tokens_in"] + stats["runner"]["tokens_out"]
        scaffold.metadata.extra.update({
            "playbook_dir": str(sel_dir),
            "playbook_size": len(selected),
            "dev_pa": dev_s["pa"],
            "dev_ctrl_ea": ctrl_s["ea"],
            "dev_ctrl_pa": ctrl_s["pa"],
            "dev_plan_accuracy": dev_s.get("plan_accuracy"),
            "mcnemar": mc,
            "inner_summary": str(ace_dir / "summary.json"),
            "yields": stats["yields"],
            "steps": stats["steps"],
            "train_pa": stats["train_pa"],
            "promote_next": promote_next,
            "outer_events": events,
            "reflector": stats["reflector"],
            "runner": stats["runner"],
        })
        refl = None
        if cfg.run.variant == "A" and t < T - 1:
            refl, meta_tokens = self._outer_reflection(scaffold, stats)
            scaffold.metadata.token_cost_claude += meta_tokens
            scaffold.metadata.extra["outer_reflector"] = self._outer_usage
        self.history.append_strategy(scaffold)
        (self.out / f"iter_{t:03d}_strategy.json").write_text(scaffold.to_json(), encoding="utf-8")
        if refl is not None:
            self.history.append_reflection(refl)
            _write_json(self.out / f"iter_{t:03d}_reflection.json", refl.to_dict())
        self._leaderboard()

    def _leaderboard(self) -> None:
        header = f"{'Iter':>4}  {'ID':>8}  {'Dev EA':>7}  {'Dev PA':>7}  {'Ctrl EA':>7}  {'dEA':>7}  {'p':>7}  {'PB':>3}  {'Train EA':>8}"
        lines = [header]
        for s in self.history.strategies:
            e = s.metadata.extra
            d = (s.metadata.dev_accuracy or 0) - (e.get("dev_ctrl_ea") or 0)
            lines.append(
                f"{s.metadata.iteration:>4}  {s.id[:8]:>8}  {s.metadata.dev_accuracy or 0:>7.4f}  {e.get('dev_pa', 0):>7.4f}  "
                f"{e.get('dev_ctrl_ea', 0):>7.4f}  {d:>+7.4f}  {e.get('mcnemar', {}).get('p_value', 1):>7.4f}  "
                f"{e.get('playbook_size', 0):>3}  {s.metadata.train_accuracy or 0:>8.4f}"
            )
        logger.info("EvoACE leaderboard:\n%s", "\n".join(lines))

    def _run_control(self) -> dict:
        scaffold = make_scaffold(self.cfg, self.scaffold_path)
        runner = self._runner(scaffold)
        preds = runner.evaluate(self.dev, None)
        s = _save_eval(self.out / "iter_000_eval_dev_ctrl.json", "dev_ctrl", scaffold, self.dev, preds)
        (self.out / "iter_000_strategy.json").write_text(scaffold.to_json(), encoding="utf-8")
        proof = self._base_proof()
        proof.update({
            "status": "success",
            "history": [{"iteration": 0, "scaffold_id": scaffold.id, "ctrl_ea": s["ea"], "ctrl_pa": s["pa"]}],
            "best": {"iteration": 0, "ctrl_ea": s["ea"], "ctrl_pa": s["pa"], "se": standard_error(s["ea"], s["n"]),
                     "plan_accuracy": s.get("plan_accuracy"), "ea_by_family": s.get("ea_by_family")},
            "cost": {"generator_calls": runner.generation_calls, "tokens_in": runner.generated_tokens_in,
                     "tokens_out": runner.generated_tokens_out,
                     "cache_hit_rate": (self.cache.stats()["hit_rate"] if self.cache else 0)},
        })
        return self._write_evidence(proof)

    # -- evidence ---------------------------------------------------------------------
    def _base_proof(self) -> dict:
        m = self.manifest
        return {
            "run_name": self.cfg.run.name, "variant": self.cfg.run.variant, "seed": self.cfg.run.seed,
            "model": m["model"], "gpu": m["gpu"], "reflector_backend": m["reflector_backend"],
            "reflector_model": m.get("reflector_model"),
            "commit": m["commit"], "config_hash": m["config_hash"], "data_sizes": m["data_sizes"],
            "wall_seconds": round(self._elapsed(), 1),
        }

    def _finalize(self) -> dict:
        best = self.history.best_strategy()
        if best is None:
            raise RuntimeError("No evaluated scaffold in history.")
        e = best.metadata.extra
        best_dir = self.out / "best"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        best_dir.mkdir(parents=True)
        (best_dir / "scaffold.json").write_text(best.to_json(), encoding="utf-8")
        pb = Playbook.load(Path(e["playbook_dir"]))
        pb.save(best_dir)
        hist = []
        totals = Counter()
        rej = Counter()
        for s in self.history.strategies:
            x = s.metadata.extra
            hist.append({
                "iteration": s.metadata.iteration, "scaffold_id": s.id, "parent_id": s.metadata.parent_id,
                "dev_ea": s.metadata.dev_accuracy, "dev_pa": x.get("dev_pa"), "ctrl_ea": x.get("dev_ctrl_ea"),
                "ctrl_pa": x.get("dev_ctrl_pa"), "mcnemar": x.get("mcnemar"), "train_ea": s.metadata.train_accuracy,
                "train_pa": x.get("train_pa"), "steps": x.get("steps"), "yields": x.get("yields"),
                "playbook_size": x.get("playbook_size"), "promoted": len(s.promoted_rules),
                "outer_events": x.get("outer_events"),
            })
            r = x.get("runner") or {}
            f = dict(x.get("reflector") or {})
            o = x.get("outer_reflector") or {}
            for k in ("calls", "tokens_in", "tokens_out", "cost_usd"):
                f[k] = f.get(k, 0) + o.get(k, 0)
            totals.update({"generator_calls": r.get("generation_calls", 0), "tokens_in": r.get("tokens_in", 0),
                           "tokens_out": r.get("tokens_out", 0), "reflector_calls": f.get("calls", 0),
                           "reflector_tokens_in": f.get("tokens_in", 0), "reflector_tokens_out": f.get("tokens_out", 0)})
            totals["reflector_cost_usd_x1e6"] += int(1e6 * f.get("cost_usd", 0.0))
            summ = Path(x.get("inner_summary", ""))
            if summ.exists():
                for rr in json.loads(summ.read_text(encoding="utf-8")).get("rejections", []):
                    rej[f"{rr['stage']}: {rr['reason'].split(':')[0][:80]}"] += 1
        n_dev = len(self.dev)
        proof = self._base_proof()
        proof.update({
            "status": "success",
            "best": {
                "iteration": best.metadata.iteration, "scaffold_id": best.id, "dev_ea": best.metadata.dev_accuracy,
                "dev_pa": e.get("dev_pa"), "ctrl_ea": e.get("dev_ctrl_ea"), "ctrl_pa": e.get("dev_ctrl_pa"),
                "se": standard_error(best.metadata.dev_accuracy or 0, n_dev), "mcnemar": e.get("mcnemar"),
                "playbook_size": len(pb), "n_dev": n_dev,
            },
            "history": hist,
            "final_playbook": pb.to_markdown(),
            "promoted_rules": best.promoted_rules,
            "top_rejections": rej.most_common(8),
            "cost": {
                "generator_calls": totals["generator_calls"], "tokens_in": totals["tokens_in"],
                "tokens_out": totals["tokens_out"], "cache_hit_rate": self.cache.stats()["hit_rate"] if self.cache else 0,
                "reflector_calls": totals["reflector_calls"], "reflector_tokens_in": totals["reflector_tokens_in"],
                "reflector_tokens_out": totals["reflector_tokens_out"],
                "reflector_cost_usd": totals["reflector_cost_usd_x1e6"] / 1e6,
            },
        })
        try:
            from src.analysis.main import plot_learning_curve

            plot_learning_curve(self.history, output_dir=self.out)
        except Exception as exc:  # matplotlib missing locally, etc.
            logger.info("Learning curve skipped: %s", exc)
        return self._write_evidence(proof)

    def _write_evidence(self, proof: dict) -> dict:
        _write_json(self.out / "evoace_proof.json", proof)
        _write_json(self.out / "evolution_proof.json", legacy_proof(proof))
        report = render_report(proof)
        (self.out / "report.md").write_text(report, encoding="utf-8")
        self.manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        print("\n" + report)
        logger.info("Evidence written: %s, %s, %s", self.out / "evoace_proof.json", self.out / "evolution_proof.json",
                    self.out / "report.md")
        self.commit()  # also rewrites manifest.json with finished_at and the final wall time
        return proof


def legacy_proof(proof: dict) -> dict:
    """
    The original repo's evolution_proof.json shape (read by the Stage 4 grader),
    built from EvoACE evidence. The baseline is the iteration-0 scaffold with an
    empty playbook on the same dev questions, not the hard-coded 0.42.
    """
    hist = proof.get("history") or []
    best = proof.get("best") or {}
    if proof.get("variant") == "control":
        best_acc = best.get("ctrl_ea")
        rows = [{"iteration": h["iteration"], "dev_accuracy": h.get("ctrl_ea")} for h in hist]
    else:
        best_acc = best.get("dev_ea")
        rows = [{"iteration": h["iteration"], "dev_accuracy": h.get("dev_ea"), "control_accuracy": h.get("ctrl_ea"),
                 "playbook_size": h.get("playbook_size")} for h in hist]
    baseline = hist[0].get("ctrl_ea") if hist else None
    return {
        "status": proof.get("status"),
        "source": f"evoace variant {proof.get('variant')}, seed {proof.get('seed')}",
        "best_iteration": best.get("iteration"),
        "best_dev_accuracy": best_acc,
        "baseline_accuracy": baseline if baseline is not None else 0.42,
        "baseline_source": "iteration-0 scaffold with an empty playbook, same dev questions",
        "history": rows,
    }


def run_evoace(out_dir: str, seed: Optional[int] = None, scaffold_path: Optional[str] = None,
               config: Optional[str] = None, overrides: Optional[dict] = None,
               commit: Optional[Callable[[], None]] = None, git_commit: Optional[str] = None) -> dict:
    """Entry point used by ace_main.py and run_modal_ace.py. Resumes if out_dir has state."""
    cfg = load_config(config, overrides)
    if seed is not None:
        cfg.run.seed = seed
    out = Path(out_dir)
    setup_run_logging(out)
    return EvoACE(cfg, out, scaffold_path=scaffold_path, commit=commit, git_commit=git_commit).run()


# ---------------------------------------------------------------------------
# Evaluating a finished run on dev or test
# ---------------------------------------------------------------------------

def evaluate_checkpoint(run_dir: str, checkpoint: str = "best", split: str = "dev", limit: Optional[int] = None,
                        model=None, commit: Optional[Callable[[], None]] = None) -> str:
    """
    checkpoint: "best" (outer best), "empty" (best scaffold, empty playbook), or a
    path relative to run_dir such as "ace/iter_000/checkpoints/ea".
    split "test" writes test_predictions.json ({id, predicted_value}) and
    submission.csv in the Kaggle format.
    """
    run = Path(run_dir)
    setup_run_logging(run)
    cfg = load_config(run / "config.yaml")
    scaffold = Strategy.from_json((run / "best" / "scaffold.json").read_text(encoding="utf-8"))
    if checkpoint == "empty":
        playbook = None
    elif checkpoint == "best":
        playbook = Playbook.load(run / "best")
    else:
        playbook = Playbook.load(run / checkpoint)
    clusters = ClusterSet.load()
    train, dev, test = load_items(cfg, clusters)
    if model is None:
        model = build_model(cfg, train + dev)
    runner = make_runner(cfg, model, scaffold,
                         BulletRetriever(make_embedder(cfg.retrieval.embedder, cfg.retrieval.embedder_device)),
                         GenCache(run / "gen_cache.jsonl") if cfg.cache.enabled else None,
                         make_example_bank(cfg, train))
    tag = checkpoint.replace("/", "_")
    if split == "dev":
        items = dev[:limit] if limit else dev
        preds = runner.evaluate(items, playbook)
        ctrl = runner.evaluate(items, None)
        mc = mcnemar([p.ea for p in preds], [p.ea for p in ctrl])
        path = run / f"dev_eval_{tag}.json"
        s = _save_eval(path, "dev", scaffold, items, preds, {"checkpoint": checkpoint, "mcnemar_vs_control": mc,
                                                            "control_ea": summarize(ctrl)["ea"]})
        print(f"[{checkpoint}] dev EA={s['ea']:.4f} PA={s['pa']:.4f} | control EA={summarize(ctrl)['ea']:.4f} | McNemar p={mc['p_value']}")
    elif split == "test":
        items = test[:limit] if limit else test
        preds = runner.evaluate(items, playbook)
        rows = [{"id": p.qid, "predicted_value": p.value if p.value is not None else 0.0} for p in preds]
        path = run / "test_predictions.json"
        _write_json(path, rows)
        _write_json(run / "test_predictions_details.json",
                    [{"id": p.qid, "program": p.program, "value": p.value, "bullet_ids": p.bullet_ids, "raw": p.raw} for p in preds])
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
        from format_submission import write_submission  # type: ignore

        write_submission({r["id"]: r["predicted_value"] for r in rows}, DATA_DIR / "test.json", run / "submission.csv")
        print(f"[{checkpoint}] test predictions: {len(rows)} rows, {sum(1 for p in preds if p.program is None)} without a program "
              f"-> {path}, {run / 'submission.csv'}")
    else:
        raise ValueError("split must be dev or test")
    if commit:
        commit()
    return str(path)
