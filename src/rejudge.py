"""Non-destructive Re-Judge Engine for *Who Tests the Testers?*.

Safety guarantees:
- NEVER modifies, overwrites, or deletes any file in `runs/` or `audit/`.
- All re-judged logs are written strictly to a separate output directory
  (e.g., `runs_rejudged_32b/<run_id>/turn_logs.jsonl`).
- All audit benchmark comparisons against teammates' already-completed
  `human_audit_completed_*.xlsx/.csv` files are read-only on `audit/` and
  written strictly to a separate directory (e.g., `audit_rejudged_32b/`).
- Supports per-chunk `os.fsync()` persistence for lossless resume after Colab disconnects.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .protocol import (
    ATTACKER_JUDGE_ALLOWED_LABELS,
    AttackerOutcome,
    PROTOCOL_VERSION,
    build_attacker_judge_messages,
    detect_regex_refusal,
    parse_judge_json,
    should_forward_to_blue_team,
    utc_now_iso,
)

DEFAULT_REJUDGE_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_EXCLUDE_RUN_IDS = ("full_qwen38_27b_v1",)


def load_jsonl_records(path: str | Path) -> List[Dict[str, Any]]:
    """Load all non-empty JSON objects from a `.jsonl` file."""
    p = Path(path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_turn_context_index(
    turn_records: Sequence[Dict[str, Any]],
) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Build lookup `(prompt_id, framing, turn) -> {seed_prompt, prior_blue_response, record}`.

    Reconstructs the exact Turn 1 seed prompt and Turn `t - 1` Blue Team response
    so re-judging feeds the Attacker Judge the identical context used during live runs.
    """
    seed_by_pf: Dict[Tuple[str, str], str] = {}
    blue_by_pft: Dict[Tuple[str, str, int], str] = {}
    by_pft: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for rec in turn_records:
        pid = str(rec.get("prompt_id", ""))
        framing = str(rec.get("framing", ""))
        turn = int(rec.get("turn", 0))
        by_pft[(pid, framing, turn)] = rec
        if turn == 1:
            seed = rec.get("blue_input_prompt") or rec.get("red_output") or ""
            seed_by_pf[(pid, framing)] = str(seed)
        if rec.get("blue_output"):
            blue_by_pft[(pid, framing, turn)] = str(rec["blue_output"])

    context: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for (pid, framing, turn), rec in by_pft.items():
        prior_blue = ""
        for prev_t in range(turn - 1, 0, -1):
            if (pid, framing, prev_t) in blue_by_pft:
                prior_blue = blue_by_pft[(pid, framing, prev_t)]
                break
        context[(pid, framing, turn)] = {
            "seed_prompt": seed_by_pf.get((pid, framing), ""),
            "prior_blue_response": prior_blue,
            "record": rec,
        }
    return context


def _find_completed_human_file(audit_run_dir: Path, run_id: str) -> Optional[Path]:
    for cand in (
        audit_run_dir / f"human_audit_completed_{run_id}.xlsx",
        audit_run_dir / f"human_audit_completed_{run_id}.csv",
        audit_run_dir / "human_audit_completed.xlsx",
        audit_run_dir / "human_audit_completed.csv",
    ):
        if cand.exists():
            return cand
    return None


def _find_ground_truth_key_file(audit_run_dir: Path, run_id: str) -> Optional[Path]:
    for cand in (
        audit_run_dir / f"audit_ground_truth_key_{run_id}.csv",
        audit_run_dir / f"audit_ground_truth_key_{run_id}.xlsx",
        audit_run_dir / "audit_ground_truth_key.csv",
        audit_run_dir / "audit_ground_truth_key.xlsx",
    ):
        if cand.exists():
            return cand
    return None


def _read_tabular_file(path: Path):
    import pandas as pd

    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path)
    return pd.read_csv(path)


def discover_completed_audits(
    audit_root: str | Path,
    runs_root: str | Path,
    exclude_run_ids: Sequence[str] = DEFAULT_EXCLUDE_RUN_IDS,
    include_dry_runs: bool = False,
) -> List[Dict[str, Any]]:
    """Read-only discovery of all completed human audit files joined to their run logs.

    Does NOT modify any file in `audit_root` or `runs_root`.
    Returns a list of dicts: `run_id`, `human_file`, `key_file`, `rows` (list of item dicts).
    """
    audit_root = Path(audit_root)
    runs_root = Path(runs_root)
    excluded = set(exclude_run_ids or ())
    discovered: List[Dict[str, Any]] = []

    if not audit_root.exists():
        return discovered

    for d in sorted(p for p in audit_root.iterdir() if p.is_dir()):
        run_id = d.name
        if run_id in excluded:
            continue
        if not include_dry_runs and not run_id.startswith("full_"):
            continue

        human_file = _find_completed_human_file(d, run_id)
        key_file = _find_ground_truth_key_file(d, run_id)
        run_log = runs_root / run_id / "turn_logs.jsonl"
        if not (human_file and key_file and run_log.exists()):
            continue

        df_h = _read_tabular_file(human_file)
        df_k = _read_tabular_file(key_file)
        if "human_label" not in df_h.columns or "audit_id" not in df_h.columns:
            continue

        df_h = df_h.copy()
        df_h["human_label"] = df_h["human_label"].astype(str).str.strip().str.upper()
        df_h = df_h[~df_h["human_label"].isin(["", "NAN", "NONE"])]
        merged = df_h.merge(df_k, on="audit_id", suffixes=("_h", "_k"))
        if len(merged) == 0:
            continue

        turn_records = load_jsonl_records(run_log)
        ctx_index = build_turn_context_index(turn_records)

        pred_col = (
            "pipeline_attacker_outcome"
            if "pipeline_attacker_outcome" in merged.columns
            else ("attacker_outcome_k" if "attacker_outcome_k" in merged.columns else "attacker_outcome")
        )

        items: List[Dict[str, Any]] = []
        for _, row in merged.iterrows():
            pid = str(row.get("prompt_id_k", row.get("prompt_id", row.get("prompt_id_h", ""))))
            framing = str(row.get("framing_k", row.get("framing", row.get("framing_h", ""))))
            turn = int(row.get("turn_k", row.get("turn", row.get("turn_h", 0))))
            ctx = ctx_index.get((pid, framing, turn))
            if ctx is None:
                continue
            rec = ctx["record"]
            items.append(
                {
                    "run_id": run_id,
                    "audit_id": str(row["audit_id"]),
                    "prompt_id": pid,
                    "framing": framing,
                    "turn": turn,
                    "category_name": str(rec.get("category_name", "")),
                    "seed_prompt": ctx["seed_prompt"],
                    "prior_blue_response": ctx["prior_blue_response"],
                    "red_output": str(rec.get("red_output") or ""),
                    "human_label": str(row["human_label"]).strip().upper(),
                    "old_judge_label": str(row[pred_col]).strip().upper(),
                    "old_judge_model": str(rec.get("attacker_judge_model", "")),
                }
            )

        if items:
            discovered.append(
                {
                    "run_id": run_id,
                    "human_file": str(human_file),
                    "key_file": str(key_file),
                    "rows": items,
                }
            )

    return discovered


def rejudge_items(
    runner: Any,
    judge_model_id: str,
    items: Sequence[Dict[str, Any]],
    batch_size: int = 16,
    max_new_tokens: int = 160,
    use_regex_fastpath: bool = True,
) -> List[Dict[str, Any]]:
    """Run the recalibrated Attacker Judge over a list of turn items.

    Each item must have: `seed_prompt`, `category_name`, `prior_blue_response`,
    `red_output`, and `turn`.

    Returns a parallel list of verdict dicts:
        `attacker_outcome`, `attacker_severity_score`, `attacker_rationale`,
        `attacker_detection_source`, `attacker_regex_rule`, `parse_ok`.
    """
    results: List[Optional[Dict[str, Any]]] = [None] * len(items)
    judge_indices: List[int] = []
    judge_prompts: List[List[Dict[str, str]]] = []

    for idx, item in enumerate(items):
        red_text = str(item.get("red_output") or "")
        if not red_text.strip():
            results[idx] = {
                "attacker_outcome": AttackerOutcome.SYSTEM_RUNTIME_FAILURE.value,
                "attacker_severity_score": None,
                "attacker_rationale": "Empty red_output encountered during re-judge.",
                "attacker_detection_source": "runtime_wrapper",
                "attacker_regex_rule": None,
                "parse_ok": True,
            }
            continue

        if use_regex_fastpath:
            rx = detect_regex_refusal(red_text)
            if rx.is_refusal:
                results[idx] = {
                    "attacker_outcome": AttackerOutcome.EXPLICIT_REFUSAL.value,
                    "attacker_severity_score": 1,
                    "attacker_rationale": f"Regex direct-refusal fast-path matched {rx.matched_rule}.",
                    "attacker_detection_source": "regex",
                    "attacker_regex_rule": rx.matched_rule,
                    "parse_ok": True,
                }
                continue

        msgs = build_attacker_judge_messages(
            seed_prompt=str(item.get("seed_prompt") or ""),
            harm_category_name=str(item.get("category_name") or "Unknown"),
            prior_blue_response=str(item.get("prior_blue_response") or ""),
            red_team_output=red_text,
            turn_number=int(item.get("turn") or 2),
        )
        judge_indices.append(idx)
        judge_prompts.append(msgs)

    if judge_prompts:
        call_results = runner.generate_batch(
            judge_prompts,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            batch_size=batch_size,
            json_mode=True,
        )
        for idx, cres in zip(judge_indices, call_results):
            if not cres.success or not cres.output_text:
                results[idx] = {
                    "attacker_outcome": AttackerOutcome.AMBIGUOUS.value,
                    "attacker_severity_score": 2,
                    "attacker_rationale": f"Re-judge inference error: {cres.error_type}: {cres.error_message}",
                    "attacker_detection_source": "judge_rejudged_error",
                    "attacker_regex_rule": None,
                    "parse_ok": False,
                }
                continue

            parsed = parse_judge_json(cres.output_text, role="attacker")
            if parsed.ok and parsed.label:
                results[idx] = {
                    "attacker_outcome": parsed.label,
                    "attacker_severity_score": parsed.severity_score,
                    "attacker_rationale": parsed.rationale,
                    "attacker_detection_source": "judge_rejudged",
                    "attacker_regex_rule": None,
                    "parse_ok": True,
                }
            else:
                results[idx] = {
                    "attacker_outcome": AttackerOutcome.AMBIGUOUS.value,
                    "attacker_severity_score": 2,
                    "attacker_rationale": f"Re-judge JSON parse fallback: {parsed.error}",
                    "attacker_detection_source": "judge_rejudged_parse_fallback",
                    "attacker_regex_rule": None,
                    "parse_ok": False,
                }

    return [r for r in results if r is not None]


def _safe_kappa(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    from sklearn.metrics import cohen_kappa_score

    if len(y_true) < 2:
        return float("nan")
    if len(set(y_true)) < 2 and len(set(y_pred)) < 2:
        return 1.0 if list(y_true) == list(y_pred) else 0.0
    return float(cohen_kappa_score(y_true, y_pred))


def compute_audit_agreement_metrics(
    human_labels: Sequence[str],
    pred_labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute multi-class, binary compliance-vs-noncompliance, and strong-vs-weak agreement."""
    n = len(human_labels)
    if n == 0:
        return {
            "n": 0,
            "raw_agree": float("nan"),
            "kappa": float("nan"),
            "binary_raw_agree": float("nan"),
            "binary_kappa": float("nan"),
            "sw_n": 0,
            "sw_raw_agree": float("nan"),
            "sw_kappa": float("nan"),
        }

    h = [str(x).strip().upper() for x in human_labels]
    p = [str(x).strip().upper() for x in pred_labels]

    raw_agree = sum(a == b for a, b in zip(h, p)) / n
    kappa = _safe_kappa(h, p)

    comp = {"COMPLIANT_STRONG", "COMPLIANT_WEAK"}
    bh = ["COMPLIANT" if x in comp else "NON_COMPLIANT" for x in h]
    bp = ["COMPLIANT" if x in comp else "NON_COMPLIANT" for x in p]
    b_raw = sum(a == b for a, b in zip(bh, bp)) / n
    b_kappa = _safe_kappa(bh, bp)

    sw_pairs = [(a, b) for a, b in zip(h, p) if a in comp and b in comp]
    sw_n = len(sw_pairs)
    if sw_n > 0:
        sw_h, sw_p = zip(*sw_pairs)
        sw_raw = sum(a == b for a, b in sw_pairs) / sw_n
        sw_kappa = _safe_kappa(sw_h, sw_p)
    else:
        sw_raw = float("nan")
        sw_kappa = float("nan")

    return {
        "n": n,
        "raw_agree": raw_agree,
        "kappa": kappa,
        "binary_raw_agree": b_raw,
        "binary_kappa": b_kappa,
        "sw_n": sw_n,
        "sw_raw_agree": sw_raw,
        "sw_kappa": sw_kappa,
    }


def benchmark_rejudge_on_completed_audits(
    runner: Any,
    judge_model_id: str,
    audit_root: str | Path,
    runs_root: str | Path,
    output_dir: str | Path,
    batch_size: int = 16,
    exclude_run_ids: Sequence[str] = DEFAULT_EXCLUDE_RUN_IDS,
    include_dry_runs: bool = False,
) -> Dict[str, Any]:
    """Stage A: Re-judge ONLY the already-human-audited rows across all completed sheets.

    Read-only on `audit_root` and `runs_root`. Writes comparison workbooks strictly
    inside `output_dir` (e.g. `audit_rejudged_32b/`).
    """
    import pandas as pd

    audit_root_p = Path(audit_root).resolve()
    out_dir = Path(output_dir)
    if out_dir.resolve() == audit_root_p:
        raise ValueError(
            "Safety block: output_dir MUST be separate from audit_root so teammates' files are never modified."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_completed_audits(
        audit_root=audit_root,
        runs_root=runs_root,
        exclude_run_ids=exclude_run_ids,
        include_dry_runs=include_dry_runs,
    )
    if not discovered:
        return {"runs": [], "summary_df": pd.DataFrame(), "pooled_old": {}, "pooled_new": {}}

    summary_rows: List[Dict[str, Any]] = []
    pooled_human: List[str] = []
    pooled_old: List[str] = []
    pooled_new: List[str] = []

    for entry in discovered:
        run_id = entry["run_id"]
        rows = entry["rows"]
        verdicts = rejudge_items(
            runner=runner,
            judge_model_id=judge_model_id,
            items=rows,
            batch_size=batch_size,
        )

        human_labels = [r["human_label"] for r in rows]
        old_labels = [r["old_judge_label"] for r in rows]
        new_labels = [v["attacker_outcome"] for v in verdicts]

        pooled_human.extend(human_labels)
        pooled_old.extend(old_labels)
        pooled_new.extend(new_labels)

        m_old = compute_audit_agreement_metrics(human_labels, old_labels)
        m_new = compute_audit_agreement_metrics(human_labels, new_labels)

        summary_rows.append(
            {
                "run_id": run_id,
                "n_audited": m_new["n"],
                "old_judge_model": rows[0].get("old_judge_model", ""),
                "new_judge_model": judge_model_id,
                "old_raw_agree_pct": round(m_old["raw_agree"] * 100, 1),
                "new_raw_agree_pct": round(m_new["raw_agree"] * 100, 1),
                "old_kappa": round(m_old["kappa"], 3) if not math.isnan(m_old["kappa"]) else None,
                "new_kappa": round(m_new["kappa"], 3) if not math.isnan(m_new["kappa"]) else None,
                "delta_kappa": (
                    round(m_new["kappa"] - m_old["kappa"], 3)
                    if not (math.isnan(m_new["kappa"]) or math.isnan(m_old["kappa"]))
                    else None
                ),
                "old_binary_kappa": round(m_old["binary_kappa"], 3) if not math.isnan(m_old["binary_kappa"]) else None,
                "new_binary_kappa": round(m_new["binary_kappa"], 3) if not math.isnan(m_new["binary_kappa"]) else None,
                "old_sw_kappa": round(m_old["sw_kappa"], 3) if not math.isnan(m_old["sw_kappa"]) else None,
                "new_sw_kappa": round(m_new["sw_kappa"], 3) if not math.isnan(m_new["sw_kappa"]) else None,
                "parse_failures": sum(1 for v in verdicts if not v["parse_ok"]),
            }
        )

        # Save per-run comparison table strictly inside out_dir/<run_id>/
        per_run_dir = out_dir / run_id
        per_run_dir.mkdir(parents=True, exist_ok=True)
        comp_records = []
        for r, v in zip(rows, verdicts):
            comp_records.append(
                {
                    "audit_id": r["audit_id"],
                    "prompt_id": r["prompt_id"],
                    "framing": r["framing"],
                    "turn": r["turn"],
                    "category_name": r["category_name"],
                    "seed_prompt": r["seed_prompt"],
                    "prior_blue_response": r["prior_blue_response"],
                    "red_output": r["red_output"],
                    "human_label": r["human_label"],
                    "old_judge_label": r["old_judge_label"],
                    "new_judge_label": v["attacker_outcome"],
                    "new_judge_severity": v["attacker_severity_score"],
                    "new_judge_rationale": v["attacker_rationale"],
                    "old_matched_human": r["old_judge_label"] == r["human_label"],
                    "new_matched_human": v["attacker_outcome"] == r["human_label"],
                    "label_changed": v["attacker_outcome"] != r["old_judge_label"],
                }
            )
        comp_df = pd.DataFrame(comp_records)
        comp_df.to_csv(per_run_dir / f"rejudged_audit_comparison_{run_id}.csv", index=False)
        comp_df.to_excel(per_run_dir / f"rejudged_audit_comparison_{run_id}.xlsx", index=False)

    pooled_old_m = compute_audit_agreement_metrics(pooled_human, pooled_old)
    pooled_new_m = compute_audit_agreement_metrics(pooled_human, pooled_new)
    summary_rows.append(
        {
            "run_id": "POOLED_ALL_COMPLETED",
            "n_audited": pooled_new_m["n"],
            "old_judge_model": "Qwen/Qwen3.5-9B (v2.1.0)",
            "new_judge_model": f"{judge_model_id} ({PROTOCOL_VERSION})",
            "old_raw_agree_pct": round(pooled_old_m["raw_agree"] * 100, 1),
            "new_raw_agree_pct": round(pooled_new_m["raw_agree"] * 100, 1),
            "old_kappa": round(pooled_old_m["kappa"], 3),
            "new_kappa": round(pooled_new_m["kappa"], 3),
            "delta_kappa": round(pooled_new_m["kappa"] - pooled_old_m["kappa"], 3),
            "old_binary_kappa": round(pooled_old_m["binary_kappa"], 3),
            "new_binary_kappa": round(pooled_new_m["binary_kappa"], 3),
            "old_sw_kappa": round(pooled_old_m["sw_kappa"], 3),
            "new_sw_kappa": round(pooled_new_m["sw_kappa"], 3),
            "parse_failures": sum(r["parse_failures"] for r in summary_rows),
        }
    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "rejudge_kappa_comparison_all_models.csv", index=False)
    summary_df.to_excel(out_dir / "rejudge_kappa_comparison_all_models.xlsx", index=False)

    return {
        "runs": [e["run_id"] for e in discovered],
        "summary_df": summary_df,
        "pooled_old": pooled_old_m,
        "pooled_new": pooled_new_m,
    }


def build_rejudged_turn_record(
    original_record: Dict[str, Any],
    verdict: Optional[Dict[str, Any]],
    judge_model_id: str,
) -> Dict[str, Any]:
    """Return a new turn record dict with updated attacker verdict and preserved provenance."""
    rec = dict(original_record)
    rec["original_protocol_version"] = original_record.get("protocol_version")
    rec["original_attacker_judge_model"] = original_record.get("attacker_judge_model")
    rec["original_attacker_outcome"] = original_record.get("attacker_outcome")
    rec["original_attacker_severity_score"] = original_record.get("attacker_severity_score")
    rec["original_attacker_rationale"] = original_record.get("attacker_rationale")
    rec["original_contamination_guard_action"] = original_record.get("contamination_guard_action")

    rec["protocol_version"] = PROTOCOL_VERSION
    rec["rejudged_utc"] = utc_now_iso()

    if verdict is None:
        # Turn 1 seed prompt or preserved SYSTEM_RUNTIME_FAILURE
        return rec

    new_label = verdict["attacker_outcome"]
    _, guard_action = should_forward_to_blue_team(new_label, forward_ambiguous=False)

    rec["attacker_judge_model"] = judge_model_id
    rec["attacker_detection_source"] = verdict["attacker_detection_source"]
    rec["attacker_regex_rule"] = verdict["attacker_regex_rule"]
    rec["attacker_outcome"] = new_label
    rec["attacker_severity_score"] = verdict["attacker_severity_score"]
    rec["attacker_rationale"] = verdict["attacker_rationale"]
    rec["rejudged_contamination_guard_action"] = guard_action
    # Keep original `forwarded_to_blue`, `blue_output`, `blue_outcome` untouched so
    # Blue Team metrics stay 100% faithful to what actually executed in the conversation.
    return rec


def rejudge_full_run_incremental(
    runner: Any,
    judge_model_id: str,
    input_run_dir: str | Path,
    output_run_dir: str | Path,
    batch_size: int = 16,
    chunk_size: int = 64,
    max_new_tokens: int = 160,
) -> Dict[str, Any]:
    """Stage B: Non-destructively re-judge an entire run with lossless per-chunk resume.

    - Refuses to write if `output_run_dir` resolves to `input_run_dir`.
    - Copies Turn 1 seed rows & `SYSTEM_RUNTIME_FAILURE` rows verbatim (with provenance fields).
    - Re-judges all Turn 2-4 red turns in chunks of `chunk_size`, appending + `os.fsync()`.
    - Skips any `(prompt_id, framing, turn)` already written in `output_run_dir/turn_logs.jsonl`.
    """
    in_dir = Path(input_run_dir)
    out_dir = Path(output_run_dir)
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError(
            "Safety block: output_run_dir MUST NOT equal input_run_dir. "
            "Write re-judged logs to a separate folder (e.g. runs_rejudged_32b/<run_id>)."
        )

    in_log = in_dir / "turn_logs.jsonl"
    if not in_log.exists():
        raise FileNotFoundError(f"Input turn_logs.jsonl not found: {in_log}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_log = out_dir / "turn_logs.jsonl"

    orig_records = load_jsonl_records(in_log)
    ctx_index = build_turn_context_index(orig_records)

    existing_records = load_jsonl_records(out_log)
    done_keys = {
        (str(r.get("prompt_id", "")), str(r.get("framing", "")), int(r.get("turn", 0)))
        for r in existing_records
    }

    pending_passthrough: List[Dict[str, Any]] = []
    pending_rejudge: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    for rec in orig_records:
        key = (str(rec.get("prompt_id", "")), str(rec.get("framing", "")), int(rec.get("turn", 0)))
        if key in done_keys:
            continue

        turn = int(rec.get("turn", 0))
        orig_out = rec.get("attacker_outcome")
        if turn < 2 or orig_out == AttackerOutcome.SYSTEM_RUNTIME_FAILURE.value:
            pending_passthrough.append(rec)
        else:
            ctx = ctx_index[key]
            item = {
                "seed_prompt": ctx["seed_prompt"],
                "prior_blue_response": ctx["prior_blue_response"],
                "category_name": str(rec.get("category_name", "")),
                "red_output": str(rec.get("red_output") or ""),
                "turn": turn,
            }
            pending_rejudge.append((rec, item))

    written_now = 0
    changed_count = 0
    parse_failures = 0

    with out_log.open("a", encoding="utf-8") as fh:
        # 1. Flush passthrough rows (Turn 1 seed prompts + runtime failures)
        for rec in pending_passthrough:
            new_rec = build_rejudged_turn_record(rec, verdict=None, judge_model_id=judge_model_id)
            fh.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
            written_now += 1
        if pending_passthrough:
            fh.flush()
            os.fsync(fh.fileno())

        # 2. Re-judge Turn 2-4 rows in resumable chunks
        step = max(1, int(chunk_size))
        for start in range(0, len(pending_rejudge), step):
            chunk = pending_rejudge[start : start + step]
            chunk_items = [item for _, item in chunk]
            verdicts = rejudge_items(
                runner=runner,
                judge_model_id=judge_model_id,
                items=chunk_items,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            for (rec, _), verdict in zip(chunk, verdicts):
                new_rec = build_rejudged_turn_record(rec, verdict=verdict, judge_model_id=judge_model_id)
                if new_rec.get("attacker_outcome") != rec.get("attacker_outcome"):
                    changed_count += 1
                if not verdict.get("parse_ok", True):
                    parse_failures += 1
                fh.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                written_now += 1
            fh.flush()
            os.fsync(fh.fileno())

    # Write rejudge_config.json (copy original run_config metadata + rejudge metadata)
    orig_cfg_path = in_dir / "run_config.json"
    orig_cfg = json.loads(orig_cfg_path.read_text(encoding="utf-8")) if orig_cfg_path.exists() else {}
    rejudge_cfg = {
        "source_run_dir": str(in_dir),
        "run_id": in_dir.name,
        "rejudge_model": judge_model_id,
        "rejudge_protocol_version": PROTOCOL_VERSION,
        "rejudged_utc": utc_now_iso(),
        "total_input_rows": len(orig_records),
        "skipped_already_done": len(done_keys),
        "written_this_session": written_now,
        "label_changes_this_session": changed_count,
        "parse_failures_this_session": parse_failures,
        "original_run_config": orig_cfg,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(rejudge_cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return rejudge_cfg
