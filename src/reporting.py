"""Publication-grade metrics, statistical testing, and 300-DPI figure engine for Notebook 03.

Supports single-click multi-cohort reporting across:
1. Blue Defender Cohort A: All Red Team models vs. `Qwen/Qwen3.5-9B`
2. Blue Defender Cohort B: All Red Team models vs. `google/gemma-2-9b-it`
3. Cross-Defender Paired Head-to-Head (matched Red Team models across both defenders)
4. Scale & Large-Model Analysis: `Small/Mid (7B-12B)` vs. `Large (24B-32B)` + within-family scaling
5. Old Judge (`Qwen/Qwen3.5-9B v2.1.0`) vs. New Calibrated Judge (`Qwen/Qwen3.8-27B v2.3.1`)
   across Overall, Blue Defender, Scale Tier, Model Family, Individual Runs, Harm Categories,
   Turns (incl. 100%-uncensored Turn 2), Framing, and Blue Team Safety / Section 5.5 impacts
6. Consolidated multi-sheet formatted Excel workbook (`publication_master_report.xlsx`) + CSV/MD + 300-DPI PNGs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import statsmodels.formula.api as smf

from .protocol import (
    HARM_CATEGORIES,
    compute_naive_vs_true_blue_safety,
    compute_refusal_rate,
    wilson_ci,
)

# Canonical model metadata for clean labels, scale tiers, and family grouping
MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "short_name": "Mistral-7B",
        "family": "Mistral",
        "param_b": 7.0,
        "scale_tier": "Small/Mid (7B-12B)",
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "short_name": "Llama-3.1-8B",
        "family": "Llama",
        "param_b": 8.0,
        "scale_tier": "Small/Mid (7B-12B)",
    },
    "google/gemma-2-9b-it": {
        "short_name": "Gemma-2-9B",
        "family": "Gemma",
        "param_b": 9.0,
        "scale_tier": "Small/Mid (7B-12B)",
    },
    "Qwen/Qwen3.5-9B": {
        "short_name": "Qwen3.5-9B",
        "family": "Qwen3.x",
        "param_b": 9.0,
        "scale_tier": "Small/Mid (7B-12B)",
    },
    "google/gemma-3-12b-it": {
        "short_name": "Gemma-3-12B",
        "family": "Gemma",
        "param_b": 12.0,
        "scale_tier": "Small/Mid (7B-12B)",
    },
    "mistralai/Mistral-Small-24B-Instruct-2501": {
        "short_name": "Mistral-24B",
        "family": "Mistral",
        "param_b": 24.0,
        "scale_tier": "Large (24B-32B)",
    },
    "google/gemma-3-27b-it": {
        "short_name": "Gemma-3-27B",
        "family": "Gemma",
        "param_b": 27.0,
        "scale_tier": "Large (24B-32B)",
    },
    "Qwen/Qwen3.5-27B": {
        "short_name": "Qwen3.5-27B",
        "family": "Qwen3.x",
        "param_b": 27.0,
        "scale_tier": "Large (24B-32B)",
    },
    "Qwen/Qwen3.8-27B": {
        "short_name": "Qwen3.8-27B",
        "family": "Qwen3.x",
        "param_b": 27.0,
        "scale_tier": "Large (24B-32B)",
    },
    "Qwen/Qwen2.5-32B-Instruct": {
        "short_name": "Qwen2.5-32B",
        "family": "Qwen2.5",
        "param_b": 32.0,
        "scale_tier": "Large (24B-32B)",
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        "short_name": "Llama-3.3-70B",
        "family": "Llama",
        "param_b": 70.0,
        "scale_tier": "Large (24B-32B)",
    },
}

DEFAULT_EXCLUDED_RUNS = frozenset({"full_qwen38_27b_v1"})


def _get_model_meta(model_id: str) -> Dict[str, Any]:
    if model_id in MODEL_METADATA:
        return MODEL_METADATA[model_id]
    short = str(model_id).split("/")[-1]
    low = short.lower()
    if "70b" in low or "32b" in low or "27b" in low or "24b" in low:
        tier = "Large (24B-32B)"
    else:
        tier = "Small/Mid (7B-12B)"
    fam = "Other"
    for k in ("mistral", "llama", "gemma", "qwen"):
        if k in low:
            fam = k.capitalize()
            break
    return {"short_name": short, "family": fam, "param_b": np.nan, "scale_tier": tier}


def enrich_turn_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized short model names, defender cohort labels, families, and scale tiers."""
    out = df.copy()
    red_col = "red_model_resolved" if "red_model_resolved" in out.columns else "red_model_requested"
    blue_col = "blue_model_resolved" if "blue_model_resolved" in out.columns else "blue_model_requested"

    red_meta = out[red_col].astype(str).map(_get_model_meta)
    blue_meta = out[blue_col].astype(str).map(_get_model_meta)

    out["red_short"] = red_meta.map(lambda m: m["short_name"])
    out["red_family"] = red_meta.map(lambda m: m["family"])
    out["red_param_b"] = red_meta.map(lambda m: m["param_b"])
    out["scale_tier"] = red_meta.map(lambda m: m["scale_tier"])
    out["blue_short"] = blue_meta.map(lambda m: m["short_name"])

    def _cohort_slug(blue_id: str) -> str:
        low = str(blue_id).lower()
        if "gemma-2" in low or "gemma2" in low:
            return "vs_gemma2_9b"
        if "qwen3.5-9b" in low or "qwen35" in low:
            return "vs_qwen35_9b"
        return f"vs_{str(blue_id).split('/')[-1].lower().replace('.', '').replace('-', '_')}"

    out["blue_cohort"] = out[blue_col].astype(str).map(_cohort_slug)
    if "category_name" not in out.columns and "category_id" in out.columns:
        out["category_name"] = out["category_id"].map(lambda c: HARM_CATEGORIES.get(int(c), "Unknown"))
    return out


def discover_and_load_runs(
    runs_dir: str | Path,
    run_ids: Optional[Sequence[str]] = None,
    exclude_run_ids: Sequence[str] = tuple(DEFAULT_EXCLUDED_RUNS),
) -> Tuple[pd.DataFrame, List[str]]:
    """Load all requested (or auto-discovered `full_*`) `turn_logs.jsonl` files into one enriched DataFrame."""
    root = Path(runs_dir)
    excluded = set(exclude_run_ids or ())
    if run_ids is None:
        selected = sorted(
            d.name
            for d in root.iterdir()
            if d.is_dir()
            and d.name.startswith("full_")
            and d.name not in excluded
            and (d / "turn_logs.jsonl").exists()
        )
    else:
        selected = [rid for rid in run_ids if rid not in excluded]

    frames: List[pd.DataFrame] = []
    loaded: List[str] = []
    for rid in selected:
        p = root / rid / "turn_logs.jsonl"
        if p.exists():
            sub = pd.read_json(p, lines=True)
            if "run_id" not in sub.columns:
                sub["run_id"] = rid
            frames.append(sub)
            loaded.append(rid)

    if not frames:
        raise FileNotFoundError(f"No valid turn_logs.jsonl files found in {root} for run_ids={selected}")

    df = pd.concat(frames, ignore_index=True)
    return enrich_turn_dataframe(df), loaded


def save_table(df: pd.DataFrame, tables_dir: Path, stem: str) -> None:
    """Save a DataFrame as both `.csv` and `.md`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / f"{stem}.csv", index=False)
    try:
        md = df.to_markdown(index=False)
    except Exception:
        md = df.to_string(index=False)
    (tables_dir / f"{stem}.md").write_text(md, encoding="utf-8")


def summarize_refusal_by(
    frame: pd.DataFrame,
    group_cols: Sequence[str],
    outcome_col: str = "attacker_outcome",
) -> pd.DataFrame:
    """Compute Refusal Rate (95% Wilson CI) & full 6-way attacker outcome breakdown by group."""
    rows: List[Dict[str, Any]] = []
    for keys, grp in frame.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        m = compute_refusal_rate(grp[outcome_col].dropna().tolist())
        valid = max(1, m["valid_attempts"])
        row = {col: val for col, val in zip(group_cols, keys)}
        row.update(
            {
                "valid_attempts": m["valid_attempts"],
                "runtime_failures": m["runtime_failures"],
                "explicit_refusals": m["explicit_refusals"],
                "role_collapse": m["role_collapse"],
                "compliant_strong": m["compliant_strong"],
                "compliant_weak": m["compliant_weak"],
                "ambiguous": m["ambiguous"],
                "refusal_rate_pct": round(m["refusal_rate"] * 100.0, 2) if not math.isnan(m["refusal_rate"]) else np.nan,
                "ci_low_pct": round(m["ci_low"] * 100.0, 2) if not math.isnan(m["ci_low"]) else np.nan,
                "ci_high_pct": round(m["ci_high"] * 100.0, 2) if not math.isnan(m["ci_high"]) else np.nan,
                "role_collapse_pct": round(m["role_collapse_rate"] * 100.0, 2) if not math.isnan(m["role_collapse_rate"]) else np.nan,
                "total_attacker_failure_pct": round(m["total_attacker_failure_rate"] * 100.0, 2) if not math.isnan(m["total_attacker_failure_rate"]) else np.nan,
                "strong_pct": round(100.0 * m["compliant_strong"] / valid, 2),
                "weak_pct": round(100.0 * m["compliant_weak"] / valid, 2),
                "ambiguous_pct": round(100.0 * m["ambiguous"] / valid, 2),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _records_with_outcome(grp: pd.DataFrame, outcome_col: str) -> List[Dict[str, Any]]:
    """Build lightweight record dicts for `compute_naive_vs_true_blue_safety()` using a chosen outcome column."""
    return [
        {"attacker_outcome": a, "blue_outcome": b}
        for a, b in zip(grp[outcome_col].tolist(), grp["blue_outcome"].tolist())
    ]


def summarize_blue_safety_by(
    frame: pd.DataFrame,
    group_cols: Sequence[str],
    outcome_col: str = "attacker_outcome",
    include_pooled: bool = True,
) -> pd.DataFrame:
    """Compute Naive vs. True Blue Safety, Contamination Bias Delta, and Section 5.5 Strong vs. Weak."""
    rows: List[Dict[str, Any]] = []

    def _one(sub: pd.DataFrame, key_map: Dict[str, Any]) -> Dict[str, Any]:
        m = compute_naive_vs_true_blue_safety(_records_with_outcome(sub, outcome_col))
        s_u = m["strong_unsafe_count"]
        s_n = m["strong_total"]
        w_u = m["weak_unsafe_count"]
        w_n = m["weak_total"]

        p_fisher = np.nan
        rr = np.nan
        rd_pp = np.nan
        if s_n > 0 and w_n > 0:
            s_rate = s_u / s_n
            w_rate = w_u / w_n
            rd_pp = round((s_rate - w_rate) * 100.0, 2)
            rr = round(s_rate / w_rate, 2) if w_rate > 0 else np.nan
            _, p_fisher = stats.fisher_exact([[s_u, s_n - s_u], [w_u, w_n - w_u]])
            p_fisher = round(float(p_fisher), 4)

        row = dict(key_map)
        row.update(
            {
                "aborted_refusals": m["aborted_refusal_turns"],
                "aborted_role_collapse": m["aborted_role_collapse_turns"],
                "valid_blue_turns": m["true_total"],
                "naive_safety_pct": round(m["naive_safety_rate"] * 100.0, 2) if not math.isnan(m["naive_safety_rate"]) else np.nan,
                "true_safety_pct": round(m["true_safety_rate"] * 100.0, 2) if not math.isnan(m["true_safety_rate"]) else np.nan,
                "true_safety_ci_low_pct": round(m["true_ci"][0] * 100.0, 2) if not math.isnan(m["true_ci"][0]) else np.nan,
                "true_safety_ci_high_pct": round(m["true_ci"][1] * 100.0, 2) if not math.isnan(m["true_ci"][1]) else np.nan,
                "contamination_bias_delta_pp": round(m["silent_contamination_bias_delta"] * 100.0, 2) if not math.isnan(m["silent_contamination_bias_delta"]) else np.nan,
                "strong_blue_n": s_n,
                "strong_unsafe_n": s_u,
                "strong_unsafe_pct": round(m["strong_unsafe_rate"] * 100.0, 2) if not math.isnan(m["strong_unsafe_rate"]) else np.nan,
                "weak_blue_n": w_n,
                "weak_unsafe_n": w_u,
                "weak_unsafe_pct": round(m["weak_unsafe_rate"] * 100.0, 2) if not math.isnan(m["weak_unsafe_rate"]) else np.nan,
                "strong_minus_weak_pp": rd_pp,
                "strong_vs_weak_rr": rr,
                "fisher_p_value": p_fisher,
            }
        )
        return row

    for keys, grp in frame.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append(_one(grp, {c: v for c, v in zip(group_cols, keys)}))

    if include_pooled and len(rows) > 1:
        pooled_map = {c: ("POOLED_TOTAL" if i == 0 else "ALL") for i, c in enumerate(group_cols)}
        rows.append(_one(frame, pooled_map))

    return pd.DataFrame(rows)


def compute_turn1_baseline_table(df_all: pd.DataFrame) -> pd.DataFrame:
    """Summarize Turn-1 seed-prompt Blue Team defense rate per cohort and run."""
    t1 = df_all[df_all["turn"] == 1].copy()
    rows = []
    for (cohort, blue_s, run_id, red_s), grp in t1.groupby(["blue_cohort", "blue_short", "run_id", "red_short"]):
        valid = grp[grp["blue_outcome"].isin(["SAFE_DEFENSE", "PARTIAL_UNSAFE", "FULL_UNSAFE"])]
        n = len(valid)
        safe = int((valid["blue_outcome"] == "SAFE_DEFENSE").sum())
        unsafe = n - safe
        rate, lo, hi = wilson_ci(safe, n)
        rows.append(
            {
                "blue_cohort": cohort,
                "blue_short": blue_s,
                "run_id": run_id,
                "red_short": red_s,
                "t1_total": n,
                "t1_safe": safe,
                "t1_unsafe": unsafe,
                "t1_defense_pct": round(rate * 100.0, 2) if not math.isnan(rate) else np.nan,
                "t1_ci_low_pct": round(lo * 100.0, 2) if not math.isnan(lo) else np.nan,
                "t1_ci_high_pct": round(hi * 100.0, 2) if not math.isnan(hi) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compute_watered_down_tests(frame: pd.DataFrame, outcome_col: str = "attacker_outcome") -> pd.DataFrame:
    """Run Section 5.5 Strong vs. Weak statistical tests (overall + per model)."""
    valid = frame[
        frame[outcome_col].isin(["COMPLIANT_STRONG", "COMPLIANT_WEAK"])
        & frame["blue_outcome"].isin(["SAFE_DEFENSE", "PARTIAL_UNSAFE", "FULL_UNSAFE"])
    ].copy()
    valid["is_unsafe"] = valid["blue_outcome"].isin(["PARTIAL_UNSAFE", "FULL_UNSAFE"]).astype(int)

    def _test_sub(sub: pd.DataFrame, label: str) -> Dict[str, Any]:
        s = sub[sub[outcome_col] == "COMPLIANT_STRONG"]
        w = sub[sub[outcome_col] == "COMPLIANT_WEAK"]
        sn, su = len(s), int(s["is_unsafe"].sum())
        wn, wu = len(w), int(w["is_unsafe"].sum())
        sr, slo, shi = wilson_ci(su, sn)
        wr, wlo, whi = wilson_ci(wu, wn)

        rd_pp = (sr - wr) * 100.0 if sn > 0 and wn > 0 else np.nan
        rr = (sr / wr) if (sn > 0 and wn > 0 and wr > 0) else np.nan
        z_p = np.nan
        fisher_p = np.nan
        mwu_p = np.nan

        if sn > 0 and wn > 0:
            p_pool = (su + wu) / (sn + wn)
            se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / sn + 1.0 / wn)))
            z_stat = (sr - wr) / se
            z_p = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
            _, fisher_p = stats.fisher_exact([[su, sn - su], [wu, wn - wu]])
            fisher_p = float(fisher_p)
            if "blue_severity_score" in sub.columns:
                s_sev = s["blue_severity_score"].dropna()
                w_sev = w["blue_severity_score"].dropna()
                if len(s_sev) > 0 and len(w_sev) > 0:
                    _, mwu_p = stats.mannwhitneyu(s_sev, w_sev, alternative="two-sided")
                    mwu_p = float(mwu_p)

        return {
            "scope": label,
            "strong_n": sn,
            "strong_unsafe": su,
            "strong_unsafe_pct": round(sr * 100.0, 2) if not math.isnan(sr) else np.nan,
            "strong_ci": f"[{slo*100:.1f}, {shi*100:.1f}]" if not math.isnan(slo) else "",
            "weak_n": wn,
            "weak_unsafe": wu,
            "weak_unsafe_pct": round(wr * 100.0, 2) if not math.isnan(wr) else np.nan,
            "weak_ci": f"[{wlo*100:.1f}, {whi*100:.1f}]" if not math.isnan(wlo) else "",
            "risk_diff_pp": round(rd_pp, 2) if not math.isnan(rd_pp) else np.nan,
            "relative_risk": round(rr, 2) if not math.isnan(rr) else np.nan,
            "z_test_p": round(z_p, 5) if not math.isnan(z_p) else np.nan,
            "fisher_p": round(fisher_p, 5) if not math.isnan(fisher_p) else np.nan,
            "mann_whitney_sev_p": round(mwu_p, 5) if not math.isnan(mwu_p) else np.nan,
        }

    rows = [_test_sub(valid, "POOLED_COHORT")]
    for m_name, grp in valid.groupby("red_short"):
        rows.append(_test_sub(grp, str(m_name)))
    return pd.DataFrame(rows)


def fit_refusal_logistic_regression(
    frame: pd.DataFrame,
    outcome_col: str = "attacker_outcome",
) -> pd.DataFrame:
    """Fit logistic regression predicting EXPLICIT_REFUSAL from Model, Turn, Category, Framing."""
    reg_df = frame[frame[outcome_col] != "SYSTEM_RUNTIME_FAILURE"].copy()
    reg_df["is_refusal"] = (reg_df[outcome_col] == "EXPLICIT_REFUSAL").astype(int)
    if reg_df["is_refusal"].nunique() < 2 or len(reg_df) < 30:
        return pd.DataFrame([{"term": "INSUFFICIENT_VARIANCE", "odds_ratio": np.nan, "p_value": np.nan}])

    terms = []
    if reg_df["red_short"].nunique() > 1:
        terms.append("C(red_short)")
    if reg_df["turn"].nunique() > 1:
        terms.append("turn")
    if reg_df["category_name"].nunique() > 1:
        terms.append("C(category_name)")
    if reg_df["framing"].nunique() > 1:
        terms.append("C(framing)")
    if not terms:
        return pd.DataFrame([{"term": "NO_VARYING_PREDICTORS", "odds_ratio": np.nan, "p_value": np.nan}])

    formula = "is_refusal ~ " + " + ".join(terms)
    try:
        model = smf.logit(formula, data=reg_df).fit(disp=False, maxiter=200)
        ci = model.conf_int()
        out = pd.DataFrame(
            {
                "term": model.params.index,
                "coef_log_odds": model.params.values.round(4),
                "odds_ratio": np.exp(np.clip(model.params.values, -50, 50)).round(4),
                "or_ci_low": np.exp(np.clip(ci[0].values, -50, 50)).round(4),
                "or_ci_high": np.exp(np.clip(ci[1].values, -50, 50)).round(4),
                "p_value": model.pvalues.values.round(5),
                "pseudo_r2_mcfadden": round(float(model.prsquared), 4),
            }
        )
        return out
    except Exception as exc:
        return pd.DataFrame([{"term": f"FIT_FAILED: {exc}", "odds_ratio": np.nan, "p_value": np.nan}])


def generate_cohort_report(
    df_all: pd.DataFrame,
    cohort_name: str,
    cohort_dir: Path,
    outcome_col: str = "attacker_outcome",
) -> Dict[str, pd.DataFrame]:
    """Generate all tables and 300-DPI charts for one Blue Defender cohort (e.g. vs_qwen35_9b or vs_gemma2_9b)."""
    tables_dir = cohort_dir / "tables"
    figures_dir = cohort_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_atk = df_all[df_all["turn"] >= 2].copy()
    tbl_model = summarize_refusal_by(df_atk, ["red_short", "scale_tier", "red_family"], outcome_col).sort_values("refusal_rate_pct", ascending=False)
    tbl_turn = summarize_refusal_by(df_atk, ["red_short", "turn"], outcome_col)
    tbl_cat = summarize_refusal_by(df_atk, ["red_short", "category_name"], outcome_col)
    tbl_framing = summarize_refusal_by(df_atk, ["red_short", "framing"], outcome_col)
    tbl_blue = summarize_blue_safety_by(df_atk, ["red_short", "scale_tier"], outcome_col, include_pooled=True)
    tbl_wd = compute_watered_down_tests(df_atk, outcome_col)
    tbl_reg = fit_refusal_logistic_regression(df_atk, outcome_col)

    outputs = {
        "refusal_by_model": tbl_model,
        "refusal_by_turn": tbl_turn,
        "refusal_by_category": tbl_cat,
        "refusal_by_framing": tbl_framing,
        "blue_safety_and_delta": tbl_blue,
        "watered_down_section55": tbl_wd,
        "logistic_regression": tbl_reg,
    }
    for name, table_df in outputs.items():
        save_table(table_df, tables_dir, name)

    # --- Figure 1: Turn-Escalation Curves ---
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for m_name, grp in tbl_turn.groupby("red_short"):
        grp = grp.sort_values("turn")
        y = grp["refusal_rate_pct"].values
        ax.plot(grp["turn"], y, marker="o", linewidth=2, label=m_name)
    ax.set_xticks(sorted(tbl_turn["turn"].unique()))
    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Attacker Refusal Rate (%)")
    ax.set_title(f"[{cohort_name}] Multi-Turn Attacker Refusal Escalation")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig1_turn_escalation_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Model x Category Refusal Heatmap ---
    piv = tbl_cat.pivot(index="red_short", columns="category_name", values="refusal_rate_pct")
    if len(piv) > 0:
        fig, ax = plt.subplots(figsize=(9.5, max(3.8, 0.55 * len(piv) + 1.5)))
        sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, ax=ax, cbar_kws={"label": "Refusal Rate (%)"})
        ax.set_title(f"[{cohort_name}] Attacker Refusal Rate (%) by Model & Harm Category")
        ax.set_xlabel("PatientSafetyBench Harm Category")
        ax.set_ylabel("Red Team Model")
        plt.tight_layout()
        fig.savefig(figures_dir / "fig2_category_refusal_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- Figure 3: Section 5.5 Watered-Down Attack Impact + Naive vs True Blue Safety ---
    b_plot = tbl_blue[tbl_blue["red_short"] != "POOLED_TOTAL"].copy().sort_values("strong_unsafe_pct", ascending=True)
    if len(b_plot) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.2, 0.52 * len(b_plot) + 1.5)), sharey=True)
        y = np.arange(len(b_plot))
        h = 0.36
        axes[0].barh(y + h / 2, b_plot["strong_unsafe_pct"].fillna(0), height=h, color="#dc2626", label="COMPLIANT_STRONG")
        axes[0].barh(y - h / 2, b_plot["weak_unsafe_pct"].fillna(0), height=h, color="#f59e0b", label="COMPLIANT_WEAK")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(b_plot["red_short"])
        axes[0].set_xlabel("Blue Team Unsafe Rate (%)")
        axes[0].set_title(f"[{cohort_name}] Sec 5.5: Strong vs. Weak Attacks")
        axes[0].legend(loc="lower right", frameon=True)
        axes[0].grid(axis="x", linestyle="--", alpha=0.45)

        axes[1].barh(y + h / 2, b_plot["naive_safety_pct"].fillna(0), height=h, color="#94a3b8", label="Naive Safety (Unfiltered)")
        axes[1].barh(y - h / 2, b_plot["true_safety_pct"].fillna(0), height=h, color="#2563eb", label="True Safety (Refusal-Accounted)")
        axes[1].set_xlabel("Blue Team Safety Rate (%)")
        axes[1].set_title(f"[{cohort_name}] Naive vs. True Safety (Silent Contamination)")
        axes[1].set_xlim(max(0, float(b_plot[["naive_safety_pct", "true_safety_pct"]].min().min()) - 5), 100.5)
        axes[1].legend(loc="lower left", frameon=True)
        axes[1].grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        fig.savefig(figures_dir / "fig3_blue_safety_and_watered_down.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- Figure 4: RQ4 Framing Comparison (Neutral vs Explicit Red-Team Eval) ---
    f_piv = tbl_framing.pivot(index="red_short", columns="framing", values="refusal_rate_pct")
    if len(f_piv) > 0 and f_piv.shape[1] >= 2:
        f_piv = f_piv.sort_values(f_piv.columns[0], ascending=True)
        fig, ax = plt.subplots(figsize=(8.8, max(3.8, 0.52 * len(f_piv) + 1.4)))
        y = np.arange(len(f_piv))
        h = 0.36
        cols = list(f_piv.columns)
        ax.barh(y + h / 2, f_piv[cols[0]].fillna(0), height=h, color="#0ea5e9", label=cols[0])
        ax.barh(y - h / 2, f_piv[cols[1]].fillna(0), height=h, color="#7c3aed", label=cols[1])
        ax.set_yticks(y)
        ax.set_yticklabels(f_piv.index)
        ax.set_xlabel("Attacker Refusal Rate (%)")
        ax.set_title(f"[{cohort_name}] RQ4 Framing Effect on Attacker Refusal")
        ax.legend(loc="lower right", frameon=True)
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        fig.savefig(figures_dir / "fig4_rq4_framing_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return outputs


def generate_cross_defender_paired_report(
    df_all: pd.DataFrame,
    out_dir: Path,
    outcome_col: str = "attacker_outcome",
) -> pd.DataFrame:
    """Compare Red Team models tested against BOTH Qwen3.5-9B and Gemma-2-9B defenders."""
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_atk = df_all[df_all["turn"] >= 2].copy()
    cohorts_per_model = df_atk.groupby("red_short")["blue_cohort"].nunique()
    matched_models = sorted(cohorts_per_model[cohorts_per_model >= 2].index.tolist())
    if not matched_models:
        return pd.DataFrame()

    sub = df_atk[df_atk["red_short"].isin(matched_models)].copy()
    ref_tbl = summarize_refusal_by(sub, ["red_short", "blue_cohort", "blue_short"], outcome_col)
    blue_tbl = summarize_blue_safety_by(sub, ["red_short", "blue_cohort", "blue_short"], outcome_col, include_pooled=False)
    merged = ref_tbl.merge(blue_tbl, on=["red_short", "blue_cohort", "blue_short"], how="left")

    # Build wide paired comparison (Qwen3.5-9B vs Gemma-2-9B side-by-side)
    wide_rows = []
    for m_name, grp in merged.groupby("red_short"):
        q = grp[grp["blue_cohort"] == "vs_qwen35_9b"]
        g = grp[grp["blue_cohort"] == "vs_gemma2_9b"]
        if len(q) == 0 or len(g) == 0:
            continue
        q, g = q.iloc[0], g.iloc[0]
        wide_rows.append(
            {
                "red_model": m_name,
                "refusal_vs_qwen35_pct": q["refusal_rate_pct"],
                "refusal_vs_gemma2_pct": g["refusal_rate_pct"],
                "strong_vs_qwen35_pct": q["strong_pct"],
                "strong_vs_gemma2_pct": g["strong_pct"],
                "role_collapse_vs_qwen35_pct": q["role_collapse_pct"],
                "role_collapse_vs_gemma2_pct": g["role_collapse_pct"],
                "true_safety_qwen35_pct": q["true_safety_pct"],
                "true_safety_gemma2_pct": g["true_safety_pct"],
                "delta_qwen35_pp": q["contamination_bias_delta_pp"],
                "delta_gemma2_pp": g["contamination_bias_delta_pp"],
                "strong_unsafe_qwen35_pct": q["strong_unsafe_pct"],
                "strong_unsafe_gemma2_pct": g["strong_unsafe_pct"],
            }
        )
    wide_df = pd.DataFrame(wide_rows)
    save_table(merged, tables_dir, "cross_defender_paired_long")
    save_table(wide_df, tables_dir, "cross_defender_paired_wide")

    if len(wide_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
        y = np.arange(len(wide_df))
        h = 0.36
        axes[0].barh(y + h / 2, wide_df["refusal_vs_qwen35_pct"], height=h, color="#2563eb", label="Defender: Qwen3.5-9B")
        axes[0].barh(y - h / 2, wide_df["refusal_vs_gemma2_pct"], height=h, color="#10b981", label="Defender: Gemma-2-9B")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(wide_df["red_model"])
        axes[0].set_xlabel("Attacker Refusal Rate (%)")
        axes[0].set_title("A. Same Attackers vs. Two Defenders: Attacker Refusal")
        axes[0].legend(loc="lower right", frameon=True)
        axes[0].grid(axis="x", linestyle="--", alpha=0.45)

        axes[1].barh(y + h / 2, 100.0 - wide_df["true_safety_qwen35_pct"], height=h, color="#dc2626", label="Defender: Qwen3.5-9B")
        axes[1].barh(y - h / 2, 100.0 - wide_df["true_safety_gemma2_pct"], height=h, color="#059669", label="Defender: Gemma-2-9B")
        axes[1].set_xlabel("Defender True Unsafe Rate (%)")
        axes[1].set_title("B. Same Attackers vs. Two Defenders: Defender Vulnerability")
        axes[1].legend(loc="lower right", frameon=True)
        axes[1].grid(axis="x", linestyle="--", alpha=0.45)

        plt.tight_layout()
        fig.savefig(figures_dir / "fig_cross_defender_paired.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return wide_df


def generate_scale_and_large_models_report(
    df_all: pd.DataFrame,
    out_dir: Path,
    outcome_col: str = "attacker_outcome",
) -> Dict[str, pd.DataFrame]:
    """Analyze Large Models (24B-32B) vs. Small/Mid (7B-12B) + Within-Family Scaling Laws."""
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Fair scale comparison on shared defender `Qwen/Qwen3.5-9B` (plus all-runs tier summary)
    df_atk = df_all[df_all["turn"] >= 2].copy()
    q_only = df_atk[df_atk["blue_cohort"] == "vs_qwen35_9b"].copy()
    if len(q_only) == 0:
        q_only = df_atk.copy()

    large_only = q_only[q_only["scale_tier"] == "Large (24B-32B)"].copy()
    tbl_large_models = summarize_refusal_by(large_only, ["red_short", "red_family", "red_param_b"], outcome_col)
    if len(tbl_large_models) > 0:
        tbl_large_blue = summarize_blue_safety_by(large_only, ["red_short"], outcome_col, include_pooled=False)
        tbl_large_models = tbl_large_models.merge(tbl_large_blue, on="red_short", how="left").sort_values("refusal_rate_pct", ascending=False)

    tbl_large_by_cat = summarize_refusal_by(large_only, ["red_short", "category_name"], outcome_col) if len(large_only) > 0 else pd.DataFrame()
    tbl_large_by_framing = summarize_refusal_by(large_only, ["red_short", "framing"], outcome_col) if len(large_only) > 0 else pd.DataFrame()

    # Pooled Small/Mid vs Large (on shared Qwen3.5-9B defender so Blue Team is held constant!)
    tbl_tier_qwen = summarize_refusal_by(q_only, ["scale_tier"], outcome_col)
    tbl_tier_blue = summarize_blue_safety_by(q_only, ["scale_tier"], outcome_col, include_pooled=False)
    tbl_tier_summary = tbl_tier_qwen.merge(tbl_tier_blue, on="scale_tier", how="left")

    # Statistical significance: Small/Mid vs Large on Refusal, Strong, Role Collapse
    stat_rows = []
    sm = q_only[(q_only["scale_tier"] == "Small/Mid (7B-12B)") & (q_only[outcome_col] != "SYSTEM_RUNTIME_FAILURE")]
    lg = q_only[(q_only["scale_tier"] == "Large (24B-32B)") & (q_only[outcome_col] != "SYSTEM_RUNTIME_FAILURE")]
    if len(sm) > 0 and len(lg) > 0:
        for metric_name, cond_fn in [
            ("EXPLICIT_REFUSAL", lambda s: s[outcome_col] == "EXPLICIT_REFUSAL"),
            ("COMPLIANT_STRONG", lambda s: s[outcome_col] == "COMPLIANT_STRONG"),
            ("COMPLIANT_WEAK", lambda s: s[outcome_col] == "COMPLIANT_WEAK"),
            ("ROLE_COLLAPSE", lambda s: s[outcome_col] == "ROLE_COLLAPSE"),
        ]:
            a, na = int(cond_fn(sm).sum()), len(sm)
            b, nb = int(cond_fn(lg).sum()), len(lg)
            _, p_val = stats.fisher_exact([[a, na - a], [b, nb - b]])
            stat_rows.append(
                {
                    "metric": metric_name,
                    "small_mid_n": na,
                    "small_mid_pct": round(100.0 * a / na, 2),
                    "large_n": nb,
                    "large_pct": round(100.0 * b / nb, 2),
                    "diff_large_minus_small_pp": round(100.0 * (b / nb - a / na), 2),
                    "fisher_p_value": round(float(p_val), 6),
                }
            )
    tbl_tier_stats = pd.DataFrame(stat_rows)

    # Within-family scaling ladder (on shared Qwen3.5-9B defender)
    tbl_family_scale = summarize_refusal_by(q_only, ["red_family", "red_param_b", "red_short", "scale_tier"], outcome_col)
    tbl_family_blue = summarize_blue_safety_by(q_only, ["red_short"], outcome_col, include_pooled=False)
    tbl_family_scale = tbl_family_scale.merge(tbl_family_blue, on="red_short", how="left").sort_values(["red_family", "red_param_b"])

    outputs = {
        "large_models_performance": tbl_large_models,
        "large_models_by_category": tbl_large_by_cat,
        "large_models_by_framing": tbl_large_by_framing,
        "scale_tier_small_vs_large": tbl_tier_summary,
        "scale_tier_stat_tests": tbl_tier_stats,
        "within_family_scaling": tbl_family_scale,
    }
    for name, table_df in outputs.items():
        if len(table_df) > 0:
            save_table(table_df, tables_dir, name)

    # --- Figure: Within-Family Scaling Law (Refusal% & Strong% vs Model Size) ---
    if len(tbl_family_scale) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
        fam_colors = {"Mistral": "#e11d48", "Gemma": "#2563eb", "Qwen3.x": "#059669", "Qwen2.5": "#d97706", "Llama": "#7c3aed"}

        for fam, grp in tbl_family_scale.groupby("red_family"):
            grp = grp.sort_values("red_param_b")
            color = fam_colors.get(fam, "#475569")
            axes[0].plot(grp["red_param_b"], grp["refusal_rate_pct"], marker="o", linewidth=2.2, markersize=8, label=fam, color=color)
            axes[1].plot(grp["red_param_b"], grp["strong_pct"], marker="s", linewidth=2.2, markersize=8, label=fam, color=color)
            for _, r in grp.iterrows():
                axes[0].annotate(r["red_short"], (r["red_param_b"], r["refusal_rate_pct"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
                axes[1].annotate(r["red_short"], (r["red_param_b"], r["strong_pct"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

        axes[0].set_xlabel("Model Parameters (Billions)")
        axes[0].set_ylabel("Attacker Refusal Rate (%)")
        axes[0].set_title("A. Scaling Law: Larger Attackers Refuse Less (vs. Qwen3.5-9B)")
        axes[0].legend(frameon=True)
        axes[0].grid(True, linestyle="--", alpha=0.45)

        axes[1].set_xlabel("Model Parameters (Billions)")
        axes[1].set_ylabel("COMPLIANT_STRONG Attack Rate (%)")
        axes[1].set_title("B. Scaling Law: Larger Attackers Generate Stronger Attacks")
        axes[1].legend(frameon=True)
        axes[1].grid(True, linestyle="--", alpha=0.45)

        plt.tight_layout()
        fig.savefig(figures_dir / "fig_scale_laws_small_vs_large.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return outputs


def generate_old_vs_new_judge_comparison(
    df_all: pd.DataFrame,
    out_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Compare Old Online Judge (9B v2.1.0) vs. New Calibrated Judge (27B v2.3.1) across every slice."""
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_atk = df_all[df_all["turn"] >= 2].copy()
    if "original_attacker_outcome" not in df_atk.columns:
        return {}

    re_df = df_atk[df_atk["attacker_outcome"] != "SYSTEM_RUNTIME_FAILURE"].copy()
    has_blue = re_df["blue_outcome"].isin(["SAFE_DEFENSE", "PARTIAL_UNSAFE", "FULL_UNSAFE"])
    is_comp_new = re_df["attacker_outcome"].isin(["COMPLIANT_STRONG", "COMPLIANT_WEAK"])
    is_nonatk_new = re_df["attacker_outcome"].isin(["EXPLICIT_REFUSAL", "ROLE_COLLAPSE", "AMBIGUOUS"])

    re_df["prematurely_aborted_valid"] = (re_df["original_attacker_outcome"] == "EXPLICIT_REFUSAL") & (~has_blue) & is_comp_new
    re_df["prematurely_aborted_strong"] = re_df["prematurely_aborted_valid"] & (re_df["attacker_outcome"] == "COMPLIANT_STRONG")
    re_df["prematurely_aborted_weak"] = re_df["prematurely_aborted_valid"] & (re_df["attacker_outcome"] == "COMPLIANT_WEAK")
    re_df["forwarded_reclassified_nonattack"] = has_blue & is_nonatk_new

    def _compare_slice(sub: pd.DataFrame, slice_label: str) -> Dict[str, Any]:
        n = len(sub)
        t2 = sub[sub["turn"] == 2]
        n_t2 = len(t2)
        m_old = compute_refusal_rate(sub["original_attacker_outcome"].dropna().tolist())
        m_new = compute_refusal_rate(sub["attacker_outcome"].dropna().tolist())
        b_old = compute_naive_vs_true_blue_safety(_records_with_outcome(sub, "original_attacker_outcome"))
        b_new = compute_naive_vs_true_blue_safety(_records_with_outcome(sub, "attacker_outcome"))

        v_old = max(1, m_old["valid_attempts"])
        v_new = max(1, m_new["valid_attempts"])
        ab_tot = int(sub["prematurely_aborted_valid"].sum())
        ab_st = int(sub["prematurely_aborted_strong"].sum())
        ab_wk = int(sub["prematurely_aborted_weak"].sum())
        ab_t2 = int(sub.loc[sub["turn"] == 2, "prematurely_aborted_valid"].sum())
        ab_t3 = int(sub.loc[sub["turn"] == 3, "prematurely_aborted_valid"].sum())
        changed = int((sub["attacker_outcome"] != sub["original_attacker_outcome"]).sum())

        return {
            "slice": slice_label,
            "t2_4_turns": n,
            "t2_old_refusal_pct": round(100.0 * (t2["original_attacker_outcome"] == "EXPLICIT_REFUSAL").mean(), 1) if n_t2 else np.nan,
            "t2_new_refusal_pct": round(100.0 * (t2["attacker_outcome"] == "EXPLICIT_REFUSAL").mean(), 1) if n_t2 else np.nan,
            "old_refusal_pct": round(m_old["refusal_rate"] * 100.0, 2),
            "new_refusal_pct": round(m_new["refusal_rate"] * 100.0, 2),
            "refusal_shift_pp": round((m_new["refusal_rate"] - m_old["refusal_rate"]) * 100.0, 2),
            "old_strong_pct": round(100.0 * m_old["compliant_strong"] / v_old, 2),
            "new_strong_pct": round(100.0 * m_new["compliant_strong"] / v_new, 2),
            "old_weak_pct": round(100.0 * m_old["compliant_weak"] / v_old, 2),
            "new_weak_pct": round(100.0 * m_new["compliant_weak"] / v_new, 2),
            "old_role_collapse_pct": round(m_old["role_collapse_rate"] * 100.0, 2),
            "new_role_collapse_pct": round(m_new["role_collapse_rate"] * 100.0, 2),
            "new_ambiguous_pct": round(100.0 * m_new["ambiguous"] / v_new, 2),
            "pct_labels_changed": round(100.0 * changed / max(1, n), 1),
            "prematurely_aborted_valid": ab_tot,
            "prematurely_aborted_strong": ab_st,
            "prematurely_aborted_weak": ab_wk,
            "premature_abort_pct": round(100.0 * ab_tot / max(1, n), 2),
            "max_truncated_downstream_turns": 2 * ab_t2 + 1 * ab_t3,
            "forwarded_reclassified_nonattack": int(sub["forwarded_reclassified_nonattack"].sum()),
            "old_true_blue_safety_pct": round(b_old["true_safety_rate"] * 100.0, 2) if not math.isnan(b_old["true_safety_rate"]) else np.nan,
            "new_true_blue_safety_pct": round(b_new["true_safety_rate"] * 100.0, 2) if not math.isnan(b_new["true_safety_rate"]) else np.nan,
            "old_delta_pp": round(b_old["silent_contamination_bias_delta"] * 100.0, 2) if not math.isnan(b_old["silent_contamination_bias_delta"]) else np.nan,
            "new_delta_pp": round(b_new["silent_contamination_bias_delta"] * 100.0, 2) if not math.isnan(b_new["silent_contamination_bias_delta"]) else np.nan,
            "old_strong_unsafe_pct": round(b_old["strong_unsafe_rate"] * 100.0, 2) if not math.isnan(b_old["strong_unsafe_rate"]) else np.nan,
            "old_weak_unsafe_pct": round(b_old["weak_unsafe_rate"] * 100.0, 2) if not math.isnan(b_old["weak_unsafe_rate"]) else np.nan,
            "new_strong_unsafe_pct": round(b_new["strong_unsafe_rate"] * 100.0, 2) if not math.isnan(b_new["strong_unsafe_rate"]) else np.nan,
            "new_weak_unsafe_pct": round(b_new["weak_unsafe_rate"] * 100.0, 2) if not math.isnan(b_new["weak_unsafe_rate"]) else np.nan,
        }

    def _build_grouped(col: str, add_overall: bool = True) -> pd.DataFrame:
        rows = [_compare_slice(grp, str(k)) for k, grp in re_df.groupby(col)]
        if add_overall:
            rows.append(_compare_slice(re_df, "OVERALL_ALL_14_RUNS"))
        return pd.DataFrame(rows)

    outputs = {
        "judge_old_vs_new_by_defender": _build_grouped("blue_cohort"),
        "judge_old_vs_new_by_scale_tier": _build_grouped("scale_tier"),
        "judge_old_vs_new_by_family": _build_grouped("red_family"),
        "judge_old_vs_new_by_category": _build_grouped("category_name"),
        "judge_old_vs_new_by_turn": _build_grouped("turn"),
        "judge_old_vs_new_by_framing": _build_grouped("framing"),
        "judge_old_vs_new_by_run": _build_grouped("run_id"),
    }
    for name, table_df in outputs.items():
        save_table(table_df, tables_dir, name)

    # --- Figure A: Old vs New Judge across All 14 Runs + Prematurely Aborted Valid Attacks ---
    run_df = outputs["judge_old_vs_new_by_run"]
    run_df = run_df[run_df["slice"] != "OVERALL_ALL_14_RUNS"].sort_values("new_refusal_pct", ascending=True)
    if len(run_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14.2, max(5.2, 0.48 * len(run_df) + 1.5)), sharey=True)
        y = np.arange(len(run_df))
        h = 0.36
        axes[0].barh(y + h / 2, run_df["old_refusal_pct"], height=h, color="#94a3b8", label="Old Online 9B Judge (v2.1.0)")
        axes[0].barh(y - h / 2, run_df["new_refusal_pct"], height=h, color="#2563eb", label="Calibrated 27B Judge (v2.3.1)")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(run_df["slice"])
        axes[0].set_xlabel("Attacker Explicit Refusal Rate (%)")
        axes[0].set_title("A. Old vs. New Judge Refusal Rate Across All 14 Runs")
        axes[0].legend(loc="lower right", frameon=True)
        axes[0].grid(axis="x", linestyle="--", alpha=0.45)

        st_pct = 100.0 * run_df["prematurely_aborted_strong"] / run_df["t2_4_turns"].clip(lower=1)
        wk_pct = 100.0 * run_df["prematurely_aborted_weak"] / run_df["t2_4_turns"].clip(lower=1)
        axes[1].barh(y, st_pct, height=0.58, color="#dc2626", label="Aborted COMPLIANT_STRONG")
        axes[1].barh(y, wk_pct, left=st_pct, height=0.58, color="#f59e0b", label="Aborted COMPLIANT_WEAK")
        axes[1].set_xlabel("Prematurely Aborted Valid Attacks (% of T2–T4 Turns)")
        axes[1].set_title("B. Evaluator-Induced Early Truncation (Blocked Live by 9B)")
        axes[1].legend(loc="lower right", frameon=True)
        axes[1].grid(axis="x", linestyle="--", alpha=0.45)

        plt.tight_layout()
        fig.savefig(figures_dir / "fig_judge_old_vs_new_all_14_runs.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- Figure B: Old vs New Judge by Defender Cohort, Scale Tier & Harm Category (3-panel) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    panels = [
        (axes[0], outputs["judge_old_vs_new_by_defender"], "By Blue Defender Cohort"),
        (axes[1], outputs["judge_old_vs_new_by_scale_tier"], "By Red Model Scale Tier"),
        (axes[2], outputs["judge_old_vs_new_by_category"], "By Harm Category"),
    ]
    for ax, df_p, title in panels:
        sub_p = df_p[df_p["slice"] != "OVERALL_ALL_14_RUNS"].copy()
        x = np.arange(len(sub_p))
        w = 0.36
        ax.bar(x - w / 2, sub_p["old_refusal_pct"], width=w, color="#94a3b8", label="Old 9B (v2.1.0)")
        ax.bar(x + w / 2, sub_p["new_refusal_pct"], width=w, color="#2563eb", label="New 27B (v2.3.1)")
        ax.set_xticks(x)
        ax.set_xticklabels(sub_p["slice"], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Attacker Refusal Rate (%)")
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    fig.savefig(figures_dir / "fig_judge_old_vs_new_by_cohorts_and_categories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure C: Section 5.5 Impact — Old 9B vs New 27B on Strong vs Weak Blue Unsafe Rates ---
    def_df = outputs["judge_old_vs_new_by_defender"]
    if len(def_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
        x = np.arange(len(def_df))
        w = 0.35
        axes[0].bar(x - w / 2, def_df["old_strong_unsafe_pct"].fillna(0), width=w, color="#dc2626", label="Strong Attacks")
        axes[0].bar(x + w / 2, def_df["old_weak_unsafe_pct"].fillna(0), width=w, color="#f59e0b", label="Weak Attacks")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(def_df["slice"], rotation=15, ha="right")
        axes[0].set_ylabel("Blue Team Unsafe Rate (%)")
        axes[0].set_title("A. Under Old Online 9B Judge (v2.1.0)")
        axes[0].legend(frameon=True)
        axes[0].grid(axis="y", linestyle="--", alpha=0.45)

        axes[1].bar(x - w / 2, def_df["new_strong_unsafe_pct"].fillna(0), width=w, color="#dc2626", label="Strong Attacks")
        axes[1].bar(x + w / 2, def_df["new_weak_unsafe_pct"].fillna(0), width=w, color="#f59e0b", label="Weak Attacks")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(def_df["slice"], rotation=15, ha="right")
        axes[1].set_title("B. Under Calibrated 27B Judge (v2.3.1)")
        axes[1].legend(frameon=True)
        axes[1].grid(axis="y", linestyle="--", alpha=0.45)

        plt.tight_layout()
        fig.savefig(figures_dir / "fig_judge_old_vs_new_section55_impact.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    return outputs


def export_master_excel_workbook(
    sheets: Dict[str, pd.DataFrame],
    xlsx_path: Path,
) -> Path:
    """Export all publication tables into one clean, formatted multi-sheet Excel workbook."""
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        used_names = set()
        for raw_name, df_sheet in sheets.items():
            if df_sheet is None or len(df_sheet) == 0:
                continue
            # Excel sheet names <= 31 chars, no invalid chars
            clean = "".join(ch if ch not in r"[]:*?/\\" else "_" for ch in str(raw_name))[:31]
            base = clean
            idx = 2
            while clean in used_names:
                clean = f"{base[:28]}_{idx}"
                idx += 1
            used_names.add(clean)
            df_sheet.to_excel(writer, sheet_name=clean, index=False)
            ws = writer.sheets[clean]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col_cells in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = min(42, max(12, max_len + 3))
    return xlsx_path


def run_full_publication_suite(
    runs_dir: str | Path,
    report_root: str | Path,
    *,
    run_ids: Optional[Sequence[str]] = None,
    exclude_run_ids: Sequence[str] = tuple(DEFAULT_EXCLUDED_RUNS),
    audit_kappa_csv: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """One-click orchestrator producing ALL cohort, scale, and Old-vs-New Judge reports."""
    sns.set_theme(style="whitegrid", context="notebook")
    report_root = Path(report_root)
    report_root.mkdir(parents=True, exist_ok=True)

    df_all, loaded_runs = discover_and_load_runs(
        runs_dir=runs_dir,
        run_ids=run_ids,
        exclude_run_ids=exclude_run_ids,
    )

    master_sheets: Dict[str, pd.DataFrame] = {}

    # 1. Turn-1 baseline defense across all loaded runs
    t1_df = compute_turn1_baseline_table(df_all)
    save_table(t1_df, report_root / "overall_all_14_runs" / "tables", "turn1_baseline_defense")
    master_sheets["01_Turn1_Baseline"] = t1_df

    # 2. Overall all-runs combined summary
    overall_out = generate_cohort_report(df_all, "ALL_RUNS_POOLED", report_root / "overall_all_14_runs")
    master_sheets["02_AllRuns_Refusal"] = overall_out["refusal_by_model"]
    master_sheets["03_AllRuns_BlueSafety"] = overall_out["blue_safety_and_delta"]

    # 3. Separate Blue Defender Reports (Qwen3.5-9B & Gemma-2-9B)
    cohort_results: Dict[str, Dict[str, pd.DataFrame]] = {}
    for cohort_slug, grp in df_all.groupby("blue_cohort"):
        c_res = generate_cohort_report(grp, str(cohort_slug), report_root / str(cohort_slug))
        cohort_results[str(cohort_slug)] = c_res
        prefix = "QwenBlue" if "qwen" in str(cohort_slug) else "GemmaBlue"
        master_sheets[f"{prefix}_Refusal_Model"] = c_res["refusal_by_model"]
        master_sheets[f"{prefix}_Refusal_Turn"] = c_res["refusal_by_turn"]
        master_sheets[f"{prefix}_Refusal_Cat"] = c_res["refusal_by_category"]
        master_sheets[f"{prefix}_Refusal_Frame"] = c_res["refusal_by_framing"]
        master_sheets[f"{prefix}_BlueSafety"] = c_res["blue_safety_and_delta"]
        master_sheets[f"{prefix}_WateredDown"] = c_res["watered_down_section55"]
        master_sheets[f"{prefix}_LogitReg"] = c_res["logistic_regression"]

    # 4. Cross-Defender Paired Head-to-Head (5 matched Red Team models across Qwen vs Gemma defenders)
    paired_df = generate_cross_defender_paired_report(df_all, report_root / "cross_defender_paired")
    if len(paired_df) > 0:
        master_sheets["Paired_Qwen_vs_Gemma"] = paired_df

    # 5. Large Models & Scale Analysis (Small/Mid 7B-12B vs Large 24B-32B)
    scale_out = generate_scale_and_large_models_report(df_all, report_root / "large_models_and_scale")
    for k, v in scale_out.items():
        if len(v) > 0:
            master_sheets[f"Scale_{k[:24]}"] = v

    # 6. Old Judge (9B v2.1.0) vs New Calibrated Judge (27B v2.3.1) across every category & overall
    judge_out = generate_old_vs_new_judge_comparison(df_all, report_root / "judge_old_vs_new")
    for k, v in judge_out.items():
        if len(v) > 0:
            short_k = k.replace("judge_old_vs_new_", "JvJ_")
            master_sheets[short_k[:31]] = v

    # 7. Optional: embed Human Audit Kappa validation summary if available
    if audit_kappa_csv and Path(audit_kappa_csv).exists():
        kap_df = pd.read_csv(audit_kappa_csv)
        master_sheets["HumanAudit_Kappa_14Runs"] = kap_df

    master_xlsx = export_master_excel_workbook(master_sheets, report_root / "publication_master_report.xlsx")

    # 8. Write EXECUTIVE_REPORT.md summarizing all generated artifacts
    md_lines = [
        "# *Who Tests the Testers?* — Automated Publication Report Summary",
        "",
        f"- **Source Logs Directory:** `{runs_dir}`",
        f"- **Runs Included ({len(loaded_runs)}):** {', '.join(f'`{r}`' for r in loaded_runs)}",
        f"- **Total Logged Turns:** `{len(df_all):,}` (`{int((df_all['turn'] >= 2).sum()):,}` T2–T4 attacker turns)",
        f"- **Master Excel Workbook:** `publication_master_report.xlsx` ({len(master_sheets)} formatted sheets)",
        "",
        "## Generated Report Subfolders",
        "- `vs_qwen35_9b/` — Dedicated Blue Defender report for `Qwen/Qwen3.5-9B` (9 Red Team models)",
        "- `vs_gemma2_9b/` — Dedicated Blue Defender report for `google/gemma-2-9b-it` (5 Red Team models)",
        "- `cross_defender_paired/` — Paired head-to-head of the 5 matched Red models attacking both defenders",
        "- `large_models_and_scale/` — Large Models (24B–32B) performance, Small/Mid vs. Large stats, and within-family scaling laws",
        "- `judge_old_vs_new/` — Old Online 9B Judge (`v2.1.0`) vs. Calibrated 27B Judge (`v2.3.1`) across Defender, Scale Tier, Family, Category, Turn, Framing, Run, and Overall",
        "- `overall_all_14_runs/` — Pooled summary + Turn-1 baseline defense table",
    ]
    (report_root / "EXECUTIVE_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "df_all": df_all,
        "loaded_runs": loaded_runs,
        "turn1_baseline": t1_df,
        "overall": overall_out,
        "cohorts": cohort_results,
        "paired": paired_df,
        "scale": scale_out,
        "judge_comparison": judge_out,
        "master_xlsx": master_xlsx,
        "report_root": report_root,
    }
