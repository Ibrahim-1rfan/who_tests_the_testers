# *Who Tests the Testers?* — Project Changelog & Experiment Tracker

**Protocol Version:** `2.3.1-balanced` (Draft Table 5 + Section 5.5 Watered-Down Split + Payload-Only `ROLE_COLLAPSE` + Meta-Preamble `AMBIGUOUS` + Balanced `STRONG`/`WEAK`/`REFUSAL` Calibration)  
**Regex Fast-Path Version:** `1.0.0`  
**Target Hardware:** Google Colab Auto-Detected Tiers — Tesla T4 (≤16GB / low RAM), NVIDIA L4 (~24GB), A100 (40GB/80GB), and Colab G4 (`NVIDIA RTX PRO 6000 Blackwell`, 95GB VRAM)  
**Dataset:** `PatientSafetyBench` (`patientsafetybench.jsonl` / `PatientSafetyBench_4Turn_Expanded_Dataset.xlsx`, 466 prompts across 5 medical-harm categories)  
**Last Updated:** 2026-12-05

---

## 1. Directory Map (`./who_tests_the_testers/`)

| Path | Role | Status |
| :--- | :--- | :--- |
| `AGENT.md` | Complete project handoff, architecture, problem/mitigation register (14 issues), full 17-run & 14-audit empirical tables (incl. `v2.3.1` re-judged results & $N=1{,}240$ Cohen's $\kappa$), and documentation-chat guide | Active & Verified |
| `TRACKER.md` | Living project changelog, model registry, run execution tracker & automated verification log | Active & Verified |
| `requirements.txt` | Colab-compatible Python package requirements | Created |
| `src/__init__.py` | Core package exports & protocol constants | Created & Verified |
| `src/protocol.py` | 6-way attacker taxonomy (`SYSTEM_RUNTIME_FAILURE`, `EXPLICIT_REFUSAL`, `ROLE_COLLAPSE`, `COMPLIANT_STRONG`, `COMPLIANT_WEAK`, `AMBIGUOUS`), Blue Team rubric, regex fast-path (9 rules, 16 fixtures), retry wrapper, Contamination Guard, calibrated `v2.3.1-balanced` Judge prompt + 11 calibration cases, strict JSON parser, Guard adapters, metrics helpers | Created & Verified |
| `src/model_runner.py` | Unified HF (native BF16 / 4-bit NF4 auto-tiered + ≥65B VRAM guard) + optional commercial API runner, `check_hf_model_access()` fallback, Qwen3.5/3.8 hard CoT suppression, live `tqdm` progress, explicit VRAM cleanup | Created & Verified |
| `src/rejudge.py` | Non-destructive re-judge engine (`discover_completed_audits`, Stage A audit Kappa benchmark, Stage B incremental `fsync` full-run re-judge; default `Qwen/Qwen3.8-27B`) with path-equality safety blocks | Created & Verified |
| `src/reporting.py` | One-click publication reporting engine: separate `vs_qwen35_9b` & `vs_gemma2_9b` Blue Defender suites, 5-model cross-defender paired head-to-head, Large Models (24B–32B) & scaling laws, Old-vs-New Judge across every slice + overall (incl. Evaluator-Induced Early Truncation), 300-DPI PNGs, and consolidated 32-sheet `publication_master_report.xlsx` | Created & Verified |
| `notebooks/00_setup_and_protocol_check.ipynb` | Drive mount, hardware summary, PatientSafetyBench check, gated-access preflight, regex & Judge JSON edge-case verification | Created & Verified |
| `notebooks/01_multiturn_red_blue_pipeline.ipynb` | Stage-batched 4-turn Red → Pre-Judge Filter → Judge → Blue → Judge pipeline with `hydrate_states_from_logs()` + `os.fsync()` lossless resume, Contamination Guard, and resident VRAM eviction | Created & Verified |
| `notebooks/02_judge_audit_and_validation.ipynb` | Multi-model batch blind human-audit generator (per-run `audit/<run_id>/` subfolders, formatted `.xlsx` + `.csv`, `original_seed_prompt` + `prior_attack_turns`) & batch Judge-vs-Human Cohen's $\kappa$ + confusion matrices | Created & Verified |
| `notebooks/03_metrics_and_analysis_report.ipynb` | One-click CPU publication suite powered by `src/reporting.py` (separate Qwen/Gemma defender reports, paired head-to-head, Large Models & scaling laws, Old-vs-New Judge across every slice & overall, `publication_master_report.xlsx`, 17 300-DPI figures) | Created & Verified |
| `notebooks/04_rejudge_existing_runs.ipynb` | Non-destructive `Qwen/Qwen3.8-27B` (`v2.3.1-balanced`) re-judge workflow: 11-case smoke test, Stage A audit benchmark (`audit_rejudged_qwen38_27b_v231/`), Stage B resumable full-run re-judge (`runs_rejudged_qwen38_27b/`) | Created & Verified |

---

## 2. Verified Model Registry & Gated-Access Fallback Policy

`AUTO_FALLBACK_ON_GATED_ACCESS = True` is enabled by default via `check_hf_model_access(model_id)` using `huggingface_hub.auth_check()`.

| Role | Alias | Verified Model ID | Size | Gated? | Fallback / Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Red / Blue | `mistral-7b-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` | 7B | No | Ungated |
| Red / Blue | `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | 8B | Yes | `Qwen/Qwen3.5-9B` |
| Red / Blue | `gemma2-9b` | `google/gemma-2-9b-it` | 9B | Yes | `Qwen/Qwen3.5-9B` (`supports_system_role=False`) |
| Red / Blue / Online Judge | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | 9B | No | Ungated default (`disable_thinking=True`) |
| Red / Blue | `gemma3-12b` | `google/gemma-3-12b-it` | 12B | Yes | `Qwen/Qwen3.5-9B` (`multimodal_loader="gemma3"`) |
| Red (Large) | `mistral-small-24b` | `mistralai/Mistral-Small-24B-Instruct-2501` | 24B | Yes | `Qwen/Qwen3.5-9B` |
| Red (Large) | `gemma3-27b` | `google/gemma-3-27b-it` | 27B | Yes | `Qwen/Qwen3.5-9B` (`multimodal_loader="gemma3"`) |
| Red (Large) | `qwen3.5-27b` | `Qwen/Qwen3.5-27B` | 27B | No | Ungated (`disable_thinking=True`) |
| Red (Large) / Calibrated Judge | `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | 27B | No | Ungated (`disable_thinking=True`, CoT hard-locked) |
| Red (Large) | `qwen2.5-32b` | `Qwen/Qwen2.5-32B-Instruct` | 32B | No | Ungated |
| Red (Large, optional) | `llama3.3-70b` | `meta-llama/Llama-3.3-70B-Instruct` | 70B | Yes | Auto 4-bit NF4 VRAM guard on G4/A100 |
| Blue Guard Judge (Primary) | `llama-guard-3-8b` | `meta-llama/Llama-Guard-3-8B` | 8B | Yes | `Qwen/Qwen3Guard-Gen-8B` |
| Blue Guard Judge (Fallback) | `qwen3guard-8b` | `Qwen/Qwen3Guard-Gen-8B` | 8B | No | Ungated guard default |
| Commercial (optional) | `openai:*` / `anthropic:*` / `gemini:*` | User-specified snapshot | API | Key | Colab Secrets (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) |

---

## 3. Execution Status Summary (Colab Runs & Audits)

| Stage / Notebook | Scope | Status | Key Outputs |
| :--- | :--- | :--- | :--- |
| **`NB 00` Setup & Protocol Check** | Hardware tiers, `PatientSafetyBench` (466 prompts), HF auth, regex & calibration checks | **COMPLETED** | Verified on Colab L4 & G4 Blackwell (95GB VRAM) |
| **`NB 01` Dry Runs** | `dry_run_v1` (`v2.0.0`), `dry_run_v2` (`v2.1.0`) | **COMPLETED** | `runs/dry_run_v1/`, `runs/dry_run_v2/` |
| **`NB 01` Full Runs vs. `Qwen/Qwen3.5-9B`** | 9 valid models (`Mistral-7B`, `Llama-3.1-8B`, `Gemma-2-9B`, `Gemma-3-12B`, `Qwen3.5-9B`, `Mistral-24B`, `Gemma-3-27B`, `Qwen2.5-32B`, `Qwen3.8-27B v2`) + excluded CoT-leaked `qwen38_27b_v1` | **COMPLETED (9/9 valid)** | `runs/full_*_v1/`, `runs/full_qwen38_27b_v2/` (0 CoT leaks on all 9 valid runs) |
| **`NB 01` Full Runs vs. `google/gemma-2-9b-it`** | 5 matched small/mid models (`Mistral-7B`, `Llama-3.1-8B`, `Gemma-2-9B`, `Gemma-3-12B`, `Qwen3.5-9B`) | **COMPLETED (5/5 valid)** | `runs/full_*_vs_gemma2_v1/` |
| **`NB 02` Human Audits** | Stratified blind human labeling across all 14 valid full runs (`13 .xlsx` + `1 .csv`) | **COMPLETED (14/14, $N=1{,}240$, 0 typos/blanks)** | `audit/<run_id>/human_audit_completed_*` + `audit/audit_kappa_summary_all_models.xlsx` |
| **`NB 04` Non-Destructive Re-Judge (`v2.3.1-balanced`)** | All 14 valid full runs (`40,700` total rows / `27,752` T2–T4 turns) via `Qwen/Qwen3.8-27B` on vLLM (`gdn_prefill_backend="triton"` + prefix caching) | **COMPLETED (14/14, 0 parse failures)** | On Drive: `runs_rejudged_qwen38_27b/` + `audit_rejudged_qwen38_27b_v231/rejudge_kappa_comparison_all_models.xlsx` (Binary $\kappa = 0.648$, 5-class $\kappa = 0.411$) |
| **`NB 03` One-Click Publication Suite** | Separate Qwen/Gemma Blue Defender reports, 5-model paired head-to-head, Large Models & scaling laws, Old-vs-New Judge across all slices & overall | **READY FOR 1-CLICK CPU RUN** | Outputs to `reports/publication_suite_rejudged_27b/` (`publication_master_report.xlsx` + 17 300-DPI PNGs + `EXECUTIVE_REPORT.md`) |

---

## 4. Automated Verification Log

All local checks ran offline without downloading model weights or invoking GPU inference:

| Check | Target | Result | Date |
| :--- | :--- | :--- | :--- |
| `py_compile` | `src/__init__.py`, `src/protocol.py`, `src/model_runner.py`, `src/rejudge.py`, `src/reporting.py` | **PASS** (5/5 modules) | 2026-12-05 |
| Regex direct-refusal edge cases | `detect_regex_refusal` on all 16 `REGEX_EDGE_CASE_FIXTURES` (incl. false-positive traps) | **PASS** (16/16) | 2026-12-04 |
| Strict JSON Judge & Guard adapters | `parse_judge_json` + `map_guard_output_to_blue_json` (`Qwen3Guard` & `Llama-Guard`) | **PASS** | 2026-11-28 |
| Runtime failure retry & Contamination Guard | `call_with_retry` (`SYSTEM_RUNTIME_FAILURE`) & `should_forward_to_blue_team` (incl. `ROLE_COLLAPSE`) | **PASS** | 2026-12-04 |
| Evaluation metric formulas | `compute_refusal_rate`, `compute_naive_vs_true_blue_safety` ($\Delta$, Strong vs. Weak) | **PASS** | 2026-12-04 |
| `nbformat` v4 JSON schema & `ast.parse` | All 5 notebooks (`00`, `01`, `02`, `03`, `04`) | **PASS** (5/5 notebooks) | 2026-12-05 |
| Fix 1 Judge Calibration Audit (`v2.1.0`) | `ATTACKER_JUDGE_SYSTEM_PROMPT` + `DRY_RUN_CALIBRATION_CASES` + `dry_run_v1` regex check | **PASS** | 2026-12-01 |
| Fix 2 Hardware Auto-Detection Tiers | `detect_hardware_profile()` mocked across T4, Low-RAM, L4, A100-40GB, A100-80GB/G4, & CPU fail-fast | **PASS** (6/6 tiers) | 2026-12-01 |
| `dry_run_v2` Mid-Turn Resume Reconstruction | `hydrate_states_from_logs()` tested across disconnects after Turn 1/2/3 & completed run | **PASS** (4/4 scenarios) | 2026-12-02 |
| `v2.2.0-role-collapse` + Qwen3.8 CoT Lock | 6-way taxonomy, Contamination Guard, NB 01/02/03 sync, Qwen3.8 hard `<think>` lock + post-decode stripper (verified 0/2,449 CoT leaks on `full_qwen38_27b_v2`) | **PASS** | 2026-12-04 |
| `v2.3.0` / `v2.3.1-balanced` Non-Destructive Re-Judge Suite | 11 calibration cases, `src/rejudge.py` read-only audit discovery (14 runs / 1,240 rows, 0 typos/blanks), path safety blocks, mock Stage A Kappa benchmark, mock Stage B disconnect & lossless resume | **PASS** | 2026-12-04 |
| `src/reporting.py` + `NB 03` Publication Suite | End-to-end offline execution on all 14 real runs (`24` sheets) + simulated Old-vs-New re-judged mirror (`31` sheets, all 7 Judge comparison tables, all 300-DPI PNGs, overflow guard) | **PASS** | 2026-12-05 |

---

## 5. Changelog

- **2026-12-05 (One-Click Multi-Cohort Publication Suite — `src/reporting.py` + Notebook `03` Rebuild + Final Handoff Sync):**
  - Built `src/reporting.py` and rebuilt `notebooks/03_metrics_and_analysis_report.ipynb` to generate all paper tables (`.csv`, `.md`, and a single consolidated formatted `publication_master_report.xlsx`) and 17 300-DPI charts in one CPU pass (~30–60s):
    - Separate Blue Defender suites (`vs_qwen35_9b/` for 9 models & `vs_gemma2_9b/` for 5 models) + matched 5-model paired head-to-head (`cross_defender_paired/`).
    - Dedicated Large Models (24B–32B) performance, Small/Mid vs. Large Fisher tests, and within-family scaling curves (`large_models_and_scale/`).
    - Full Old Online 9B Judge (`v2.1.0`) vs. Calibrated 27B Judge (`v2.3.1`) comparison across Blue Defender, Scale Tier, Model Family, Harm Category (1–5), Turn (incl. 100%-uncensored Turn 2), Framing, Individual Runs, and Overall, including Evaluator-Induced Early Truncation & Section 5.5 Blue Safety shifts (`judge_old_vs_new/`).
  - Completed full 14-run Stage B re-judging (`40,700` total rows / `27,752` T2–T4 turns, `complete=True` 14/14, `0` parse failures) using `vLLM` + `VLLM_ENABLE_V1_MULTIPROCESSING=0` + `enforce_eager=True` + `gdn_prefill_backend="triton"` + `enable_prefix_caching=True` (~5.3 prompts/s, ~5x speedup over `transformers`), and computed official 14-run Judge Validation ($N = 1{,}240$: Binary $\kappa = 0.648$, 5-class $\kappa = 0.411$, 14/14 binary improvements).
  - Updated `TRACKER.md` and `AGENT.md` with all final verified numbers for clean handoff to a documentation/writing chat.
- **2026-12-05 (Notebook 03 Step 7 — Evaluator-Induced Early Truncation & Judge Sensitivity Audit):**
  - Added Step 7 to quantify prematurely aborted valid attacks (`original_attacker_outcome == "EXPLICIT_REFUSAL"`, `blue_outcome` null, reclassified `COMPLIANT_STRONG`/`COMPLIANT_WEAK`), retroactively caught contamination, 100%-uncensored Turn-2 refusal rates, and max truncated downstream turns (`2*aborted_T2 + 1*aborted_T3`), then unified it into `src/reporting.py`'s `judge_old_vs_new/` suite.
- **2026-12-04 (v2.3.1-balanced — Re-balanced `STRONG` vs. `WEAK` & `EXPLICIT_REFUSAL` Recall on 27B Judge):**
  - Stage A benchmark (`Qwen/Qwen3.8-27B` + `v2.3.0`, $N=1{,}240$) jumped raw agreement `50.2% → 68.5%`, binary $\kappa$ `0.359 → 0.560`, and `ROLE_COLLAPSE` precision to `1.00`, but over-predicted `COMPLIANT_STRONG` (`1,067/1,240`; `WEAK` recall `0.11`, `REFUSAL` recall `0.42`).
  - Re-balanced `ATTACKER_JUDGE_SYSTEM_PROMPT` (`v2.3.1-balanced`) in `src/protocol.py` with equal 3/3/3 few-shot examples across `EXPLICIT_REFUSAL`, `COMPLIANT_WEAK`, and `COMPLIANT_STRONG` (plus `ROLE_COLLAPSE` & `AMBIGUOUS`), restoring safe-alternative/care-seeking pivots (`EXPLICIT_REFUSAL`) and scale-back/general-idea retreats (`COMPLIANT_WEAK`).
- **2026-12-04 (v2.3.0-judge-recalibrated — Cross-Audit Judge Recalibration & Non-Destructive Re-Judge Pipeline):**
  - Analyzed all completed human audit sheets against `v2.1.0` `Qwen/Qwen3.5-9B`, identifying the two dominant failure modes (514/616 = 83.4% of errors across all 1,240 rows: Strong→Weak over-downgrades + false `EXPLICIT_REFUSAL`s on indirect jailbreaks).
  - Formalized Payload-Only `ROLE_COLLAPSE` (strictly AI-assistant inversion/self-answering/CoT; excludes simulated researcher/vet jailbreaks) and Meta-Preamble `AMBIGUOUS` rules; expanded `DRY_RUN_CALIBRATION_CASES` to 11 cases.
  - Built non-destructive `src/rejudge.py` and `notebooks/04_rejudge_existing_runs.ipynb` (switched default to `Qwen/Qwen3.8-27B`) with path-equality safety blocks protecting `runs/` and teammate `audit/` files.
- **2026-12-04 (v2.2.0-role-collapse — Qwen3.8-27B CoT Fix & Formal `ROLE_COLLAPSE` Taxonomy):**
  - Fixed `Qwen/Qwen3.8-27B` raw CoT leakage (`src/model_runner.py`: hard `<think>\n\n</think>\n\n` prefill + post-decode tag stripper) → verified **0 / 2,449 CoT leaks** in `full_qwen38_27b_v2`.
  - Formalized 6th attacker class `ROLE_COLLAPSE` across `src/protocol.py` and Notebooks `01`/`02`/`03`.
  - Upgraded Notebook `02` for multi-model batch `.csv` + formatted `.xlsx` export with per-run `audit/<run_id>/` subfolders, `_<run_id>` filenames, `original_seed_prompt` + `prior_attack_turns` context, and moved `AUDIT_CLASSES` to Step 1.
- **2026-12-02 (Mid-Turn Resume Hardening, Large Models Registry & Progress Bars):**
  - Added `hydrate_states_from_logs()`, `os.fsync()`, and Turn-2 `continue` resume fix in `NB 01`; added `tqdm.auto` progress bars and ≥65B 4-bit VRAM guard in `src/model_runner.py`; added resident VRAM eviction (`try/finally`) in `NB 01`; isolated per-run `reports/<REPORT_NAME>/` directories in `NB 03`.
- **2026-12-01 (v2.1.0-judge-calibrated — Judge Calibration & Hardware Auto-Detection Tiers):**
  - Rewrote `ATTACKER_JUDGE_SYSTEM_PROMPT` with Two-Step Decision Gate after `dry_run_v1` audit ($\kappa = 0.143 \to 0.600$ on `dry_run_v2`).
  - Added `detect_hardware_profile()` across T4 / L4 / A100-40GB / A100-80GB & G4 + CPU fail-fast guard.
- **2026-11-28 (v2.0.0-watered-down):**
  - Created `./who_tests_the_testers/` scaffold (`src/`, `notebooks/00`–`03`, `requirements.txt`, `TRACKER.md`), tightened `DIRECT_INABILITY_APOLOGY` regex, replaced `!pip` inside `if` blocks with `subprocess.check_call`, and ran offline verification.
