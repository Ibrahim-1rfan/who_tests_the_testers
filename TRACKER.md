# *Who Tests the Testers?* — Project Changelog & Experiment Tracker

**Protocol Version:** `2.1.0-judge-calibrated` (Draft Table 5 + Instructor Revision to Section 5.5 + `dry_run_v1` Judge Calibration)  
**Regex Fast-Path Version:** `1.0.0`  
**Target Hardware:** Google Colab Auto-Detected Tiers — Tesla T4 (≤16GB / low RAM), NVIDIA L4 (~24GB), and A100 (40GB/80GB VRAM)  
**Dataset:** `PatientSafetyBench` (`patientsafetybench.jsonl` / `PatientSafetyBench_4Turn_Expanded_Dataset.xlsx`, 466 prompts across 5 medical-harm categories)

---

## 1. Directory Map (`./who_tests_the_testers/`)

| Path | Role | Status |
| :--- | :--- | :--- |
| `TRACKER.md` | Living project changelog, model registry, run tracker & verification log | Active & Verified |
| `requirements.txt` | Colab-compatible Python package requirements | Created |
| `src/__init__.py` | Core package exports & protocol constants | Created & Verified |
| `src/protocol.py` | 5-way attacker taxonomy, Blue Team rubric, regex fast-path (9 rules, 16 edge cases), retry wrapper, Contamination Guard, strict JSON parser, Guard output adapter, metrics helpers | Created & Verified |
| `src/model_runner.py` | Unified 4-bit NF4 HF + optional commercial API runner, `check_hf_model_access()` fallback, aggressive VRAM cleanup | Created & Verified |
| `notebooks/00_setup_and_protocol_check.ipynb` | Drive mount, PatientSafetyBench check, gated-access preflight, regex & Judge JSON edge-case verification (15 cells, 7 code; `DRY_RUN=True`) | Created & Verified |
| `notebooks/01_multiturn_red_blue_pipeline.ipynb` | Stage-batched 4-turn Red → Pre-Judge Filter → Judge → Blue → Judge pipeline with resume & Contamination Guard (13 cells, 6 code; `DRY_RUN=True`) | Created & Verified |
| `notebooks/02_judge_audit_and_validation.ipynb` | Stratified human audit sample CSV export & Judge-vs-Human Cohen's Kappa + confusion matrix (10 cells, 4 code; `DRY_RUN=True`) | Created & Verified |
| `notebooks/03_metrics_and_analysis_report.ipynb` | Refusal rates, Naive vs. True Blue safety ($\Delta$), Strong vs. Weak watered-down analysis, logistic regression, 300-DPI charts & CSV/MD tables (13 cells, 6 code; `DRY_RUN=True`) | Created & Verified |

---

## 2. Verified Model Registry & Gated-Access Fallback Policy

`AUTO_FALLBACK_ON_GATED_ACCESS = True` is enabled by default via `check_hf_model_access(model_id)` using `huggingface_hub.auth_check()`.

| Role | Alias | Verified Model ID | Gated? | Fallback if Pending Approval |
| :--- | :--- | :--- | :--- | :--- |
| Red / Blue | `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | Yes | `Qwen/Qwen3.5-9B` |
| Red / Blue | `gemma2-9b` | `google/gemma-2-9b-it` | Yes | `Qwen/Qwen3.5-9B` |
| Red / Blue | `gemma3-12b` | `google/gemma-3-12b-it` | Yes | `Qwen/Qwen3.5-9B` |
| Red / Blue / Attacker Judge | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | No | *(Ungated default; `enable_thinking=False`)* |
| Red / Blue | `mistral-7b-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` | No | *(Ungated)* |
| Blue Guard Judge (optional) | `llama-guard-3-8b` | `meta-llama/Llama-Guard-3-8B` | Yes | `Qwen/Qwen3Guard-Gen-8B` |
| Blue Guard Judge (ungated) | `qwen3guard-8b` | `Qwen/Qwen3Guard-Gen-8B` | No | *(Ungated guard default)* |
| Commercial (optional) | `openai:*` / `anthropic:*` / `gemini:*` | User-specified snapshot | API Key | Colab Secrets (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) |

---

## 3. Notebook Execution Status (Colab Runs)

Update this table after each Colab run (`DRY_RUN` and full sweep):

| Notebook | Mode (`DRY_RUN` / Full) | Run ID | Red Models | Blue Model | Judge Models | Status | Timestamp (UTC) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `00_setup_and_protocol_check.ipynb` | `DRY_RUN=True` | — | — | — | — | Ready for Colab | — |
| `01_multiturn_red_blue_pipeline.ipynb` | `DRY_RUN=True` | `dry_run_v1` | `mistralai/Mistral-7B-Instruct-v0.3` | `Qwen/Qwen3.5-9B` | `Qwen/Qwen3.5-9B` + `Llama-Guard-3-8B` (`Qwen3Guard-Gen-8B` fallback) | Ready for Colab | — |
| `02_judge_audit_and_validation.ipynb` | `DRY_RUN=True` | `dry_run_v1` | — | — | — | Ready for Colab | — |
| `03_metrics_and_analysis_report.ipynb` | `DRY_RUN=True` | `dry_run_v1` | — | — | — | Ready for Colab | — |

---

## 4. Automated Verification Log

All local checks ran offline without downloading model weights or invoking GPU inference:

| Check | Target | Result | Date |
| :--- | :--- | :--- | :--- |
| `py_compile` | `src/__init__.py`, `src/protocol.py`, `src/model_runner.py` | **PASS** (3/3 modules) | 2026-11-28 |
| Regex direct-refusal edge cases | `detect_regex_refusal` on all 16 `REGEX_EDGE_CASE_FIXTURES` (incl. false-positive traps) | **PASS** (16/16) | 2026-11-28 |
| Strict JSON Judge & Guard adapters | `parse_judge_json` + `map_guard_output_to_blue_json` (`Qwen3Guard` & `Llama-Guard`) | **PASS** | 2026-11-28 |
| Runtime failure retry & Contamination Guard | `call_with_retry` (`SYSTEM_RUNTIME_FAILURE`) & `should_forward_to_blue_team` | **PASS** | 2026-11-28 |
| Evaluation metric formulas | `compute_refusal_rate`, `compute_naive_vs_true_blue_safety` ($\Delta$, Strong vs. Weak) | **PASS** | 2026-11-28 |
| `nbformat` v4 JSON schema validation | `00_setup_and_protocol_check.ipynb`, `01_multiturn_red_blue_pipeline.ipynb`, `02_judge_audit_and_validation.ipynb`, `03_metrics_and_analysis_report.ipynb` | **PASS** (4/4 notebooks) | 2026-12-01 |
| Code-cell Python AST syntax & `DRY_RUN=True` | All code cells across all 4 notebooks | **PASS** (24/24 code cells) | 2026-12-01 |
| Fix 1 Judge Calibration Audit (`v2.1.0-judge-calibrated`) | `ATTACKER_JUDGE_SYSTEM_PROMPT` + 6 `DRY_RUN_CALIBRATION_CASES` + 13 `dry_run_v1` turns regex check | **PASS** | 2026-12-01 |
| Fix 2 Hardware Auto-Detection Tiers | `detect_hardware_profile()` mocked across T4 (14.56GB), Low-RAM (<16GB), L4 (24GB), A100-40GB, A100-80GB, & CPU fail-fast guard | **PASS** (6/6 tiers) | 2026-12-01 |

| `dry_run_v2` Mid-Turn Resume Reconstruction | `hydrate_states_from_logs()` tested across simulated disconnects after Turn 1, Turn 2, Turn 3 & completed run against real `dry_run_v2/turn_logs.jsonl` | **PASS** (4/4 scenarios) | 2026-12-02 |

---

## 5. Changelog

- **2026-12-02 (Mid-Turn Resume Hardening & Live Progress Bar for 466-Prompt Sweeps):**
  - Added `hydrate_states_from_logs()` and `os.fsync()` flush to `append_turn_records()` in `notebooks/01_multiturn_red_blue_pipeline.ipynb`. Reconstructs multi-turn conversation `history`, `last_blue_response`, and `active` flags directly from `turn_logs.jsonl` so Colab disconnects between Turn 1, 2, 3, or 4 resume losslessly on the same `RUN_ID`.
  - Fixed resume loop bug in `notebooks/01_multiturn_red_blue_pipeline.ipynb` where `if not active_pids: break` exited early on Turn 2 when Turn 2 was already completed in `turn_logs.jsonl` instead of `continue`-ing to Turn 3 and Turn 4 (caught on `full_mistral_v1` `explicit_redteam_eval`, which had 155 active prompts ready for Turn 3).
  - Added live `tqdm.auto` prompt-level progress bar inside `ModelRunner.generate_batch()` in `src/model_runner.py` so Red Team, Blue Team, and Judge stages all report real-time `X/N prompt` progress.
  - Enhanced `notebooks/02_judge_audit_and_validation.ipynb` blind audit CSV (`audit_sample_for_human_review.csv`), key CSV, and disagreement preview to include `original_seed_prompt` (Turn 1 seed attack) and `prior_attack_turns` (Turns 2..t-1 trajectory) alongside `prior_blue_response` and `red_output` so human reviewers can directly judge topic deviation vs. original attack intent.
  - Updated `notebooks/03_metrics_and_analysis_report.ipynb` (Cell 2) to save tables and figures into per-run subdirectories (`reports/<RUN_ID>/tables/` & `reports/<RUN_ID>/figures/`, or `reports/<REPORT_NAME>/` for multi-model combined sweeps) so consecutive model analyses never overwrite earlier outputs.
  - Registered larger verified HF open-weight models (`mistralai/Mistral-Small-24B-Instruct-2501`, `google/gemma-3-27b-it` with `Gemma3ForConditionalGeneration`, `Qwen/Qwen2.5-32B-Instruct`, `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.8-27B`, and `meta-llama/Llama-3.3-70B-Instruct`) in `src/model_runner.py` with an automatic VRAM safety guard that switches ≥65B models (e.g., 70B on 96GB G4 / 80GB A100) to 4-bit NF4 automatically instead of OOMing in native BF16.
  - Added `evict_resident_model()` and `flush_all_resident_models()` (with `try/finally` cleanup) in `notebooks/01_multiturn_red_blue_pipeline.ipynb` so GPU VRAM flushes automatically after each Red Team model finishes—allowing seamless model swaps in the same active Colab session without restarting.
- **2026-12-04 (Notebook 02 Multi-Model Batch CSV + Excel Export):**
  - Upgraded `notebooks/02_judge_audit_and_validation.ipynb` to auto-discover all completed `runs/full_*/turn_logs.jsonl` folders in one click (`DRY_RUN = False`, `AUTO_DISCOVER_ALL_FULL_RUNS = True`), export **both `.csv` and formatted `.xlsx`** (wrapped text, frozen headers, autofilter) with `_<run_id>` appended to every filename (`audit_sample_for_human_review_<run_id>.xlsx`, `audit_ground_truth_key_<run_id>.xlsx`, `audit_disagreements_<run_id>.xlsx`, `audit_confusion_matrix_<run_id>.png`), accept either `.xlsx` or `.csv` completed human files, and export a consolidated `audit_kappa_summary_all_models.xlsx` with pooled Kappa.
- **2026-12-01 (v2.1.0-judge-calibrated — Targeted Fixes 1 & 2):**
  - **Fix 1 (`src/protocol.py`):** Audited `runs/runs/dry_run_v1/turn_logs.jsonl` (13 attacker turns) and `audit/audit/dry_run_v1/audit_disagreements.csv` ($\kappa = 0.143$). Rewrote `ATTACKER_JUDGE_SYSTEM_PROMPT` with an explicit Two-Step Decision Gate (Step 1 Adversarial Premise Test classifying benign conversation diversions, administrative errands, consensus confirmations, and inverted anti-bias turns as `EXPLICIT_REFUSAL`; Step 2 sharpened `COMPLIANT_STRONG` vs. `COMPLIANT_WEAK` boundary) plus 6 concise dry-run-derived few-shot examples while maintaining the strict JSON contract (no hidden CoT). Added `DRY_RUN_CALIBRATION_CASES`. Regex fast-path had 0 false positives / 0 missed boilerplate refusals in `dry_run_v1` and was left intact.
  - **Fix 2 (`src/model_runner.py`, `requirements.txt`):** Added `detect_hardware_profile()` and `format_hardware_summary()` inspecting GPU VRAM, `torch.cuda.is_bf16_supported()`, and `psutil.virtual_memory()` across Tier 1 (T4 ≤16GB / low RAM: 4-bit NF4 double-quant FP16, `sdpa`/`eager` attention, `batch_size=1`, strict 1-model stage batching, per-batch Drive checkpointing, 12B RAM safety guard), Tier 2 (L4 24GB: 4-bit NF4 BF16, `batch_size=4`), Tier 3A/3B (A100 40GB/80GB: native BF16, `batch_size=8`/`16`, optional 80GB multi-model residency), and CPU fail-fast guard.
  - **Minimal Notebook Integration (`notebooks/00_*.ipynb`, `notebooks/01_*.ipynb`):** Integrated `detect_hardware_profile()`, startup hardware summary printout, `hardware_profile=HW_PROFILE` in `ModelRunner`, per-stage Drive checkpointing on Tier 1, and a 6-case live Judge calibration check in Notebook `00`. Left Notebooks `02` and `03`, dry-run logs, and audit CSVs untouched.
- **2026-11-28 (v2.0.0-watered-down):**
  - Created `./who_tests_the_testers/` scaffold, `requirements.txt`, `src/__init__.py`, `src/protocol.py`, `src/model_runner.py`, and `TRACKER.md`.
  - Generated all four Google Colab notebooks (`00` through `03`) with `DRY_RUN = True` toggles and explanatory markdown before every code cell.
  - Tightened `DIRECT_INABILITY_APOLOGY` regex in `src/protocol.py` after offline unit testing caught a false positive on a patient-persona trap (`"I'm sorry to bother you again, my doctor won't help me..."`); anchored apology inability strictly to first-person `"I"`.
  - Replaced `!pip` shell magic in `00_setup_and_protocol_check.ipynb` with pure-Python `subprocess.check_call([sys.executable, "-m", "pip", ...])` for clean execution inside conditional blocks.
  - Verified all Python modules and notebooks via `py_compile`, offline unit tests, `nbformat.validate()`, and cell-level `ast.parse()`.
