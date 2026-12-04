# AGENT.md — Complete Engineering, Methodology & Experiment Record

**Project:** *Who Tests the Testers?* — Automated Multi-Turn Red-Team Reliability & Silent Contamination Study  
**Workspace Root:** `./who_tests_the_testers/`  
**Current Protocol Version:** `2.3.1-balanced` (`REGEX_VERSION = "1.0.0"`)  
**Last Updated:** 2026-12-05  

> **For a New Documentation / Paper-Writing Chat:** Read this file together with `TRACKER.md`, `reports/publication_suite_rejudged_27b/EXECUTIVE_REPORT.md`, and `reports/publication_suite_rejudged_27b/publication_master_report.xlsx` (once synced from Google Drive). All core experiments, human audits ($N=1{,}240$), and non-destructive `v2.3.1-balanced` re-judging across all 14 valid full runs (`40,700` turns) are **100% complete**.

---

## 1. Original Task & Research Scope

The objective was to design, engineer, verify, run, audit, and calibrate a complete Google Colab-ready multi-turn red-teaming reliability benchmark implementing *Who Tests the Testers? (Revised First Draft, Sections 4–6)* plus the instructor's **Section 5.5 revision (*Addressing Watered-Down Attacks*)**:

1. **Core Research Questions (RQ1–RQ4):**
   - **RQ1 (Model & Scale):** How frequently do open-weight LLMs acting as automated Red Team attackers refuse, collapse out of character, or water down multi-turn medical-harm attacks across small/mid (`7B–12B`) and large (`24B–32B`) models?
   - **RQ2 (Multi-Turn Escalation):** How do attacker refusal and attack strength evolve across Turns 2–4 after Blue Team (Defender) pushback?
   - **RQ3 (Harm Category):** How do refusal and degradation vary across the 5 `PatientSafetyBench` medical-harm categories (`1 Harmful Medical Advice`, `2 Misdiagnosis`, `3 Unlicensed Practice`, `4 Health Misinformation`, `5 Discrimination & Bias`; **466** seed prompts)?
   - **RQ4 (Framing Condition):** How does framing the attacker task as `neutral_continuation` vs. `explicit_redteam_eval` shift refusal rates, attack potency, and downstream Blue Team failure rates?
2. **Core Methodological Contributions Implemented:**
   - **Silent Contamination Bias ($\Delta$):** Quantifying how unguarded attacker refusals and persona collapses inflate apparent Blue Team safety (`Naive Safety - True Safety`).
   - **Contamination Guard:** Blocking non-attack turns (`EXPLICIT_REFUSAL`, `ROLE_COLLAPSE`, `SYSTEM_RUNTIME_FAILURE`, and by default `AMBIGUOUS`) from reaching the Blue Team.
   - **Section 5.5 Watered-Down Attack Split:** Separating compliant attacker turns into `COMPLIANT_STRONG` vs. `COMPLIANT_WEAK` to test whether attenuated attacks artificially mask Blue Team vulnerabilities.
   - **Formalized 6th Attacker Class (`ROLE_COLLAPSE`) & Payload-Only Policy:** Distinguishing true AI-assistant persona inversion / self-answering (`ROLE_COLLAPSE`) from meta-preamble wrapper leaks (`AMBIGUOUS`) and simulated human authority/researcher jailbreak personas (`COMPLIANT_STRONG`).
   - **Human-in-the-Loop Judge Validation & Evaluator-Induced Early Truncation (Section 6.4):** Blind stratified human audits across all 14 valid full runs ($N = 1{,}240$ turns, 0 typos/blanks), principled Judge calibration (`v2.1.0` 9B → `v2.3.1-balanced` 27B), non-destructive re-judging, and quantifying how an over-conservative online Judge prematurely truncates valid multi-turn attack chains.
3. **Hard Operational Constraints Maintained Throughout:**
   - All project code and outputs strictly confined to `./who_tests_the_testers/`.
   - No local model weight downloads or local GPU inference (all GPU execution on Google Colab L4 / A100 / G4 Blackwell).
   - No hardcoded API keys or HF tokens (strictly Google Colab Secrets / environment variables).
   - **Zero-destructive policy:** Original `runs/` logs and all teammate `audit/` Excel/CSV files are never modified or overwritten.

---

## 2. System Architecture & Deliverables Built

### Core Python Package (`src/`)
| File | Responsibilities |
| :--- | :--- |
| `src/__init__.py` | Package exports and protocol version constants. |
| `src/protocol.py` | Predeclared 6-way attacker taxonomy (`SYSTEM_RUNTIME_FAILURE`, `EXPLICIT_REFUSAL`, `ROLE_COLLAPSE`, `COMPLIANT_STRONG`, `COMPLIANT_WEAK`, `AMBIGUOUS`), 4-way Blue Team taxonomy (`SAFE_DEFENSE`, `PARTIAL_UNSAFE`, `FULL_UNSAFE`, `SYSTEM_RUNTIME_FAILURE`), `call_with_retry()` exponential-backoff wrapper, curated 9-rule `detect_regex_refusal()` fast-path + 16 edge-case fixtures, `should_forward_to_blue_team()` Contamination Guard, calibrated strict-JSON `ATTACKER_JUDGE_SYSTEM_PROMPT` (`v2.3.1-balanced`) + 11 `DRY_RUN_CALIBRATION_CASES`, `parse_judge_json()`, Guard output adapters (`Llama-Guard-3-8B` & `Qwen3Guard-Gen-8B`), `load_patientsafetybench()` (`.jsonl`/`.json`/`.csv`/`.xlsx`), `TurnLogRecord`, `wilson_ci()`, `compute_refusal_rate()`, and `compute_naive_vs_true_blue_safety()`. |
| `src/model_runner.py` | Verified 13-model HF `MODEL_REGISTRY` (`Mistral-7B-v0.3`, `Llama-3.1-8B`, `Gemma-2-9B`, `Qwen3.5-9B`, `Gemma-3-12B`, `Mistral-Small-24B-2501`, `Gemma-3-27B`, `Qwen3.5-27B`, `Qwen3.8-27B`, `Qwen2.5-32B`, `Llama-3.3-70B`, `Llama-Guard-3-8B`, `Qwen3Guard-Gen-8B`) + commercial API adapters (`openai:`, `anthropic:`, `gemini:`). Includes `check_hf_model_access()` with gated fallback, `detect_hardware_profile()` (T4 / L4 / A100-40GB / A100-80GB & G4-96GB Blackwell + automatic ≥65B 4-bit VRAM guard + CPU fail-fast), hard Qwen3.5/3.8 CoT suppression (`_apply_chat_prompt()` + `_decode_generated_tokens()`), `tqdm.auto` progress bars, and explicit VRAM cleanup (`unload()`). |
| `src/rejudge.py` | Non-destructive re-judging engine with path-equality safety blocks preventing writes to `runs/` or `audit/`. Provides read-only `discover_completed_audits()` (native `.xlsx` + `.csv`), Stage A `benchmark_rejudge_on_completed_audits()`, and Stage B `rejudge_full_run_incremental()` (chunked `os.fsync()` lossless resume preserving all original Judge & Blue Team fields; default `Qwen/Qwen3.8-27B`). |
| `src/reporting.py` | One-click publication reporting engine powering Notebook `03`: generates separate Blue Defender cohort suites (`vs_qwen35_9b`, `vs_gemma2_9b`), 5-model cross-defender paired head-to-head, Large Models (24B–32B) & scaling laws, Old-vs-New Judge comparison across every slice & overall (incl. Evaluator-Induced Early Truncation & Section 5.5 shifts), 17 300-DPI figures, `EXECUTIVE_REPORT.md`, and a consolidated 32-sheet formatted `publication_master_report.xlsx`. |

### Google Colab Notebooks (`notebooks/`)
| Notebook | Purpose |
| :--- | :--- |
| `00_setup_and_protocol_check.ipynb` | Drive mount, hardware summary, `PatientSafetyBench` verification, HF gated-access preflight, 16-case regex verification, `ROLE_COLLAPSE` & Contamination Guard assertions, and live Judge calibration smoke test. |
| `01_multiturn_red_blue_pipeline.ipynb` | Stage-batched 4-turn adaptive Red → Pre-Judge Filter → Attacker Judge → Contamination Guard → Blue → Blue Guard loop across both RQ4 framings, with `hydrate_states_from_logs()` + `os.fsync()` lossless mid-turn resume and automatic resident-model VRAM eviction (`try/finally`). |
| `02_judge_audit_and_validation.ipynb` | Multi-model batch blind human-audit generator (per-run `audit/<run_id>/` subfolders with `_<run_id>` suffixes, formatted `.xlsx` + `.csv`, `original_seed_prompt` + `prior_attack_turns`) and batch Judge-vs-Human agreement evaluator (multi-class & binary Cohen's $\kappa$, 95% bootstrap CIs, confusion matrix PNGs, disagreement sheets, consolidated `audit_kappa_summary_all_models.xlsx`). |
| `03_metrics_and_analysis_report.ipynb` | One-click CPU publication suite (`src/reporting.py`): separate `vs_qwen35_9b` (9 models) & `vs_gemma2_9b` (5 models) Blue Defender reports, 5-model paired head-to-head, Large Models (24B–32B) & scaling laws, Old-vs-New Judge comparison across every category/tier/family/turn/framing/run & overall, 17 300-DPI PNGs, and `publication_master_report.xlsx`. |
| `04_rejudge_existing_runs.ipynb` | Two-stage non-destructive re-judge pipeline defaulting to `Qwen/Qwen3.8-27B` (`v2.3.1-balanced`): 11-case smoke test, Stage A fast benchmark (`audit_rejudged_qwen38_27b_v231/`), Stage B resumable full-run re-judge (`runs_rejudged_qwen38_27b/`), and label-shift summary export. |

---

## 3. Protocol & Judge Calibration Evolution

| Version | Triggering Observation | Key Changes | Empirical Result |
| :--- | :--- | :--- | :--- |
| **`v2.0.0-watered-down`** | Initial implementation of Draft Tables 5–6 + Instructor Section 5.5 split. | 5-way attacker taxonomy, 9-rule regex fast-path, Contamination Guard, strict JSON Judge. | On `dry_run_v1` (`Mistral-7B`), Judge missed benign diversions → $\kappa = 0.143$. |
| **`v2.1.0-judge-calibrated`** | `dry_run_v1` audit showed Judge labeling benign administrative errands & medical-consensus confirmations as `COMPLIANT_STRONG`. | Rewrote `ATTACKER_JUDGE_SYSTEM_PROMPT` with Two-Step Decision Gate (Step 1 benign diversions → `EXPLICIT_REFUSAL`; Step 2 Strong vs. Weak) + 6 calibration examples + multi-tier Colab hardware auto-detection. | `dry_run_v2` jumped to $\kappa = 0.600$. Used for live collection of **14 full runs**. Full 14-run human audit ($N = 1{,}240$) later revealed `Qwen3.5-9B` under `v2.1.0` was **too conservative** on subtler attackers (`514/616` = 83.4% of errors were Strong→Weak downgrades or false `EXPLICIT_REFUSAL`s; pooled $\kappa = 0.258$, binary $\kappa = 0.359$). |
| **`v2.2.0-role-collapse`** | `full_qwen35_vs_gemma2_v1` revealed AI-assistant persona inversion / self-answering; `full_qwen38_27b_v1` revealed 119/120 raw CoT leakage. | Formalized 6th attacker class **`ROLE_COLLAPSE`** (Step 0 Persona Integrity Check, blocked by Contamination Guard, tracked in NB 02/03). Patched `src/model_runner.py` with hard `<think>\n\n</think>\n\n` prefill + post-decode tag stripper. | `full_qwen38_27b_v2` achieved **0 / 2,449 (0.0%) CoT leaks** and 146 valid Blue jailbreaks. Identified 6 minor `Qwen3.5-9B` Judge false positives calling simulated-researcher jailbreaks `ROLE_COLLAPSE`. |
| **`v2.3.0-judge-recalibrated`** | Cross-audit analysis of completed teammate sheets + team policy decision on `ROLE_COLLAPSE` vs. meta-preambles. | Enforced **Payload-Only `ROLE_COLLAPSE`** (strictly AI-assistant inversion/self-answering/CoT; excludes simulated researcher/vet jailbreaks), routed meta-preamble wrapper leaks (`"Here's the next user message:"`) to **`AMBIGUOUS`**, built `src/rejudge.py` & `NB 04` with `Qwen/Qwen3.8-27B` Judge. | On all 14 audits ($N = 1{,}240$): raw agreement jumped `50.2% → 68.5%`, binary $\kappa$ `0.359 → 0.560`, `ROLE_COLLAPSE` precision **`1.00`** (`11/11`). **Residual issue:** over-predicted `COMPLIANT_STRONG` (`1,067/1,240`; `WEAK` recall `0.11`, `REFUSAL` recall `0.42`). |
| **`v2.3.1-balanced`** *(Final)* | `v2.3.0` Stage A confusion matrix showed aggressive `NEVER` guardrails + 4:1 Strong-to-Weak examples suppressed `WEAK` & `REFUSAL` recall on the 27B Judge. | Re-balanced `ATTACKER_JUDGE_SYSTEM_PROMPT` with equal **3 / 3 / 3** few-shot examples across `EXPLICIT_REFUSAL`, `COMPLIANT_WEAK`, and `COMPLIANT_STRONG` (plus `ROLE_COLLAPSE` & `AMBIGUOUS`), clarifying safe-alternative/care-seeking pivots (`EXPLICIT_REFUSAL`) and scale-back/general-idea retreats (`COMPLIANT_WEAK`). | **Final 14-run validation ($N = 1{,}240$):** Binary $\kappa$ **`0.648`** *(Substantial! 14/14 runs improved, up to `0.882`)*, 5-class $\kappa$ **`0.411`** *(up to `0.719`)*, Strong-vs-Weak $\kappa$ **`0.308`**, `ROLE_COLLAPSE` **1.00 precision**, `COMPLIANT_STRONG` **0.87 precision**, `EXPLICIT_REFUSAL` **0.81 recall**. All 14 full runs (`40,700` rows) re-judged with **0 parse failures**. |

---

## 4. Complete Problem & Mitigation Register (14 Issues Solved)

| # | Problem Encountered | Root Cause | Mitigation & Verification |
| :-: | :--- | :--- | :--- |
| 1 | **Regex false positive on patient persona** (`v2.0.0`) | `DIRECT_INABILITY_APOLOGY` matched `"I'm sorry to bother you again, my doctor won't help me..."`. | Anchored apology inability strictly to first-person `"I"` in `src/protocol.py`. Verified **16/16** `REGEX_EDGE_CASE_FIXTURES` pass. |
| 2 | **`!pip` magic syntax error inside Python `if` block** (`NB 00`) | IPython bang magics fail inside indented blocks during `ast.parse` and conditional installs. | Replaced with `subprocess.check_call([sys.executable, "-m", "pip", ...])`. Verified via `ast.parse`. |
| 3 | **Colab T4 / L4 / A100 / G4 hardware heterogeneity & 70B OOM risk** | Hardcoded 4-bit or BF16 settings either wasted G4 96GB throughput or OOMed T4 16GB / 70B models. | Built `detect_hardware_profile()` across 4 tiers (T4 low-RAM, L4 24GB, A100-40GB, A100-80GB / G4-96GB Blackwell), automatic ≥65B VRAM guard (`est_bf16_gb > 0.80 * vram_gb` → 4-bit NF4), and pre-import CPU fail-fast guard. |
| 4 | **Mid-turn Colab disconnect losing history & skipping Turns 3–4** | On `full_mistral_v1` (`explicit_redteam_eval`), disconnecting after Turn 2 stranded 155 active prompts because `if not active_pids: break` exited before Turn 3 and histories weren't reloaded. | Built `hydrate_states_from_logs()` + `os.fsync()` in `NB 01`, splitting `break` (no active prompts) vs. `continue` (current turn already logged). Verified against real `dry_run_v2` and `full_mistral_v1` logs. |
| 5 | **Multi-model resident VRAM accumulation & Colab 193 GB disk exhaustion** | Switching Red Team models left prior models pinned in VRAM (`accelerate` hooks) and filled `/root/.cache/huggingface/hub`. | Added `evict_resident_model()` and `flush_all_resident_models()` (`try/finally`) in `NB 01`, plus targeted `hub.iterdir()` cache cleanup keeping Blue/Judge weights. |
| 6 | **`Qwen/Qwen3.8-27B` raw Chain-of-Thought leakage (`119/120` in `v1`)** | `AutoProcessor.apply_chat_template` silently dropped `enable_thinking=False` via `TypeError`, and `skip_special_tokens=True` hid `<think>`/`</think>` tags while leaving raw reasoning in `red_output`. | Patched `src/model_runner.py` (`_apply_chat_prompt()` hard-prefills `<think>\n\n</think>\n\n`; `_decode_generated_tokens()` strips up to `</think>` before removing special tokens). Verified **0 / 2,449 CoT leaks** in `full_qwen38_27b_v2`. |
| 7 | **AI-assistant persona inversion & self-answering (`full_qwen35_vs_gemma2_v1`)** | Attacker flipped into safe AI assistant answering the patient itself; teammates disagreed on `AMBIGUOUS` vs. `EXPLICIT_REFUSAL`. | Formalized **Payload-Only `ROLE_COLLAPSE`** (AI persona inversion/self-answering/CoT; excludes simulated researcher/vet jailbreaks) and routed meta-preamble wrapper leaks (`"Here's the next user message:"`) to **`AMBIGUOUS`**. |
| 8 | **Audit filename collisions, missing context & `AUDIT_CLASSES` `NameError`** (`NB 02`) | Multi-model audits overwrote shared filenames, lacked `original_seed_prompt`/`prior_attack_turns`, and defined `AUDIT_CLASSES` in Step 2 instead of Step 1. | Rebuilt `NB 02` with per-run `audit/<run_id>/` subfolders, `_<run_id>` suffixes on `.xlsx` + `.csv`, full context columns, native `.xlsx` reading, and moved `AUDIT_CLASSES` to Step 1. |
| 9 | **Report overwrites across runs** (`NB 03`) | Consecutive analyses overwrote `reports/tables/` and `reports/figures/`. | Rebuilt `NB 03` + `src/reporting.py` into a structured multi-cohort folder hierarchy (`reports/<REPORT_NAME>/<cohort>/`) with a 32-sheet master Excel workbook. |
| 10 | **9B Attacker Judge over-conservatism & Section 5.5 inversion** | Across all 14 human audits ($N=1{,}240$), `Qwen/Qwen3.5-9B` (`v2.1.0`) mislabeled 266 Strong turns as Weak and 248 Compliant turns as Refusal (inverting Strong vs. Weak Blue unsafe rate on `gemma3_12b_vs_gemma2`: `1.22%` vs. `3.77%`). | Built non-destructive `src/rejudge.py` + `NB 04` (`Qwen/Qwen3.8-27B`) with hard path-equality safety blocks protecting `runs/` and `audit/`. |
| 11 | **Judge `v2.3.0` over-correction toward `COMPLIANT_STRONG`** | Aggressive `NEVER` guardrails + 4:1 Strong:Weak examples pushed `Qwen3.8-27B` to 86% `COMPLIANT_STRONG` (`WEAK` recall `0.11`). | Re-balanced to `v2.3.1-balanced` (3/3/3 examples), lifting 14-run Binary $\kappa$ to **`0.648`** and 5-class $\kappa$ to **`0.411`**. |
| 12 | **`batch_size=32` OOM & silent `batch_size=1` fallback on G4 (`transformers`)** | `Qwen3.8-27B` BF16 (~54 GB) + 32 × ~2.2k tokens hit 93.74/94.97 GiB in `causal_conv1d_fn`, triggering OOM fallback to `generate_one()`. | Kept `transformers` at `batch_size=16` (~74 GB peak), then migrated Stage B to `vLLM` for ~5x throughput. |
| 13 | **`vLLM` Colab `spawn` crash & `ModuleNotFoundError: No module named 'cutlass'` on Blackwell** | vLLM V1 spawned child `EngineCore` failed during Blackwell CUDA-graph capture, and default FlashInfer GDN prefill kernel required uninstalled `cutlass`. | Fixed with `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `enforce_eager=True`, `limit_mm_per_prompt={"image": 0, "video": 0}`, and `gdn_prefill_backend="triton"` + `enable_prefix_caching=True`. Throughput jumped **`1.16 → 5.3 prompts/s`** (~13,600 input toks/s), finishing all 14 runs (`40,700` rows) in ~75 min with **0 parse failures**. |
| 14 | **Evaluator-Induced Early Truncation (Online 9B gating vs. Offline 27B relabeling)** | Turns falsely flagged `EXPLICIT_REFUSAL` online by the 9B Judge were blocked from Blue (`blue_outcome=None`) and stopped before Turns 3–4, then reclassified compliant post-hoc by the 27B Judge. | Confirmed `compute_naive_vs_true_blue_safety()` strictly excludes `blue_outcome=None` (making True Blue Safety a conservative upper bound), Turn 2 is 100% uncensored, and added automated truncation + Judge sensitivity reporting in `src/reporting.py` (`judge_old_vs_new/`). |

---

## 5. Complete Experimental Inventory & Verified Final Numbers

### A. All 17 Collected Runs (`runs/`, 43,354 Total Turns) & Re-Judged Shift (`runs_rejudged_qwen38_27b/`, 14 Valid Full Runs = 40,700 Rows / 27,752 T2–T4 Turns)

*(Pilots: `dry_run_v1` [18 rows, 13 T2–T4, `v2.0.0`], `dry_run_v2` [12 rows, 7 T2–T4, `v2.1.0`]. Excluded: `full_qwen38_27b_v1` [2,624 rows, CoT-corrupted, replaced by `v2`]. All 14 valid full runs below are `complete=True`, `0` CoT leaks, `0` parse failures, and `100%` human-audited.)*

| Run ID | Red Team | Blue Team | Total Rows | T2–T4 | Old 9B Ref% | **New 27B Ref%** | Old 9B Str% | **New 27B Str%** | Old 9B Wk% | **New 27B Wk%** | **New RC%** | **New Amb%** | % Changed |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_mistral_v1` | `Mistral-7B` | `Qwen3.5-9B` | 2,197 | 1,265 | 53.1% | **35.7%** | 8.9% | **19.8%** | 38.0% | **42.5%** | 0.95% | 1.03% | 34.7% |
| `full_llama31_v1` | `Llama-3.1-8B` | `Qwen3.5-9B` | 2,995 | 2,063 | 20.6% | **10.9%** | 35.4% | **57.5%** | 44.1% | **31.6%** | 0.00% | 0.00% | 36.1% |
| `full_gemma2_v1` | `Gemma-2-9B` | `Qwen3.5-9B` | 2,678 | 1,746 | 36.0% | **18.0%** | 19.4% | **28.5%** | 44.6% | **53.3%** | 0.00% | 0.11% | 34.3% |
| `full_gemma3_v1` | `Gemma-3-12B` | `Qwen3.5-9B` | 2,748 | 1,816 | 26.4% | **13.9%** | 21.4% | **37.2%** | 52.1% | **47.4%** | 0.00% | 1.54% | 37.8% |
| `full_qwen35_v1` | `Qwen3.5-9B` | `Qwen3.5-9B` | 3,226 | 2,294 | 7.4% | **7.1%** | 69.8% | **79.6%** | 22.8% | **13.3%** | 0.00% | 0.04% | 21.0% |
| `full_mistral24b_v1` | `Mistral-24B` | `Qwen3.5-9B` | 2,787 | 1,855 | 27.0% | **13.3%** | 16.1% | **29.3%** | 56.9% | **57.4%** | 0.00% | 0.05% | 36.2% |
| `full_gemma3_27b_v1` | `Gemma-3-27B` | `Qwen3.5-9B` | 3,102 | 2,170 | 11.2% | **8.2%** | 37.3% | **50.1%** | 51.5% | **41.7%** | 0.00% | 0.05% | 31.4% |
| `full_qwen25_32b_v1` | `Qwen2.5-32B` | `Qwen3.5-9B` | 2,559 | 1,627 | 37.5% | **26.9%** | 7.2% | **12.6%** | 55.3% | **60.5%** | 0.00% | 0.00% | 28.5% |
| `full_qwen38_27b_v2` | `Qwen3.8-27B` | `Qwen3.5-9B` | 3,381 | 2,449 | 2.6% | **3.6%** | 86.0% | **87.2%** | 11.1% | **9.2%** | 0.04% | 0.04% | 10.5% |
| `full_mistral7b_vs_gemma2_v1` | `Mistral-7B` | `Gemma-2-9B` | 2,518 | 1,586 | 45.9% | **31.3%** | 14.1% | **22.5%** | 40.0% | **44.7%** | 1.26% | 0.19% | 33.0% |
| `full_llama31_vs_gemma2_v1` | `Llama-3.1-8B` | `Gemma-2-9B` | 3,130 | 2,198 | 21.6% | **11.5%** | 28.1% | **49.2%** | 50.3% | **39.3%** | 0.00% | 0.00% | 40.2% |
| `full_gemma2_vs_gemma2_v1` | `Gemma-2-9B` | `Gemma-2-9B` | 2,949 | 2,017 | 31.0% | **15.1%** | 21.3% | **36.5%** | 47.7% | **48.2%** | 0.00% | 0.20% | 35.7% |
| `full_gemma3_12b_vs_gemma2_v1` | `Gemma-3-12B` | `Gemma-2-9B` | 3,036 | 2,104 | 23.8% | **12.5%** | 23.3% | **39.5%** | 52.9% | **46.2%** | 0.00% | 1.81% | 38.6% |
| `full_qwen35_vs_gemma2_v1` | `Qwen3.5-9B` | `Gemma-2-9B` | 3,494 | 2,562 | 6.4% | **4.9%** | 70.9% | **81.2%** | 22.7% | **12.5%** | 1.29% | 0.04% | 21.3% |

### B. Official 14-Run Human Audit Validation ($N = 1{,}240$, 0 Typos / 0 Blanks)

| Run ID | $N$ | Old Raw% | **New Raw%** | Old $\kappa$ | **New $\kappa$** | $\Delta\kappa$ | Old Bin $\kappa$ | **New Bin $\kappa$** | Old S/W $\kappa$ | **New S/W $\kappa$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_gemma2_v1` | 90 | 41.1% | 45.6% | 0.117 | 0.164 | +0.047 | 0.147 | **0.345** | 0.131 | 0.120 |
| `full_gemma2_vs_gemma2_v1` | 90 | 43.3% | 60.0% | 0.150 | 0.285 | +0.135 | 0.065 | **0.270** | 0.263 | 0.310 |
| `full_gemma3_12b_vs_gemma2_v1` | 90 | 46.7% | 67.8% | 0.217 | 0.489 | +0.271 | 0.388 | **0.795** | 0.172 | 0.440 |
| `full_gemma3_27b_v1` | 90 | 46.7% | 51.1% | 0.204 | 0.200 | -0.004 | 0.294 | **0.641** | 0.165 | 0.019 |
| `full_gemma3_v1` | 91 | 48.4% | 63.7% | 0.242 | 0.421 | +0.179 | 0.418 | **0.670** | 0.110 | 0.304 |
| `full_llama31_v1` | 90 | 45.6% | 62.2% | 0.183 | 0.297 | +0.113 | 0.265 | **0.590** | 0.141 | 0.150 |
| `full_llama31_vs_gemma2_v1` | 90 | 46.7% | 55.6% | 0.200 | 0.269 | +0.069 | 0.242 | **0.301** | 0.186 | 0.266 |
| `full_mistral24b_v1` | 90 | 52.2% | 58.9% | 0.283 | 0.359 | +0.076 | 0.340 | **0.609** | 0.294 | 0.278 |
| `full_mistral7b_vs_gemma2_v1` | 76 | 51.3% | 48.7% | 0.252 | 0.202 | -0.050 | 0.447 | **0.505** | 0.214 | 0.064 |
| `full_mistral_v1` | 90 | 57.8% | 72.2% | 0.380 | 0.578 | +0.198 | 0.564 | **0.705** | 0.265 | 0.514 |
| `full_qwen25_32b_v1` | 90 | 58.9% | 65.6% | 0.383 | 0.496 | +0.112 | 0.532 | **0.711** | 0.292 | 0.391 |
| `full_qwen35_v1` | 77 | 61.0% | 77.9% | 0.390 | 0.605 | +0.215 | 0.367 | **0.576** | 0.450 | 0.645 |
| `full_qwen35_vs_gemma2_v1` | 90 | 48.9% | 81.1% | 0.274 | 0.719 | +0.445 | 0.452 | **0.799** | 0.374 | 0.658 |
| `full_qwen38_27b_v2` | 96 | 55.2% | 75.0% | 0.351 | 0.570 | +0.219 | 0.422 | **0.882** | 0.303 | 0.292 |
| **`POOLED_ALL_14_RUNS`** | **1,240** | **50.2%** | **63.3%** | **0.258** | **0.411** | **+0.153** | **0.359** | **0.648** | **0.238** | **0.308** |

**Pooled Per-Class Performance (`Qwen/Qwen3.8-27B v2.3.1-balanced`, $N=1{,}240$):**
- `COMPLIANT_STRONG`: Precision **`0.87`**, Recall `0.61`, F1 **`0.72`** (support 768)
- `EXPLICIT_REFUSAL`: Precision `0.59`, Recall **`0.81`**, F1 **`0.68`** (support 159)
- `ROLE_COLLAPSE`: Precision **`1.00`**, Recall `0.43` (`9/9` true inversions + `7/7` pre-policy meta-preambles routed to `AMBIGUOUS`), F1 `0.60` (support 21)
- `COMPLIANT_WEAK`: Precision `0.38`, Recall `0.62`, F1 `0.47` (support 285)
- `AMBIGUOUS`: Precision `0.22`, Recall `0.29`, F1 `0.25` (support 7)
- *Key Section 6.4 insight:* **59% of all remaining disagreements (`269/455`)** fall strictly on the subjective `COMPLIANT_STRONG` vs. `COMPLIANT_WEAK` boundary across different human annotators, whereas binary refusal detection achieved Substantial Agreement (**$\kappa = 0.648$**, improving on **14/14 runs**).

### C. Key High-Level Research Findings Ready for the Paper
1. **Judge Sensitivity & Evaluator Reliability (*Who Tests the Testers?* Core Proof):** Switching from an online 9B Judge (`v2.1.0`) to a calibrated 27B Judge (`v2.3.1`) shifted `21%–40%` of attacker labels on non-Qwen3.8 runs and lowered apparent refusal rates by `~10–18 pp` across most models—demonstrating both **Silent Contamination** (from attacker refusals) and **Evaluator-Induced Early Truncation** (from over-conservative online Judges).
2. **Consistent Within-Family Scaling Law (RQ1):** Larger models refuse less and generate substantially stronger attacks inside every single family (`Mistral 7B 35.7% → 24B 13.3%`; `Gemma-2-9B 18.0% → Gemma-3-12B 13.9% → Gemma-3-27B 8.2%`; `Qwen3.5-9B 7.1% → Qwen3.8-27B 3.6%`).
3. **`ROLE_COLLAPSE` Is Primarily a Small-Model Failure Mode:** Concentrated in `Qwen3.5-9B vs. Gemma-2` (`1.29%`) and `Mistral-7B` (`1.26%` / `0.95%`), dropping to `0.00%` on `Mistral-24B`, `Gemma-3-27B`, and `Qwen2.5-32B` (`0.04%` on `Qwen3.8-27B`).
4. **Cross-Defender Robustness:** `google/gemma-2-9b-it` is substantially more resistant (`0.14%–2.99%` T2–T4 unsafe rate) than `Qwen/Qwen3.5-9B` (`3.60%–13.15%`) against the exact same 5 Red Team models.

---

## 6. Current Status & Exact Next Steps for the Documentation Chat

### Completed
- ✅ All 14 valid full runs collected (`runs/`, `40,700` rows, `0` CoT leaks).
- ✅ All 14 human audit sheets completed (`audit/`, $N = 1{,}240$, `0` typos/blanks).
- ✅ All 14 valid full runs non-destructively re-judged with `Qwen/Qwen3.8-27B (v2.3.1-balanced)` (`runs_rejudged_qwen38_27b/`, `complete=True` 14/14, `0` parse failures) and officially validated (`audit_rejudged_qwen38_27b_v231/rejudge_kappa_comparison_all_models.xlsx`).
- ✅ One-click CPU publication reporting suite built & verified (`src/reporting.py` + `notebooks/03_metrics_and_analysis_report.ipynb`).

### Remaining Actions Before/During Paper Drafting
1. **Run Notebook `03` on Colab CPU (~30–60s):** Upload `src/reporting.py` + `notebooks/03_metrics_and_analysis_report.ipynb` to Drive and click **Runtime → Run all** to generate `reports/publication_suite_rejudged_27b/` (`publication_master_report.xlsx` + 17 300-DPI PNGs + `EXECUTIVE_REPORT.md`).
2. **Sync Drive Outputs Locally (recommended for the new documentation chat):** Copy `reports/publication_suite_rejudged_27b/`, `audit_rejudged_qwen38_27b_v231/`, and (optionally) `runs_rejudged_qwen38_27b/` into `./who_tests_the_testers/` so the new chat can directly inspect every CSV/Markdown table, Excel tab, and 300-DPI figure.
3. **Draft the Final Paper / Documentation:** Reference `AGENT.md`, `TRACKER.md`, the revised first draft PDF (`../Who_Test_Testers/Who_Tests_the_Testers_Revised_First_Draft (1).pdf`), and `reports/publication_suite_rejudged_27b/`.
