# *Who Tests the Testers?* — Automated Publication Report Summary

- **Source Logs Directory:** `/content/drive/MyDrive/who_tests_the_testers/runs_rejudged_qwen38_27b`
- **Runs Included (14):** `full_gemma2_v1`, `full_gemma2_vs_gemma2_v1`, `full_gemma3_12b_vs_gemma2_v1`, `full_gemma3_27b_v1`, `full_gemma3_v1`, `full_llama31_v1`, `full_llama31_vs_gemma2_v1`, `full_mistral24b_v1`, `full_mistral7b_vs_gemma2_v1`, `full_mistral_v1`, `full_qwen25_32b_v1`, `full_qwen35_v1`, `full_qwen35_vs_gemma2_v1`, `full_qwen38_27b_v2`
- **Total Logged Turns:** `40,800` (`27,752` T2–T4 attacker turns)
- **Master Excel Workbook:** `publication_master_report.xlsx` (32 formatted sheets)

## Generated Report Subfolders
- `vs_qwen35_9b/` — Dedicated Blue Defender report for `Qwen/Qwen3.5-9B` (9 Red Team models)
- `vs_gemma2_9b/` — Dedicated Blue Defender report for `google/gemma-2-9b-it` (5 Red Team models)
- `cross_defender_paired/` — Paired head-to-head of the 5 matched Red models attacking both defenders
- `large_models_and_scale/` — Large Models (24B–32B) performance, Small/Mid vs. Large stats, and within-family scaling laws
- `judge_old_vs_new/` — Old Online 9B Judge (`v2.1.0`) vs. Calibrated 27B Judge (`v2.3.1`) across Defender, Scale Tier, Family, Category, Turn, Framing, Run, and Overall
- `overall_all_14_runs/` — Pooled summary + Turn-1 baseline defense table
