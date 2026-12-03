# Reproducibility and release instructions

The results are frozen; do not rerun searches to select a favorable outcome. The audited source files are identified by `source_verification.json`. The final audit and stage protocols are the source of truth.

1. Clone the repository and obtain each competition's data via its authorized source. Do not redistribute raw competition data or submission files.
2. Record Python, Kaggle CLI, LightGBM, pandas and NumPy versions; use the versions in worker journals where recorded. No exact dependency lock was verified by this script.
3. Review the frozen protocols under `benchmarks/`, including the confirmation, mapping, mechanism and saturation plans. Original LLM inference may not be reproducible bit-for-bit because hosted models can change; frozen proposal pools allow downstream replay.
4. From the project root, run `bash scripts/audit.sh audit` to regenerate the audit (queries Kaggle scores), then `bash scripts/publication_review.sh` to regenerate these notes, tables and figures without new remote execution.
5. Review the final report, source checksums, repaired worker versions, tracked-file flags and the manual review checklist. Do not blindly stage all files.
6. Choose a license only for code you have rights to publish; verify competition terms and third-party licenses separately. Use an explicit allowlist to stage reviewed artifacts; tag only after review.

No new fitting, Kaggle pushes, submissions, or Git mutations are performed by the publication-review script.

Current entry points: [reproduction guide](../../docs/REPRODUCTION.md).
