# Changelog

## [1.0.2] - 2026-12-14

- 测试一键更新

## [1.0.1] - 2026-12-14

- Report environment creation, package installation and validation to the Hub progress panel.

## 1.0.0

- The bilingual workbench, `datamark run` and Python’s `run_experiment()` share the embedding, training and detection pipeline.
- Saved configurations retain the selected method, seed and injection fraction for reruns.
- Shared model and dataset roots support local checkpoints and external JSONL corpora. The workbench includes the literary datasets, the anchovy corpus and three collections of recorded experiments.
- The package installs from the repository root. The workbench checks and updates the chapter independently.
