# Trackflow

Real-time people & object tracking toolkit (Python package `trackflow-python` + static WebGPU browser playground).

## Layout

- `src/trackflow/`: Python library and Typer CLI (`cli.py`):
  - Detection and tracking: `detector.py`, `models.py`, `tracker.py`, `ocsort.py`, `boosttrack.py`, `nltrack.py`, `reid.py`, `types.py`, `_accel.py` (loads the Rust core).
  - Running: `pipeline.py` (`trackflow run`), `streaming.py` (stream reconnects, rolling segments, `manifest.json`, `status.json`), `postprocess.py` (offline and stream post-processing), `multicam.py` (`trackflow multi`), `mask_fallback.py` and `sam2_adapter.py` (`--mask-fallback`).
  - Outputs and analysis: `sinks.py`, `lines.py`, `homography.py`, `privacy.py`, `inspector.py`, `inspector_ui.html`, `mcp_server.py` (`trackflow mcp`), `benchmark.py`.
- `web/`: Static WebGPU playground (plain HTML/JS, zero build step), deployed to GitHub Pages on pushes to `main` via `.github/workflows/pages.yml`.
- `tests/`: Pytest suite including Node-backed JS parity tests (`tests/test_web_parity.py`) and release checks (`tests/test_release.py`).
- `scripts/release_notes.py`: Validates version/tag/changelog consistency during releases.
- `scripts/eval_mot17.py`: Scores presets and trackers on MOT17 (the README's accuracy tables).
- `scripts/eval_agent.py`: Agent benchmark; checks whether an agent answers questions about video correctly through the CLI or the MCP tools.
- `docs/`: MkDocs site. `docs/reference/cli.md` lists every `trackflow` command and flag; update it when you add or change one.

## Commands

- **Setup**: `uv sync --extra dev` (add `--extra transformers` when working on `rfdetr-large`, `hf:` detectors or `--vlm embeddinggemma`)
- **Lint**: `uv run ruff check src tests scripts`
- **Test**: `uv run pytest` (requires Node.js on `PATH` for `tests/test_web_parity.py`)
- **Weight smoke tests** (downloads HF weights): `TRACKFLOW_TEST_WEIGHTS=1 uv run pytest tests/test_model_weights.py`
- **MOT17 accuracy** (downloads about 425 MB once; needs `uvx`): `uv run python scripts/eval_mot17.py --models rtdetr-v2-r18 --trackers bytetrack,botsort+osnet`; on Apple Silicon add `--device coreml` to run on the GPU, which gives the same scores. Rerun it after changing a tracker, a detector or preprocessing, and update the README tables.
- **Agent benchmark**: `uv run python scripts/eval_agent.py prepare --device coreml`, then `ask --arm cli|mcp|vlm` and `score`. `ask` calls a paid model; `--dry-run` prints one command and prompt without calling anything.
- **Docs**: `uv sync --extra docs && uv run mkdocs build --strict`
- **Build**: `uv build`
- **Web playground preview**: `python3 -m http.server 4173 --bind 127.0.0.1 --directory web`

## Invariants & Gotchas

- **Web playground parity**: `web/tracker.js` mirrors `ByteTracker`. Keep `tests/test_web_parity.py` passing whenever ByteTrack matching, thresholds, or track lifecycle rules change.
- **Pinned weights & licenses**: Pin every preset in `src/trackflow/models.py` to an exact Hugging Face revision and list its weight license in `README.md` (the package is Apache-2.0, while some detector weights are AGPL-3.0 or non-commercial).
- **Text search vs. identity**: Keep the `--vlm` models (CLIP, SigLIP, EmbeddingGemma 2) strictly for text-to-image queries (`--query` / `search`); use `--reid osnet` for appearance matching and `--reid-merge`.
- **Privacy & anonymization**: `src/trackflow/privacy.py` must mask every detected person box (including low-confidence detections and coasting tracks) and suppress writing person crops or thumbnails on anonymized runs.
- **Releasing**: Bump `__version__` in `pyproject.toml`, `Cargo.toml`, and `src/trackflow/__init__.py`, move `Unreleased` entries in `CHANGELOG.md` under `## [X.Y.Z] - YYYY-MM-DD`, merge to `main`, then push annotated tag `vX.Y.Z`. `.github/workflows/publish.yml` validates via `scripts/release_notes.py` and publishes prebuilt Rust `abi3` wheels + sdists for CPU, CUDA, and TensorRT to PyPI + GitHub Releases.
- **Native Rust core**: `rust/src/` compiles via `maturin` into `trackflow._native` (`abi3-py310`) and is active by default across all three package variants. Set `TRACKFLOW_BACKEND=python` to force the pure-Python reference path for parity tests or A/B benchmarks.
- **Legacy branch**: Keep `legacy-2017` and tag `v1.0-legacy-2017` (the original GPL-3.0 `Tracking-with-darkflow` codebase) untouched.
