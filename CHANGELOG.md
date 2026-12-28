# Changelog

Notable changes in each release. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Each GitHub release uses its version's section from this file as its notes.

## [Unreleased]

## [0.10.2] - 2026-12-28

### Added

- MCP `query_line_counts`, `query_dwell` and `query_sql` return `coverage` for `run_id` queries on `--roll-seconds` runs too, so a count over data that `--max-segments` deleted no longer looks like a real zero.
- `trackflow multi` runs with rolling segments return `coverage` too: the times every camera was recording. `coverage_by_camera` lists each camera's own times, so you can tell which one was offline. Runs recorded by earlier versions return neither.
- Line crossings in rolling `trackflow multi` runs carry `wall_time_utc`, so MCP `query_line_counts` can limit them to a clock-time window. It used to fail with an error. Their `manifest.json` now fills in `closed_through_utc`, which was always `null`.

### Fixed

- MCP `coverage` leaves out time when a live camera sent no frames for more than 2 s, such as a dropped connection or a slow start. It counted as recorded, so an outage read as "nobody came". `manifest.json` lists these stretches in `gaps_utc`; runs recorded by earlier versions don't have them.
- `--anonymize blur`, `pixelate` and `face-blur` left people close to the camera recognizable, because the blur width (31 px) and mosaic blocks (10 px) were fixed. Both now grow with the person box, in the browser playground too. `face-blur` also covers more than the top 30% of the box when the bottom of the frame cuts the person off. Videos anonymized by earlier versions keep the weak masking, so rerun them from the source if they show people close up.

## [0.10.1] - 2026-12-28

### Added

- `trackflow run` and `trackflow multi` warn when a video file stops decoding more than 1 s before the duration it lists, which means it may be cut off or damaged. `summary.json` records it as `source_ended_early` (`sources_ended_early` per camera for `multi`), the HTML report shows it, and the MCP `list_runs` tool returns it. The run still finishes with exit code 0. Browser recordings that list no duration can't be checked, and damage in the middle of a file is not reported. An intact MKV or WebM whose audio runs longer than its video also gets the warning.

### Changed

- `timestamp_s` for video files is now each frame's own timestamp in the video instead of frame number / frame rate, as `--roll-seconds` runs already did. Variable-rate videos get different timestamps, line counts and zone times; constant-rate files change by less than a millisecond. `--fps` still spaces the frames evenly.
- `TrackCardIndex.rebuild_from_postprocess` takes `frame_dts` (seconds per frame index) instead of a single `frame_dt_s`.

### Fixed

- Chrome recordings were read at 1000 fps, so most line crossings and nearly all zone time were lost and `annotated.mp4` lasted under a second. A reported rate above 120 fps is now checked against the frames' timestamps.
- Zone time on variable-rate files follows the real time between frames, with `--roll-seconds` too. A gap longer than 2 s counts as 2 s, unless the video's normal frame spacing is longer.
- MCP `export_clip` picks the right frames, and so the right stored privacy boxes, in variable-rate videos.
- MCP camera queries no longer report time deleted by `--max-segments` as recorded. `coverage` still included it, so an agent asking about last week got zero crossings instead of "unknown". `manifest.json` now records `deleted_through_utc` for each kind of segment. For runs recorded by 0.10.0, `coverage` starts at the oldest segment left if earlier ones may have been deleted.

## [0.10.0] - 2026-12-06

### Added

- Stream and `--roll-seconds` runs keep `status.json` in the run folder current about once a second: whether the camera is online, people in view by class, line totals since the run started, and recent FPS. It also updates while the camera sends no frames, so a stalled camera shows offline within about 2 s. When the run ends, it records why: `stopped`, `source_ended`, `limit`, or `error`.
- `manifest.json` and `status.json` record `closed_through_utc`: every row and event before that time is in a closed segment and won't change, so a query below it gives the same answer every time. It advances even when nobody is in view. Rolling events now carry `wall_time_utc`. Stream events (`stream_disconnected`, `stream_reconnected`, `stream_resolution_changed`) take the time of the frame that delivered them, and keep their own time in `occurred_utc`.
- `live_status` MCP tool: per camera, whether it is online, offline, unknown (no status update for 5 s, so the process crashed or hung) or ended; people in view; line totals since its run started; `closed_through_utc`; and how its previous run ended. Two running runs with one camera id are reported as a conflict.
- `query_line_counts` takes `min_wall_time_utc` (inclusive) and `max_wall_time_utc` (exclusive) to count crossings in a UTC window, and returns the run's `closed_through_utc`. `list_runs` returns each run's `camera_id`.
- `--camera-id` for `trackflow run` (`run(camera_id=...)`) names the camera in `manifest.json` and `status.json`, so the run folders written by each restart can be grouped. It defaults to the output folder name.
- An `observed` column on every track row: `false` when post-processing (`--postprocess` or `--postprocess-mode stream`) filled the box in between detections, `true` when it comes from a detection in that frame. This separates "visible at that moment" from "present".
- `manifest.json` lists the earliest and latest `wall_time_utc` of each retained segment file under `segment_times`, so a reader can skip segments outside a time window.
- MCP queries across a camera's restarts: `query_line_counts`, `query_dwell` and `query_sql` take `camera_id` with `min_wall_time_utc` (and `max_wall_time_utc`, default now) instead of `run_id`. They read every `--roll-seconds` run of that camera, cut to the window and to each run's `closed_through_utc`, and return the runs used and `coverage`, the parts of the window some run recorded, so time when the camera was down shows as missing rather than zero. Line-count buckets start at `min_wall_time_utc`. Only the segments whose `segment_times` overlap the window are read.
- `describe_schema` MCP tool: the views and columns of a run (or a camera's newest run), a one-line meaning for each column, and the rules for reading them, such as identifying a track by `(run_id, track_id)`.
- The MCP `tracks`, `events`, `track_cards`, `id_aliases` and `tracks_canonical` views carry `run_id` and `camera_id`. `tracks` always has the 23 columns of the current schema; runs from older versions read `null` in columns they lack.

### Changed

- MCP query results show times in UTC, and a window bound without an offset (`2026-12-05T14:00:00`) is read as UTC. Before, both followed the machine's time zone.
- `list_runs` reads a run's `camera_id` from `status.json` when it has no `manifest.json`, so RTSP/HTTP runs without `--roll-seconds` show their camera.
- `tracks.parquet`, `tracks.jsonl`, `tracks.csv` and rolling segments share one schema: the 20 columns of 0.9.0 followed by `wall_time_utc`, `generation` and `observed` (23 in all). Rolling segments had `wall_time_utc` and `generation` before. Scripts that read CSV columns by position must expect three more columns at the end; readers that use column names are unaffected. `wall_time_utc` is null for recorded files, and `generation` is 0 there. `STREAM_PARQUET_SCHEMA` is now the same object as `PARQUET_SCHEMA`.

### Fixed

- RTSP/HTTP runs without `--roll-seconds` dropped `wall_time_utc` and `generation` from `tracks.*`, so their rows could not be matched to clock time. They now keep both.
- `trackflow run` without `--roll-seconds` writes every event to `events.json` on RTSP/HTTP streams and with `--postprocess-mode stream`. It used to keep only the last 500, so `line_crossed` events and clock-time `query_line_counts` windows on a long run came out too low; the totals in `summary.json` were right. `--roll-seconds` runs still keep the last 500 in `events.json` and every event in their segments.

## [0.9.0] - 2026-12-04

### Added

- `--save-crops/--no-save-crops` for `trackflow run` (`TrackflowPipeline(save_crops=...)`) controls the raw per-track thumbnails under `crops/` separately from `--anonymize`.

### Changed

- `trackflow run` on a live source (camera, RTSP/HTTP stream) embeds at most 48 people per frame for Re-ID, a different subset each frame; the tracker matches the rest by motion. On dense MOT20 crowd replays (about 180 people per frame) an M4 Pro now processes about twice as many frames (`5.5` → `12.7` FPS on MOT20-05, `6.4` → `12.9` on MOT20-03) with the same line-count accuracy. Video files and image folders still embed every person.
- 24/7 `--roll-seconds` runs no longer save raw person thumbnails by default; pass `--save-crops` to keep them. Anonymized runs still never save them, and `--save-crops` with `--anonymize` is an error.

### Fixed

- CLI help now shows the `[transformers]`, `[sam2]`, and `[mcp]` extras and the optional `name=` prefix of `--line`, which `trackflow run`, `multi`, `mcp`, and `models` used to drop.
- The 0.8.0 notes listed `resume=True` support for rolling 24/7 runs, which does not exist; a restarted stream writes a new run directory.
- `trackflow run` and `trackflow multi` treat SIGTERM (`systemctl stop`, `docker stop`) like the first Ctrl-C: they stop reading frames and still write every output, instead of exiting without `summary.json`.
- A `--roll-seconds` run that fails or stops before its first frame (for example, a camera that cannot be opened) no longer leaves a run folder whose `manifest.json` says it is still live.

## [0.8.0] - 2026-12-02

### Added

- `dfine-s-amodal` (`obendidi/dfine-s-amodal-crowd-ONNX`, `43.2 MB` FP32 / `21.8 MB` FP16) and `dfine-m-amodal` (`obendidi/dfine-m-amodal-crowd-ONNX`, `80.8 MB` FP32 / `40.6 MB` FP16) commercial-safe Apache-2.0 amodal full-body crowd detector presets (`640×960`, trained strictly on COCO 2017 and Open Images V5/V6 with COCO-only init — zero CrowdHuman, Objects365, or MOT benchmark frames; recommended `--threshold 0.55`). On MOT17 with ByteTrack they reach `49.9` / `51.2` HOTA (`59.3` / `61.6` IDF1, `42.3` / `44.2` MOTA vs `48.7` for `dfine-s-crowd` and `45.1` for `rtdetr-v2-r18`). Paired with `nltrack --reid vit-tiny --postprocess` and the static spectator gate (`auto` / `on` for sports), the 100% Apache-2.0 stack reaches `54.25` / `54.65` (`dfine-s-amodal`, `45.9` FPS CoreML FP32 / `60.2` FPS FP16) and `54.76` / `55.22` (`dfine-m-amodal`, `29.6` / `36.2` FPS CoreML) mean HOTA across all 81 official validation videos. The threshold and spectator gate were tuned on 23 of those videos; on the 58 untuned DanceTrack and SportsMOT videos both stacks score `0.4`–`0.5` HOTA lower. `ModelSpec` now supports per-preset `available_precisions` so presets without INT8 artifacts fail loudly on `--precision int8`.
- `--static-crowd-gate off|auto|on` for `trackflow run --postprocess` (`TrackflowPipeline(static_crowd_gate=...)`, or `suppress_static_background` on `postprocess_records` and `postprocess_tracks_array`) that drops seated spectators behind moving players in sports footage. `auto` turns on only when a scene splits into a moving foreground and a static background crowd: across the 81 validation videos it lifts SportsMOT HOTA from `32.0` to `58.0` with `dfine-m-amodal` + `vit-tiny` and changes MOT17, MOT20, and DanceTrack by less than `0.002`. The default is `off`. `scripts/eval_benchmarks.py` gains the same flag.
- `vit-tiny` commercial-safe person Re-ID preset (`--reid vit-tiny`, `obendidi/reid-vit-tiny-ONNX`, Apache-2.0, `11.4 MB` FP16 ONNX, static batch 8): distilled from an Apache-2.0 DINOv2-Base teacher strictly on CC-BY/public-domain data (MEVID, SA-V Subset 51, Open Images V7, and CC-BY/PD COCO 2017; zero MSMT17 or MOT benchmark data). Across all 81 official validation videos (`rtdetr-v2-r18`), `nltrack --reid vit-tiny --postprocess` reaches `45.0` mean HOTA (`47.8` DanceTrack, `53.8` SportsMOT, `50.6` MOT17, `27.8` MOT20; `4,132` ID switches) vs `44.7` (`4,293` ID switches) for MSMT17 `osnet`, lifts `dfine-s-person` DanceTrack/SportsMOT AssA by `+2.08` / `+2.85`, raises 81-video cross-exit `--reid-merge` Best F1 from `45.0%` to `59.0%`, and cuts M4 Pro CoreML Re-ID time by 38% (`18.9` vs `30.4 ms/f`). `ReidEmbedder` now detects static batch inputs automatically on all execution providers.
- `dfine-s-person` detector preset (`obendidi/dfine-s-person-ONNX`, Apache-2.0): a person-only D-FINE-S at 640×960 fine-tuned for crowds on Open Images and COCO, with no CrowdHuman or benchmark data. With ByteTrack it reaches `48.3` HOTA on MOT17 (vs `45.1` for `rtdetr-v2-r18`) and `35.7` on MOT20 (vs `23.5`), and runs at `41.4` FPS on M4 Pro CoreML (vs `10.0`). It scores lower on SportsMOT (`35.4` vs `42.0`) because it also detects spectators.
- `dfine-s-crowd` detector preset (`obendidi/dfine-s-crowd-ONNX`, Apache-2.0): a person-only D-FINE-S at 640×960 for dense crowds, additionally trained on 27,817 Open Images crowd photos labelled by `dfine-s-person`. With ByteTrack it reaches `42.2` HOTA on MOT20 (vs `35.7` for `dfine-s-person` and `23.5` for `rtdetr-v2-r18`) and `48.7` on MOT17, but `27.0` on SportsMOT (vs `35.4`) because it detects spectators.
- 24/7 production streaming runtime (`StreamSupervisor`, `RollingObservationWriter`, `--roll-seconds`, `--max-segments`, `--read-timeout`, `--reconnect/--no-reconnect`): resilient single-owner RTSP/HTTP capture with exponential-backoff reconnect, monotonic epoch/ID-offset resets, atomic rolling Parquet/JSONL segments + `manifest.json`, bounded live memory across trajectories/line states/cards, and a 4-stream fault-injecting soak harness (`scripts/soak_streams.py`).
- Bounded-RAM sliding-window streaming post-processor (`StreamingPostprocessor`, `TrackflowPipeline(..., postprocess_mode="stream")`, `trackflow run --postprocess-mode stream`) with window-local frame indexing, real timestamp preservation, EMA-stabilized Re-ID calibration, and provenance-pinned canonical IDs.
- Multi-camera world-space fusion (`WorldFusionTracker`, `MultiCameraPipeline`, `trackflow multi`) backed by native Rust `NativeWorldFusion` (with `TRACKFLOW_BACKEND=python` parity): projects calibrated camera foot points + Jacobian covariances onto a shared metric floorplan (`FloorplanHomography.from_matrix`, `project_with_covariance`, `calibrate_floor_error`), fuses views via per-camera LAP + mutual-compatibility gating + inverse-covariance updates, writes deduplicated `world_tracks.parquet` + `camera_tracks.parquet`, and includes `scripts/eval_multicam.py` (synthetic occlusion/handoff benchmark + Wildtrack eval-only loader).
- Local Trackflow MCP stdio server (`trackflow mcp`, optional `[mcp]` extra with MIT-licensed `duckdb>=1.3` and `mcp>=1.8`): exposes `list_runs`, `query_dwell`, `query_line_counts`, sandboxed read-only `query_sql`, `search_tracks`, and fail-closed privacy-enforced `export_clip`.

### Changed

- The browser playground is now a local tracking studio that runs Trackflow's Rust core compiled to WebAssembly instead of a JavaScript port of ByteTrack. Drop in a video or use the webcam, track with `nltrack` or `bytetrack`, run the offline `--postprocess` pass, count line crossings, pixelate people, and record MP4, with nothing uploaded. `tests/test_web_parity.py` checks that the WebAssembly and native trackers produce the same IDs.
- README and models guide now flag that the `rfdetr-*` weights were pretrained on Objects365, whose terms limit the dataset to academic use.

## [0.7.0] - 2026-11-28

### Added

- Bundled native Rust/PyO3 core (`trackflow._native`, `abi3-py310`) enabled by default across all three package variants (`trackflow-python`, `trackflow-python-cuda`, and `trackflow-python-tensorrt`), with zero extra packages required (`TRACKFLOW_BACKEND=python` escape hatch, `native_backend` reported in `trackflow info [--json]`, and `scripts/bench_rust_vs_python.py` for local A/B comparisons).
- `--tracker nltrack` (`NonLinearTracker`), a pure Apache-2.0, zero-weight non-linear tracker combining damped dual-anchor motion (`XywhKalmanFilter` + CMC + ORU/OCM), scene-calibrated clean-bank Re-ID (`--reid osnet`), iterative mutual-best matching, guarded lost-track recovery, and duplicate-spawn suppression. Across all 81 official validation videos (`rtdetr-v2-r18`, `--threshold 0.45`), `nltrack --reid osnet` reaches `42.9` mean HOTA (`47.1` DanceTrack, `50.2` SportsMOT, `48.1` MOT17, `26.1` MOT20; `+4.1` mean HOTA and `1,242` fewer ID switches than `botsort --reid osnet`), zero-ReID `nltrack` reaches `39.6` mean HOTA (`+1.2` over `ocsort`), and combining `nltrack --reid osnet --postprocess` reaches `44.7` mean HOTA (`4,294` ID switches, `-33%`).
- Opt-in `--postprocess` offline pass (`TrackflowPipeline(..., postprocess=True)` and `postprocess_records` / `postprocess_tracks_array`) for recorded videos and image directories: splits suspect track switches, links fragmented tracklets with camera-motion-compensated kinematics and self-calibrated OSNet appearance, fills short supported occlusion gaps, and smooths jitter with motion-adaptive two-scale Gaussian filtering. Lifts 4-dataset mean HOTA across all 81 official validation videos by **+3.2 HOTA** on `botsort --reid osnet` (`38.8 → 42.0`: DanceTrack `+3.4`, SportsMOT `+5.3`, MOT17 `+2.8`, MOT20 `+1.2`) and **+0.7 to +1.1 HOTA** without Re-ID, in `~64–265 ms/video` (max `397 ms`), while leaving live `stream()` and `ByteTracker` web parity untouched.
- Optional ambiguity-triggered SAM 2.1 mask fallback (`--mask-fallback sam2.1-tiny|sam2.1-small|sam2.1-base-plus`, `--mask-budget`, optional `[sam2]` extra) for resolving dense crowd crossings and short-window ID swaps.
- `--cmc/--no-cmc` flag on `trackflow run` (and `use_cmc` on `TrackflowPipeline` and `create_tracker`) so fixed-camera deployments can disable camera motion compensation cleanly.
- `--postprocess` flag in `scripts/eval_benchmarks.py`, `last_cmc_warp` exposure on `BotSortTracker`, `OcSortTracker`, `BoostTracker`, and `NonLinearTracker`, and an MkDocs Material documentation site published alongside the GitHub Pages playground.

### Changed

- Accelerated DETR/Re-ID tensor conversion (`bgr_to_nchw_f32` / `bgr_batch_to_nchw_f32`: `2.9x–11.3x` faster than `v0.6.1`), DETR output postprocessing + class-aware NMS (`4.9x`), all five multi-object trackers (`ByteTracker` `11.5x`, `BotSortTracker` `8.0x–9.5x`, `OcSortTracker` `16.3x`, `BoostTracker` `8.9x–13.8x`, `NonLinearTracker` `2.4x–11.5x` on crowded 1,203-frame `MOT20-03` with `0` ID diffs and exact `ByteTracker` web parity), and offline `--postprocess` frame overlap calculation (`1.11x` bit-exact) in native Rust (`trackflow._native`), while retaining OpenCV `cv2.dnn.blobFromImage` / `blobFromImages` and vectorized Python fast paths as fallback.
- Deduplicated overlapping person boxes in `PrivacyAnonymizer.apply()` while preserving 100% pixel mask coverage of all tracks, coasting boxes, and raw detections (merging overlapping `blur`/`pixelate` boxes into enclosing unions and clustering overlapping `face-blur` head ellipses into one blur pass per cluster with 2x downscale-blur-upsample on wide kernels), speeding up 1080p anonymization by `11.4x` (`blur`), `7.6x` (`face-blur`), and `2.1x` (`pixelate`).

## [0.6.1] - 2026-11-27

### Added

- Dedicated one-command GPU packages published alongside `trackflow-python`: `trackflow-python-cuda` (bundles `onnxruntime-gpu[cuda,cudnn]`) and `trackflow-python-tensorrt` (bundles `onnxruntime-gpu[cuda,cudnn]>=1.28` + `tensorrt-cu13-libs>=10,<11` and defaults `--device` to `tensorrt`), plus a multi-target `Dockerfile` (`cpu`, `cuda`, `tensorrt`).
- Automatic CUDA, cuDNN, and TensorRT shared-library preloading (`preload_gpu_libraries`) so pip/uv installs work without installing system CUDA Toolkit/TensorRT or setting `LD_LIBRARY_PATH`.
- Persistent TensorRT FP16 engine and timing caches under `~/.cache/trackflow/trt_cache/` (cutting warm startup from ~3–4 minutes to <1 s, with `2.6–3.2x` higher FPS over CUDA on an NVIDIA T4) and automatic FP32 fallback on `rfdetr-*` presets whose DINOv2 activations overflow FP16.
- Hardware diagnostics in `trackflow info [--json]` (NVIDIA GPU detection, Apple Silicon P-core count, preloaded TensorRT libs, and copy-paste GPU commands), `--device` flag on `trackflow compare`, `trackflow search --json`, and `web/llms.txt`.

### Changed

- Pinned ONNX Runtime CPU threads on Apple Silicon to performance cores (`hw.perflevel0.physicalcpu`), speeding up CPU DETR detectors by 17–27% without setting `OMP_NUM_THREADS`.
- Enabled static-batch (`8`) OSNet Re-ID on both CoreML and TensorRT (1.8x faster than CUDA on T4, 5–24x faster than CPU on Apple Silicon with 0.99996–1.00000 cosine parity).
- Overlapped local frame decoding and MP4 rendering/encoding on bounded worker threads in `TrackflowPipeline.run()` (`1.29–1.41x` faster end-to-end 1080p tracking on Apple M4 Pro), resized BGR before RGB conversion in `OnnxDetrDetector.preprocess()`, and removed temporary allocations in `XywhKalmanFilter` and `ocsort._direction`.
- Removed the broken `[cuda]` optional extra from `trackflow-python` (which installed both `onnxruntime` and `onnxruntime-gpu` in the same environment and silently broke GPU providers).

## [0.6.0] - 2026-11-26

### Added

- Apache-2.0 ONNX detector presets `dfine-s` and `dfine-m` (`dfine-m` reaches 46.5 HOTA on MOT17 with ByteTrack and 46.9 with BoT-SORT).
- Pure-ONNX INT8 `--vlm siglip2` preset for natural-language track search without PyTorch (0.442 mAP on PA-100K / 0.488 on UPAR at ~45 crops/s on CPU, outperforming SigLIP 1 in both speed and accuracy).
- `trackflow search <run> "<query>" --export-prompts prompts.json [--pad-s 1.0]` to export top search hits as time windows and clipped normalized `[0, 1]` boxes/points for downstream mask models like SAM 3 ([docs/sam3-handoff.md](docs/sam3-handoff.md)).
- Bundled `onnx-vision-deploy` coding-agent skill (`skills/onnx-vision-deploy/SKILL.md`).
- Full 4-dataset benchmark harnesses (`scripts/eval_benchmarks.py` and `scripts/eval_text_search.py`) and speed-vs-quality Pareto charts in the README across DanceTrack (25 videos), SportsMOT (45), MOT17 (7), MOT20 (4), PA-100K (10,000 crops), and UPAR (13,287 crops).

### Changed

- Unified foreground-masked RANSAC camera-motion compensation (`SparseOpticalFlowCMC`), direct `[cx, cy, w, h]` noise-scaled Kalman filtering (`XywhKalmanFilter`), and height-modulated IoU (`compute_hmiou_matrix`) across BoT-SORT, OC-SORT, and BoostTrack++, while keeping ByteTrack bit-exact with the browser playground. Across all 4 official MOT validation sets (81 videos, identical `rtdetr-v2-r18` detections), Trackflow outperforms matched-threshold Roboflow `trackers==2.7.0` on every dataset (37.9–38.8 vs 34.3–37.5 mean HOTA).

### Fixed

- Enabled ImageNet normalization on `rfdetr-nano`, `rfdetr-small`, `rfdetr-medium`, and `rfdetr-base` (overriding `do_normalize: false` in the upstream ONNX preprocessor sidecar), lifting `rfdetr-medium` on MOT17 from 41.2 to 42.9 HOTA (+3.3 IDF1).
- Routed `ReidEmbedder(backend="osnet")` to CPU when `--device coreml` or `mps` is passed, avoiding CoreML MLProgram recompilation stalls on dynamic per-frame crop batch sizes.
- Preserved matched active track IDs during BoostTrack duplicate pruning and forwarded `new_track_thresh` through `create_tracker`.

## [0.5.1] - 2026-11-25

### Added

- `trackflow inspect` renders the actual video or image-folder frames behind Track Debugger boxes/trails (with a `Video` toggle) and behind the 4-Point Floorplan calibration cloud via `GET /api/frame/<frame_idx>`. Anonymized runs never serve raw source frames and only read from `annotated.mp4` when present.
- Migration guides for [Google Cloud Video Intelligence (`OBJECT_TRACKING`)](docs/migrate-google-video-intelligence.md) and [AWS Rekognition (`StartPersonTracking` / People Pathing)](docs/migrate-aws-rekognition.md), plus an animated `trackflow inspect` walkthrough in the README.

## [0.5.0] - 2026-11-25

### Added

- `--vlm embeddinggemma` scores `--query` and powers `trackflow search` with Google's EmbeddingGemma 2 (install `trackflow-python[transformers]`). On 4,000 human-labelled pedestrian crops it ranked people matching clothing and accessory queries above SigLIP on 33 of 34 queries, and runs at 6.3 FPS against SigLIP's 6.9 on a crowded street clip. Its `--query-threshold` defaults to 0.71 to match its score scale.

### Changed

- The `transformers` extra now requires transformers 5.18 or later and installs sentence-transformers.
- Runs with `--query` or `--vlm` embed each track when it first appears and then at ages 1, 2, 4, 8 seconds and so on, and average those crops, instead of embedding every track every 5 frames. Runs with them are 2.3 to 2.5 times faster on busy scenes (3.0 to 6.9 FPS on a crowded street with SigLIP on an Apple M4 Pro), with search results about the same. `TrackCardIndex` no longer takes `embed_every_n_frames`.

### Fixed

- `--query` with `--vlm siglip` flags matching tracks instead of none, and `--query` with CLIP, the default, no longer flags nearly every track. `--query-threshold` now defaults to 0.08 for SigLIP and 0.27 for CLIP instead of 0.22 for both, and `TrackCardIndex` uses the same per-model default.
- Ctrl-C stops a run and still writes its track cards, events, summary and report, so a camera or stream run can be searched and inspected afterwards. Before, Ctrl-C kept only the track tables. A second Ctrl-C aborts.

## [0.4.3] - 2026-11-24

### Changed

- Requires ONNX Runtime 1.20 or later (was 1.17).

### Fixed

- `--device coreml` runs detectors and Re-ID on the Apple GPU with the same boxes as the CPU, using about a third of the CPU. YOLO26 presets no longer return wrong boxes on it.

## [0.4.2] - 2026-11-24

### Fixed

- YOLO26 presets keep each frame's aspect ratio and pad it with gray, as YOLO is trained, instead of stretching it to 640×640. With ByteTrack on MOT17, YOLO26 Nano goes from 29.9 to 37.4 HOTA.
- The browser playground letterboxes YOLO26 Nano frames the same way.

## [0.4.1] - 2026-11-23

### Fixed

- `--line` counts a crossing only once the track has stayed on the new side for 0.3 seconds, so boxes that jitter across the line in crowds no longer inflate the counts.

## [0.4.0] - 2026-11-23

### Added

- `--line name=x1,y1,x2,y2` counts tracks crossing a line in each direction, with totals in the run summary, `summary.json` and the HTML report, and a `line_crossed` event per crossing.

### Changed

- The `--anonymize` help and the playground label say that `face-blur` blurs the top 30% of each person box, so nobody mistakes it for a face detector.

### Fixed

- `LICENSE` now has the official Apache-2.0 text word for word, so GitHub and license scanners recognize it.

## [0.3.0] - 2026-11-23

### Added

- `--tracker ocsort`: [OC-SORT](https://arxiv.org/abs/2203.14360) (CVPR 2023). After an occlusion it re-matches a track to its last observed box and corrects the motion model along the gap.
- `--tracker boosttrack`: [BoostTrack++](https://arxiv.org/abs/2408.13003) (2024). It raises the confidence of weak detections that fit a track or look like a new object, compensates for camera motion, and matches on appearance with `--reid osnet`.
- `OcSortTracker`, `BoostTracker` and `TRACKER_NAMES` in the Python API.
- GitHub releases, with notes from this changelog and the wheel and source archive attached.

### Changed

- The pipeline computes Re-ID embeddings for the detections the chosen tracker uses, instead of only for BoT-SORT. A custom tracker opts in with `embedding_min_confidence`.

### Fixed

- An unknown `--tracker` name fails right away instead of after the model downloads.
- A run that fails before writing anything, such as one with a missing source file, no longer leaves an empty `runs/run-N` folder.

## [0.2.0] - 2026-11-23

### Added

- Detector presets for RF-DETR Small, Medium and Large, YOLO26 n/s/m/l/x, and DEIMv2 Atto and S, for 14 in total. Each preset is pinned to a Hugging Face revision.
- Any Transformers object-detection checkpoint with `-m hf:owner/repo` and the `transformers` extra, on CPU, CUDA or Apple's MPS.
- `TrackflowPipeline.stream(frames)`, which returns tracks frame by frame without writing files.
- `Detector` and `Tracker` protocols, a `tracker_factory` hook, `create_detector`, and type hints (`py.typed`).
- `--export mot`, which writes MOTChallenge files that TrackEval scores directly.
- RTSP/HTTP streams and image folders as sources, `--fps`, `trackflow models --json`, and `trackflow inspect` with no argument to open the latest run.
- CI on macOS and Windows.

### Changed

- Every `run`, `compare` and `benchmark` writes to a new `runs/<name>-N` folder, and `-o` must point to an empty folder, so a new run never mixes with an old one's files.
- `--reid-merge` only links people who have been gone longer than the tracker's own recovery window, so it merges less often.
- The benchmark's split screen shows the speed published for the 2017 version instead of a simulated replay.

### Fixed

- ByteTrack and BoT-SORT matching is class-aware, so a person and a backpack in the same box stay separate tracks.
- D-FINE INT8 no longer crashes on Apple Silicon.
- An unknown model name or an unavailable `--device` is a clear error instead of a traceback or a silent fallback to CPU.
- The browser playground gets the same tracker fixes, releases the old model when you switch, and builds its privacy backdrop from the frame.

## [0.1.1] - 2026-11-23

### Added

- The `rfdetr-nano` preset.
- `--reid osnet`, an OSNet person Re-ID model for BoT-SORT appearance matching, and opt-in `--reid-merge` to give people who leave and come back their earlier ID.
- `--vlm clip|siglip` for `--query` and `trackflow search`.

### Changed

- CLIP and SigLIP are no longer used for identity. `--reid clip` still works, with a warning, as `--vlm clip`.
- A new track needs a second detection before it gets an ID, and a box mostly inside an already tracked person no longer starts a track.
- Box matching tolerates more movement when frames are processed further apart, which keeps IDs stable with `--skip` and in slow browsers.
- Anonymization blurs every detected person, including low-confidence detections and people the tracker briefly missed, and anonymized runs write no person crops or thumbnails.

### Fixed

- `trackflow run` no longer crashes with an `AttributeError` from the progress bar.
- In the browser playground, confidence scores no longer let background boxes through, and IDs no longer hop between people.
- BoT-SORT camera-motion compensation no longer compares against a stale frame.
- Without CUDA, ONNX Runtime falls back to CPU automatically.

## [0.1.0] - 2026-11-23

First release of Trackflow, a rewrite of the 2017 Tracking-with-darkflow project under Apache-2.0. The 2017 code stays on the `legacy-2017` branch under GPL-3.0.

### Added

- ONNX Runtime detectors (RT-DETRv2, D-FINE, RF-DETR) with ByteTrack and BoT-SORT.
- The `trackflow` CLI, with Parquet, JSONL, CSV, HTML and annotated MP4 output.
- Text queries (`--query`) and `trackflow search`, with CLIP or SigLIP.
- `trackflow inspect`, a local web UI to review runs, compare trackers and project tracks onto a floorplan.
- Anonymization by face blur, blur, pixelation or stick figures.
- A browser playground on GitHub Pages.
- A benchmark against the 2017 version.

### Known issues

- `trackflow run` crashes with an `AttributeError` from the progress bar. Use 0.1.1 or later.

[Unreleased]: https://github.com/obendidi/trackflow/compare/v0.10.2...HEAD
[0.10.2]: https://github.com/obendidi/trackflow/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/obendidi/trackflow/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/obendidi/trackflow/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/obendidi/trackflow/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/obendidi/trackflow/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/obendidi/trackflow/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/obendidi/trackflow/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/obendidi/trackflow/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/obendidi/trackflow/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/obendidi/trackflow/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/obendidi/trackflow/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/obendidi/trackflow/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/obendidi/trackflow/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/obendidi/trackflow/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/obendidi/trackflow/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/obendidi/trackflow/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/obendidi/trackflow/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/obendidi/trackflow/releases/tag/v0.1.0
