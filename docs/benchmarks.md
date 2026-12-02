# Benchmarks

All measurements below are reproducible from scripts in the repository. Numbers reflect real runs on standard datasets and public hardware, not cherry-picked synthetic clips.

## Tracker accuracy across 4 official MOT datasets

![Trackflow vs. Roboflow trackers speed and quality Pareto frontier and per-benchmark academic SOTA context](benchmarks-trackers.png)

Evaluated across **81 videos (~59,800 frames)** using identical detections from Trackflow's default Apache-2.0 detector (`rtdetr-v2-r18`, `--threshold 0.45`, Trackflow v0.7.0 on an Apple M4 Pro) so every row isolates the tracking algorithm alone:

| Tracker | DanceTrack (25) | SportsMOT (45) | MOT17 (7) | MOT20 (4) | Mean HOTA | Total ID switches | Tracker FPS | End-to-End FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`nltrack --reid vit-tiny --postprocess`** *(offline, Apache-2.0)* | **47.8** | **53.8** | 50.6 | 27.8 | **45.0** | **4,132** | — | — |
| **`nltrack --reid osnet --postprocess`** *(offline)* | 47.5 | 52.5 | **50.8** | **27.9** | 44.7 | 4,293 | 229 | 8.1\* |
| **`nltrack --reid vit-tiny`** *(Apache-2.0)* | 47.1 | 50.8 | 48.7 | 26.5 | 43.3 | 5,238 | — | — |
| **`nltrack --reid osnet`** | 47.1 | 50.2 | 48.1 | 26.1 | 42.9 | 5,193 | 228 | 8.1 |
| **`botsort --reid osnet --postprocess`** *(offline)* | 42.3 | 50.2 | 49.7 | 25.7 | 42.0 | 4,760 | 247 | 8.2\* |
| **`nltrack`** *(no Re-ID)* | 39.0 | 45.6 | 47.3 | 26.3 | 39.6 | 6,209 | 246 | 9.7 |
| **`botsort --reid osnet`** | 39.0 | 45.0 | 46.9 | 24.4 | 38.8 | 6,437 | 252 | 8.2 |
| **`ocsort`** *(no Re-ID)* | 37.9 | 46.0 | 46.3 | 23.3 | 38.4 | 5,501 | 253 | 9.7 |
| **`boosttrack`** *(no Re-ID)* | 37.5 | 44.4 | 46.9 | 24.0 | 38.2 | 5,549 | 251 | 9.7 |
| **`botsort`** *(no Re-ID)* | 36.7 | 44.3 | 46.5 | 24.3 | 37.9 | 6,475 | 256 | 9.7 |
| `bytetrack` *(also in browser)* | 33.1 | 39.8 | 45.1 | 23.5 | 35.4 | 7,038 | **73,769** | **10.1** |
| *Roboflow `cbiou` (`0.45/0.50`)* | 36.0 | 43.4 | 46.4 | 24.2 | 37.5 | 7,533 | 2,050 | 10.1 |
| *Roboflow `botsort` (`0.45/0.50`)* | 35.9 | 43.6 | 46.2 | 24.0 | 37.4 | 6,922 | 204 | 9.7 |
| *Roboflow `ocsort+cmc` (`0.45`)* | 33.4 | 43.7 | 44.2 | 15.9 | 34.3 | 8,057 | 206 | 9.7 |
| *Roboflow `botsort` (defaults `0.60/0.70`)* | 39.6 | 50.0 | 42.6 | 13.6 | 36.4 | 4,349 | 218 | 9.7 |

### How to read these numbers

- **HOTA (0–100, higher is better)**: Balances detection accuracy and association accuracy equally.
- **ID switches (lower is better)**: Count of mid-video ID swaps or resets.
- **Tracker FPS vs End-to-End FPS**: Tracker FPS measures association alone (including camera-motion compensation); End-to-End FPS adds per-frame detection and `osnet` Re-ID crops when enabled, both timed on CoreML. For every tracker except ByteTrack, OpenCV camera-motion compensation is most of the `~4–5 ms/frame` tracker time; matching itself takes `0.06–1 ms/frame` on the Rust core.
- **`--postprocess` rows (\*)**: offline, for recorded videos only; their Tracker and End-to-End FPS include the post-processing pass (`~60–430 ms` per video on average).
- **Datasets**: **DanceTrack** (25 clips of dancers in identical outfits), **SportsMOT** (45 fast-panning sports clips), **MOT17** (7 busy street scenes), **MOT20** (4 dense pedestrian crowds, second halves).
- **Why academic SOTA is higher (~66–77 HOTA)**: Leaderboard papers train a specialist detector (usually YOLOX-X) directly on each dataset — learning, for instance, to ignore crowd spectators in SportsMOT — and often interpolate tracks offline after the video ends. Trackflow runs one off-the-shelf, general-purpose Apache-2.0 COCO detector live, frame by frame. Pass `--threshold 0.6` on sports broadcasts for spectator filtering comparable to Roboflow's `0.60/0.70` default.

Reproduce with [`scripts/eval_benchmarks.py`](https://github.com/obendidi/trackflow/blob/main/scripts/eval_benchmarks.py) (controls run `trackers==2.7.0`, scored via `trackers eval`, matching TrackEval).

## Native Rust core vs. pure Python (v0.7.0)

Every wheel bundles the compiled `trackflow._native` Rust extension (`abi3-py310`) and uses it by default. Set `TRACKFLOW_BACKEND=python` to force the pure-Python reference path, or check the active backend with `trackflow info`.

Measured interleaved on Apple M4 Pro (`OMP_NUM_THREADS=4`, 1080p inputs and 1,203 crowded `MOT20-03` frames, tracker times without camera-motion compensation, `0` ID diffs across all trackers):

| Component / Tracker | `v0.6.1` *(NumPy/SciPy)* | Pure-Python + OpenCV (`#148`) | **Rust default (`_native`)** | Speedup vs `v0.6.1` | Parity |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `detector.preprocess` (`norm=False`, 1080p) | `0.888 ms/f` | `0.414 ms/f` | **`0.308 ms/f`** | **2.9x** | `0.0` diff |
| `detector.preprocess` (`norm=True`, 1080p) | `3.425 ms/f` | `0.479 ms/f` | **`0.304 ms/f`** | **11.3x** | `4.77e-7` |
| `ReidEmbedder` crop prep *(16 crops)* | `4.183 ms/f` | `0.960 ms/f` | **`0.587 ms/f`** | **7.1x** | `0.0` diff |
| `postprocess_detr_outputs` *(300×80)* | `0.197 ms/f` | `0.167 ms/f` | **`0.040 ms/f`** | **4.9x** | `0.0` box diff |
| `bytetrack` *(MOT20-03)* | `0.911 ms/f` | `0.878 ms/f` | **`0.079 ms/f`** | **11.5x** | `0` ID diffs |
| `botsort` *(MOT20-03)* | `0.872 ms/f` | `0.841 ms/f` | **`0.092 ms/f`** | **9.5x** | `0` ID diffs |
| `botsort + osnet` *(MOT20-03)* | `1.204 ms/f` | `1.201 ms/f` | **`0.151 ms/f`** | **8.0x** | `0` ID diffs |
| `ocsort` *(MOT20-03)* | `0.949 ms/f` | `0.916 ms/f` | **`0.058 ms/f`** | **16.3x** | `0` ID diffs |
| `boosttrack` *(MOT20-03)* | `1.280 ms/f` | `1.218 ms/f` | **`0.093 ms/f`** | **13.8x** | `0` ID diffs |
| `boosttrack + osnet` *(MOT20-03)* | `1.608 ms/f` | `1.466 ms/f` | **`0.181 ms/f`** | **8.9x** | `0` ID diffs |
| `nltrack` *(MOT20-03)* | — | `1.579 ms/f` | **`0.137 ms/f`** | **11.5x** *(vs `#148`)* | `0` ID diffs |
| `nltrack + osnet` *(MOT20-03)* | — | `2.277 ms/f` | **`0.962 ms/f`** | **2.4x** *(vs `#148`)* | `0` ID diffs |
| `postprocess_records` *(68.9k rows)* | — | `982.3 ms` | **`885.8 ms`** | **1.11x** *(vs `#148`)* | bit-exact |

These are matching-only times. With camera-motion compensation on (the default for `botsort`, `ocsort`, `boosttrack` and `nltrack`), the OpenCV optical-flow step takes most of the `~4–5 ms/frame`, which is why those trackers show `~230–260` FPS in the 81-video table above while ByteTrack shows `~74,000`. Reproduce on your own CPU/CUDA/TensorRT machine with `uv run python scripts/bench_rust_vs_python.py`.

## Detector accuracy on MOT17 (with ByteTrack)

| Preset | HOTA | IDF1 | MOTA | License |
| :--- | ---: | ---: | ---: | :--- |
| `dfine-m-amodal` | **51.2** | **61.6** | **44.2** | Apache-2.0 |
| `dfine-s-amodal` | 49.9 | 59.3 | 42.3 | Apache-2.0 |
| `dfine-s-crowd` | 48.7 | 57.6 | 40.1 | Apache-2.0 |
| `dfine-s-person` | 48.3 | 57.2 | 41.8 | Apache-2.0 |
| `dfine-m` | 46.5 | 55.1 | 39.2 | Apache-2.0 |
| `rtdetr-v2-r18` *(default)* | 45.1 | 53.9 | 39.8 | Apache-2.0 |
| `rfdetr-large` | 44.3 | 51.1 | 35.9 | Apache-2.0 (`[transformers]`) |
| `rfdetr-medium` | 42.9 | 49.7 | 34.8 | Apache-2.0 |
| `yolo26n` | 37.4 | 41.4 | 27.9 | AGPL-3.0 |
| `rfdetr-nano` | 36.5 | 40.5 | 28.2 | Apache-2.0 |

`dfine-s-person` runs at `41.4` FPS on M4 Pro CoreML with ByteTrack (vs `10.0` for `rtdetr-v2-r18` and `7.3` for `dfine-m`). It detects only people. Its largest gain is on dense crowds (`35.7` vs `23.5` HOTA on MOT20 with ByteTrack); on SportsMOT it also detects spectators and scores lower (`35.4` vs `42.0`). `dfine-s-crowd` pushes that trade further: `42.2` HOTA on MOT20 and `27.0` on SportsMOT. `dfine-s-amodal` (`45.9` FPS CoreML FP32 / `60.2` FPS FP16) and `dfine-m-amodal` (`29.6` / `36.2` FPS) predict full-body amodal boxes on dense crowds (COCO + Open Images only, no CrowdHuman or Objects365). Paired with `nltrack --reid vit-tiny --postprocess` (`--threshold 0.55`) and the static spectator gate (`auto` / `on` for broadcast sports), `dfine-m-amodal` reaches `54.76` / `55.22` mean HOTA across all 81 official validation videos (`55.74` MOT17, `51.95` MOT20, `53.38` DanceTrack, `57.97` / `59.82` SportsMOT) and `dfine-s-amodal` reaches `54.25` / `54.65`. The spectator gate is a Python option for now (`postprocess_records(..., suppress_static_background="auto")`). `trackflow run --postprocess` leaves it off, and on sports footage the extra spectator tracks then cost `dfine-m-amodal` about `26` HOTA on SportsMOT. The detection threshold and the gate were tuned on all MOT17 and MOT20 validation videos plus 6 DanceTrack and 6 SportsMOT clips. On the 58 DanceTrack and SportsMOT videos left out of that tuning, both stacks score `0.4`–`0.5` HOTA lower (`55.24` vs `55.68` for `dfine-m-amodal`, `54.72` vs `55.20` for `dfine-s-amodal`, mean of the two sets). The SportsMOT validation clips were also viewed while designing the gate, so its SportsMOT gain may still be slightly optimistic.

## Natural-language track search (PA-100K & UPAR)

![Natural-language track search quality vs. speed across 23,287 labeled pedestrian crops](benchmarks-search.png)

Measured across **23,287 labeled pedestrian crops** (10,000 PA-100K across 18 clothing/accessory queries; 13,287 UPAR across 20 color/attribute queries) with [`scripts/eval_text_search.py`](https://github.com/obendidi/trackflow/blob/main/scripts/eval_text_search.py):

| `--vlm` | PA-100K mAP | UPAR mAP | Speed | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `embeddinggemma` | **0.507** | **0.561** | ~10 crops/s (M4 Pro MPS) | PyTorch (`[transformers]` extra) |
| `siglip2` | **0.442** | **0.488** | ~45 crops/s (CPU ONNX INT8) | Best pure-ONNX preset |
| `siglip` | 0.420 | 0.459 | ~28 crops/s (CPU ONNX INT8) | Pure ONNX INT8 |
| `clip` *(default)* | 0.288 | 0.357 | **146 crops/s** (CPU ONNX INT8) | Fastest screening option |

## GPU throughput & parity (NVIDIA T4 & L4)

### NVIDIA Tesla T4 (CUDA FP32 vs TensorRT 10 FP16)

Measured inside an isolated venv with system CUDA and TensorRT library paths stripped (proving zero-config pip library preloading) on `vtest.avi` (5-frame box IoU parity against CPU + 40-frame steady-state inference timing):

| Model | CUDA FP32 | TensorRT FP16 *(warm)* | Speedup vs CUDA | Mean IoU vs CPU | Cold build → Warm load |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `rtdetr-v2-r18` *(default)* | 26.4 ms (37.9 FPS) | **8.95 ms (111.7 FPS)** | **3.0x** | 0.988 (`37/37`) | 205 s → **0.95 s** |
| `dfine-s` | 21.5 ms (46.5 FPS) | **8.21 ms (121.8 FPS)** | **2.6x** | 0.980 (`54/53`) | 262 s → **0.68 s** |
| `dfine-m` | 33.7 ms (29.6 FPS) | **10.65 ms (93.9 FPS)** | **3.2x** | 0.984 (`42/42`) | 247 s → **1.32 s** |
| `yolo26n` *(AGPL)* | 11.5 ms (86.8 FPS) | **7.37 ms (135.6 FPS)** | **1.6x** | 0.985 (`26/26`) | 261 s → **0.16 s** |
| `rfdetr-nano` | **18.1 ms (55.4 FPS)** | FP32 (`trt_fp16=False`) | — | 1.000 (`30/30`) | Kept in FP32 (FP16 overflows DINOv2) |
| `rfdetr-medium` | **40.5 ms (24.7 FPS)** | FP32 (`trt_fp16=False`) | — | 1.000 (`31/31`) | Kept in FP32 (FP16 overflows DINOv2) |
| `osnet` Re-ID *(8 crops)* | 19.2 ms | **10.5 ms** *(static B=8)* | **1.8x** | 1.000 cos (`0.99996`) | 0.15 s load |

### NVIDIA L4 end-to-end PyPI package verification

End-to-end `trackflow run` (video decode + inference + ByteTrack + Parquet/JSONL export, `--no-video`) verified directly from published PyPI `0.6.1` wheels in a fresh venv with system CUDA/TRT paths stripped (`rtdetr-v2-r18`, `vtest.avi`, 120 frames):

| Package | Active provider | End-to-End FPS | Inference latency |
| :--- | :--- | ---: | ---: |
| `trackflow-python-cuda==0.6.1` | `CUDAExecutionProvider` | 30.1 FPS | 31.1 ms |
| `trackflow-python-tensorrt==0.6.1` *(warm cache)* | `TensorrtExecutionProvider` | **92.8 FPS** | **9.7 ms** |

## Benchmark on your own hardware

```bash
trackflow benchmark footage.mp4 \
  --models rfdetr-nano,rtdetr-v2-r18,dfine-s \
  --trackers bytetrack,botsort,ocsort
```

Omitting the video argument generates a synthetic crowd clip automatically. Add `--split-screen` to render a side-by-side comparison clip against the original 2017 Trackflow baseline speed.
