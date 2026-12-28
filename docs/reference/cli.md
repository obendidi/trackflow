# CLI & Output Schema

All three packages (`trackflow-python`, `trackflow-python-cuda`, `trackflow-python-tensorrt`) install the `trackflow` command.

## Commands

### `trackflow run <source>`

Run detection and tracking on a video file, image directory (natural sort: `frame_2` before `frame_10`), RTSP/HTTP URL, or camera index (`0`).

```bash
trackflow run crowd.mp4 \
  --model rtdetr-v2-r18 \
  --tracker botsort \
  --reid osnet \
  --classes person,backpack \
  --line "door=640,300,640,720" \
  --export parquet,jsonl,csv,mot,html
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model` | `rtdetr-v2-r18` | Built-in preset, Hugging Face ONNX repo (`owner/repo`), local `.onnx`, or `hf:owner/repo` (`[transformers]` extra) |
| `--precision` | `fp32` | ONNX weight precision: `fp32`, `fp16`, or `int8` |
| `-t, --tracker` | `bytetrack` | `bytetrack`, `botsort`, `ocsort`, `boosttrack`, or `nltrack` |
| `-d, --device` | `auto` *(or `tensorrt` in tensorrt package)* | ONNX: `auto`, `cpu`, `cuda`, `coreml`, `tensorrt`. Transformers: `auto`, `cpu`, `cuda`, `mps` |
| `--threshold` | `0.45` | High-confidence tracking threshold (`0.0–1.0`) |
| `-c, --classes` | `person` | Comma-separated class names, or `all` |
| `--reid` | `none` | Person Re-ID encoder for BoT-SORT, BoostTrack, or NLTrack and `--reid-merge`: `none`, `vit-tiny`, `osnet`, `color` |
| `--reid-merge / --no-reid-merge` | `--no-reid-merge` | Re-link people who leave the frame and return later (requires `--reid vit-tiny` or `--reid osnet`) |
| `--cmc / --no-cmc` | `--cmc` | Camera motion compensation for BoT-SORT, OC-SORT, BoostTrack++, and NLTrack. Pass `--no-cmc` on fixed cameras to save about 5–6 ms per frame |
| `-q, --query` | `None` | Natural-language query to highlight matching tracks live |
| `--vlm` | `clip` when `--query` is set, else `none` | Vision-language model: `none`, `clip`, `siglip`, `siglip2`, `embeddinggemma` |
| `--query-threshold` | Per-VLM default | Override cosine similarity cutoff for `--query` matches |
| `--anonymize` | `none` | `none`, `face-blur`, `blur`, `pixelate`, or `skeleton` |
| `--save-crops / --no-save-crops` | On for files and folders, off with `--roll-seconds` | Save one raw person-crop thumbnail per track under `crops/`. Cannot be combined with `--anonymize` |
| `--homography` | `None` | Path to 4-point floorplan calibration JSON |
| `--line` | `None` | Directional counting line `[name=]x1,y1,x2,y2` in pixels (repeatable) |
| `--skip` | `0` | Skip `N` frames between detections |
| `--max-frames` | `None` | Stop after `N` source frames |
| `--fps` | Source FPS *(25 for image folders)* | Override the source frame rate and space frames evenly, instead of using the video's own timestamps |
| `-o, --output` | `runs/run-N` | Empty output directory (refuses non-empty directories to prevent mixing runs) |
| `--save-video / --no-video` | `--save-video`, or `--no-video` with `--roll-seconds` | Write `annotated.mp4` |
| `--export` | `parquet,jsonl,html` | Comma-separated formats: `parquet`, `jsonl`, `csv`, `mot`, `html`. With `--roll-seconds`, tracks go to Parquet segments instead of `tracks.*` files |
| `--display` | `False` | Open an OpenCV live window (requires `trackflow-python[display]`) |

#### Post-processing

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--postprocess / --no-postprocess` | `--no-postprocess` | After tracking a recorded video or image folder, split mid-track ID swaps, stitch broken tracklets, fill short occlusion gaps, and smooth boxes. Rejects live sources and `--roll-seconds`. Same as `--postprocess-mode offline` |
| `--postprocess-mode` | `off` (`offline` with `--postprocess`) | `off`, `offline`, or `stream`. `stream` applies the fixes over a sliding window on live runs, so each frame's output is written 3 s late. It does not support `--query` or `--vlm` |
| `--static-crowd-gate` | `off` | With `--postprocess`, drop seated spectators behind moving players: `off`, `auto` (only when a scene splits into moving players and a static crowd), or `on` (sports clips with sparse or cropped stands) |
| `--mask-fallback` | `none` | Mask model that resolves ambiguous occlusions (`[sam2]` extra): `none`, `sam2.1-tiny`, `edgetam`, `sam2.1-small`, `sam2.1-base-plus`, `sam2.1-large` |
| `--mask-budget` | No cap | Largest share of frames sent to `--mask-fallback`, from `0.01` to `1.0` (for example `0.10`) |

#### Live streams and 24/7 runs

```bash
trackflow run rtsp://camera.local/stream \
  --line "door=640,300,640,720" \
  --roll-seconds 60 --max-segments 1440 --camera-id door
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--roll-seconds` | Off | Close a segment every `N` seconds (`N ≥ 1`) and write `segments/` and `manifest.json` instead of `tracks.*` files, for cameras that run for days. Turns off `annotated.mp4` and crops unless you pass `--save-video` or `--save-crops` |
| `--max-segments` | Keep all | Keep at most `N` closed segments on disk; the oldest are deleted first |
| `--camera-id` | Output folder name | Camera name kept across restarts, written to `manifest.json` and `status.json`. Needs an RTSP/HTTP source or `--roll-seconds` |
| `--read-timeout` | `5.0` | Seconds without a frame before an RTSP/HTTP stream counts as stalled and reconnects |
| `--reconnect / --no-reconnect` | `--reconnect` | Reconnect dropped RTSP/HTTP streams with exponential backoff |

RTSP/HTTP runs and `--roll-seconds` runs also rewrite `status.json` about once a second (see [Live runs](#live-runs-statusjson-and-segments)). The [agents guide](../guides/agents.md) shows how an agent reads them.

!!! tip "Graceful Ctrl-C"
    Pressing **Ctrl-C** once during `trackflow run` (or sending SIGTERM, as `systemctl stop` and `docker stop` do) stops reading frames and still finalizes every export, `summary.json`, and `track_cards.json`. Pressing Ctrl-C a second time aborts immediately without writing outputs.

---

### `trackflow search <run_dir> "<query>"`

Search saved Track Cards in a completed run (requires a run created with `--query` or `--vlm`).

```bash
trackflow search runs/run-1 "person carrying a red backpack" --top-k 5 --pad-s 1.0 --export-prompts prompts.json
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-k, --top-k` | `10` | Maximum matching tracks to return |
| `--min-score` | `-1.0` | Minimum cosine similarity filter |
| `--export-prompts` | `None` | Write top hits as a `trackflow.prompts.v1` JSON manifest (time windows + pixel/normalized boxes for SAM 3 or VLMs) |
| `--pad-s` | `0.0` | Seconds of context added before and after each hit window in `--export-prompts` |
| `--json` | `False` | Machine-readable JSON output |

---

### `trackflow inspect [run_dir]`

Start the local web UI to scrub video frames, jump to recovery events, search Track Cards, calibrate a 4-point floorplan, or compare two runs. Defaults to the newest run under `runs/`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--compare` | `None` | Second run directory for side-by-side tracker diff |
| `--host` | `127.0.0.1` | Bind host |
| `-p, --port` | `8765` | Local HTTP port |
| `--no-browser` | `False` | Do not open a browser tab automatically |

---

### `trackflow compare <source>`

Run two trackers on the same clip and print a side-by-side summary table.

```bash
trackflow compare crowd.mp4 --trackers bytetrack,botsort --inspect
```

Flags: `--trackers` (default `bytetrack,botsort`), `-m/--model`, `-d/--device`, `--max-frames`, `-o/--output`, `--inspect`.

---

### `trackflow benchmark [video]`

Measure detector/tracker throughput on a video (or a generated synthetic crowd clip if omitted) and write Markdown + JSON reports.

Flags: `--models`, `--trackers`, `--device`, `--max-frames` (default `90`), `-o/--output`, `--split-screen`.

---

### `trackflow mcp [runs_dir]`

Start the local MCP server over stdio, so an AI agent can query the runs under `runs_dir` (default `runs`). Needs the `[mcp]` extra. The [agents guide](../guides/agents.md) lists the tools and how to connect each agent.

```bash
uvx --from "trackflow-python[mcp]" trackflow mcp /path/to/runs
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--export-dir` | `<runs_dir>/_mcp_clips` | Folder where `export_clip` writes MP4 clips |
| `--allow-raw-clips` | Off | Let `export_clip` write unblurred video from runs that were not anonymized |

---

### `trackflow multi [config.json]`

Track 2 or more calibrated cameras that see the same floor. Each camera runs its own tracker, and the views are fused into one set of tracks in floorplan meters, so a person seen by two cameras is counted once.

```bash
trackflow multi \
  --camera "a=cam_a.mp4@cam_a_homography.json" \
  --camera "b=cam_b.mp4@cam_b_homography.json" \
  --world-line "door=2.0,0.0,2.0,5.0"
```

Or describe the cameras, zones, and lines in a JSON file. Relative paths are read from the file's folder, and flags given on the command line override its values:

```json
{
  "cameras": [
    {"id": "a", "source": "cam_a.mp4", "homography": "cam_a_homography.json", "time_offset_s": 0.0},
    {"id": "b", "source": "cam_b.mp4", "homography": "cam_b_homography.json"}
  ],
  "zones": [{"name": "lobby", "polygon": [[0, 0], [5, 0], [5, 5], [0, 5]]}],
  "world_lines": [{"name": "door", "start": [2.0, 0.0], "end": [2.0, 5.0]}]
}
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--camera` | `None` | `id=source@homography.json`, repeated once per camera (instead of a config file) |
| `-m, --model` | `rtdetr-v2-r18` | Detector preset or ONNX path |
| `-t, --tracker` | `bytetrack` | Tracker run on each camera |
| `-d, --device` | `auto` | `auto`, `cpu`, `coreml`, `cuda`, or `tensorrt` |
| `--reid` | `none` | Person Re-ID used to match people across cameras: `none`, `vit-tiny`, `osnet`, `color` |
| `--vlm` | `none` | Vision-language model for natural-language track search |
| `--anonymize` | `none` | `none`, `face-blur`, `blur`, `pixelate`, or `skeleton` |
| `--world-line` | `None` | Counting line in floorplan meters, `[name=]x1,y1,x2,y2`, counted once across cameras (repeatable) |
| `--roll-seconds`, `--max-segments` | Off | Same as `trackflow run` |
| `--max-frames` | `None` | Stop after `N` synchronized frames |
| `--fps` | Source FPS | Override source frame rate |
| `-o, --output` | `runs/run-N` | Output directory |

A multi-camera run writes `world_tracks.parquet` (fused tracks in meters) and `camera_tracks.parquet` (each camera's own tracks), or segments and `manifest.json` with `--roll-seconds`, along with `summary.json`, `events.json`, `track_cards.json`, and `floorplan.png`.

---

### `trackflow models` · `trackflow info` · `trackflow version`

- `trackflow models [--json]` — Prints all built-in detectors, Re-ID models, and VLMs with sizes, pinned Hugging Face repos, and licenses.
- `trackflow info [--json]` — Prints Python/ORT versions, NVIDIA GPU or Apple Silicon P-cores, preloaded GPU libraries, available execution providers, and any recommended GPU command.
- `trackflow version` — Prints the installed package version.

## Environment variables

- `TRACKFLOW_DEFAULT_DEVICE`: Sets the default `--device` value when not passed on the command line (automatically set to `tensorrt` by the `trackflow-python-tensorrt` entrypoint).

## Output files in a run directory

Each `trackflow run` creates a clean folder (`runs/run-1`, `runs/run-2`, …):

| File | Produced when | Contents |
| :--- | :--- | :--- |
| `tracks.parquet` | `parquet` in `--export` | Snappy-compressed Arrow Parquet observations (DuckDB-ready) |
| `tracks.jsonl` | `jsonl` in `--export` | One JSON object per tracked observation |
| `tracks.csv` | `csv` in `--export` | CSV with the same 23 columns as Parquet |
| `tracks.txt` | `mot` in `--export` | 1-indexed MOTChallenge format (`frame,id,x,y,w,h,conf,-1,-1,-1`) for TrackEval |
| `report.html` | `html` in `--export` | Self-contained HTML summary report |
| `annotated.mp4` | `--save-video` (default) | Annotated video with boxes, track IDs, trails, lines, and optional anonymization |
| `summary.json` | Always | Run metadata, active provider, FPS, latency, track counts, `line_counts`, output paths. `source_ended_early` (`read_s`, `expected_s`) appears when a video file stopped decoding more than 1 s before its listed duration, so it may be cut off or damaged |
| `events.json` | Always | Structured events (`track_recovered`, `line_crossed`, etc.). A `--roll-seconds` run keeps the last 500 here and every event in `segments/events_*.jsonl`. |
| `track_cards.json` | Always | Per-track summaries, thumbnails (omitted when anonymized), and VLM embeddings (when `--vlm` or `--query` is set) |
| `crops/` | `--save-crops` (default for files and folders, never with `--anonymize`) | One raw person-crop thumbnail per track |
| `floorplan.png`, `homography.json` | `--homography` | Trajectories drawn on the floorplan, and the calibration used |
| `status.json` | RTSP/HTTP sources and `--roll-seconds` | The camera's state now, rewritten about once a second |
| `manifest.json`, `segments/` | `--roll-seconds` | Closed segments and the manifest that lists them |

## Live runs: `status.json` and segments

With `--roll-seconds`, a run writes its data in segments instead of `tracks.*` files:

```text
runs/run-3/
  status.json
  manifest.json
  segments/
    tracks_000001.parquet
    events_000001.jsonl
    id_aliases_000001.jsonl
    cards_000001.jsonl
    tracks_000002.parquet
    ...
```

- Each segment file is written once and never changed. `id_aliases` records tracks that were re-linked to an earlier ID, and `cards` holds the track cards of tracks that are no longer active.
- `manifest.json` (`trackflow.manifest.v1`) lists the closed segments and is replaced atomically after each roll, so a reader that opens only the files it lists never sees a partial file. `--max-segments` deletes the oldest files after they leave the manifest. `segment_times` gives the first and last `wall_time_utc` in each track, event and alias segment, so a reader can skip files outside a time window. `deleted_through_utc` gives, per kind of segment, the latest `wall_time_utc` that `--max-segments` has deleted. `gaps_utc` lists each stretch longer than 2 s in which a live camera delivered no frames, as the wall times of the frames before and after it. `trackflow multi` runs list these per camera in `camera_gaps_utc`, and `camera_last_frame_utc` gives the wall time of each camera's newest frame (`null` if it never sent one).
- Segment Parquet files have the same [observation columns](#observation-schema-tracksparquet-tracksjsonl-trackscsv) as `tracks.parquet`.

`status.json` (`trackflow.status.v1`) is written for RTSP/HTTP runs and `--roll-seconds` runs. It is rewritten at most once a second, right away when the camera goes on- or offline, and once more when the run ends:

| Field | Meaning |
| :--- | :--- |
| `camera_id` | `--camera-id`, or the run folder name |
| `start_wall_time_utc` | When the run started |
| `state` | `running` or `ended` |
| `end_reason` | `stopped` (Ctrl-C or SIGTERM), `source_ended`, `limit` (`--max-frames`), or `error`; `null` while running |
| `online` | `true` while connected and the newest frame is less than 2 s old |
| `last_frame_utc`, `frame_age_s` | Time of the newest frame, and its age when the file was written |
| `fps` | Frames processed per second over the last 10 s |
| `in_view` | Tracked objects in the newest frame per class, such as `{"person": 12}`; `null` when offline |
| `line_totals` | `{"door": {"in": 41, "out": 38}}`: crossings since the run started |
| `closed_through_utc` | Every row and event before this time is in a closed segment and won't change; `null` without `--roll-seconds` |
| `updated_utc` | Last rewrite. A `running` status whose `updated_utc` stops moving means the process died or hung |

## Observation schema (`tracks.parquet`, `tracks.jsonl`, `tracks.csv`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `frame_idx` | `int64` | 0-based source frame index |
| `timestamp_s` | `float64` | Seconds from video start, from the video's own frame timestamps (frame number / rate with `--fps`, for image folders and camera indexes) |
| `track_id` | `int64` | Persistent integer track identifier |
| `class_id` | `int64` | Integer detector class ID |
| `class_name` | `string` | Human-readable class label (e.g. `person`) |
| `confidence` | `float64` | Detection score (`0.0–1.0`) |
| `x1`, `y1`, `x2`, `y2` | `float64` | Bounding box corners in image pixels |
| `width`, `height` | `float64` | Bounding box dimensions in pixels |
| `age` | `int64` | Frames since track creation |
| `hits` | `int64` | Total matched detections for this track |
| `recovered` | `bool` | `true` on the frame a track re-linked after a missed-detection gap |
| `query_score` | `float64` | Cosine similarity to `--query` (or `null` when `--query` is unset) |
| `query_match` | `bool` | Whether `query_score` exceeded `--query-threshold` |
| `world_x`, `world_y` | `float64` | Floorplan coordinates in meters (populated when `--homography` is set) |
| `zone` | `string` | Active dwell zone name on the floorplan (empty when outside zones or uncalibrated) |
| `wall_time_utc` | `timestamp[us, UTC]` | When the frame was read, on RTSP/HTTP and `--roll-seconds` runs; `null` for video files, image folders, and camera indexes without `--roll-seconds` |
| `generation` | `int64` | Stream connection the frame came from: `1` for the first, `+1` after each reconnect or frame-size change; `0` when there is no stream connection |
| `observed` | `bool` | `true` when the box comes from a detection in this frame; `false` when post-processing filled it in between detections |
