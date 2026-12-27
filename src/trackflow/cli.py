"""Trackflow command-line interface."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import onnxruntime as ort
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from trackflow import __version__
from trackflow._accel import backend_name
from trackflow.benchmark import (
    LEGACY_2017_BASELINE,
    generate_synthetic_crowd_video,
    run_benchmark_suite,
)
from trackflow.detector import (
    _apple_p_cores,
    detect_nvidia_gpu,
    preload_gpu_libraries,
)
from trackflow.inspector import serve_inspector
from trackflow.lines import CountingLine
from trackflow.mask_fallback import MaskFallbackConfig
from trackflow.models import MASK_REGISTRY, MODEL_REGISTRY, REID_REGISTRY, VLM_REGISTRY
from trackflow.multicam import CameraSpec, MultiCameraPipeline
from trackflow.pipeline import TrackflowPipeline, fresh_run_dir
from trackflow.reid import export_search_prompts, search_track_cards

app = typer.Typer(
    name="trackflow",
    help="Real-time people and object tracking with ONNX detectors, ByteTrack, BoT-SORT, OC-SORT, BoostTrack or NLTrack, text search, and a local inspector.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    rich_markup_mode="rich",
)
console = Console()


@contextmanager
def _user_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, FileExistsError, FileNotFoundError, ImportError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _warn_ended_early(what: str, gap: dict[str, float]) -> None:
    console.print(
        f"[bold yellow]Warning:[/] {what} stopped at {gap['read_s']:.1f} s, but the file lists "
        f"{gap['expected_s']:.1f} s. It may be cut off or damaged; counts cover only the part read."
    )


def _default_device() -> str:
    return os.environ.get("TRACKFLOW_DEFAULT_DEVICE", "").strip() or "auto"


def app_tensorrt() -> None:
    """Entrypoint for the ``trackflow-python-tensorrt`` package (defaults --device to tensorrt)."""
    os.environ.setdefault("TRACKFLOW_DEFAULT_DEVICE", "tensorrt")
    app()


@app.command()
def run(
    source: Annotated[
        str, typer.Argument(help="Video path, image directory, RTSP/HTTP URL, or camera index.")
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model", "-m", help="Preset, ONNX repo/file, or hf:owner/repo Transformers detector."
        ),
    ] = "rtdetr-v2-r18",
    precision: Annotated[
        str, typer.Option("--precision", help="Model precision: fp32, fp16, or int8.")
    ] = "fp32",
    tracker: Annotated[
        str,
        typer.Option(
            "--tracker", "-t", help="Tracker: bytetrack, botsort, ocsort, boosttrack, or nltrack."
        ),
    ] = "bytetrack",
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            "-d",
            help="ONNX: auto, cpu, cuda, coreml, tensorrt. Transformers: auto, cpu, cuda, mps.",
        ),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=1.0, help="High-confidence tracking threshold."),
    ] = 0.45,
    classes: Annotated[
        str, typer.Option("--classes", "-c", help="Comma-separated class names, or 'all'.")
    ] = "person",
    reid: Annotated[
        str,
        typer.Option(
            "--reid",
            help="Person Re-ID model for BoT-SORT, BoostTrack, or NLTrack appearance and --reid-merge: none, vit-tiny, osnet, color.",
        ),
    ] = "none",
    vlm: Annotated[
        str | None,
        typer.Option(
            "--vlm",
            help="Vision-language model for --query and `trackflow search`: none, clip, siglip, "
            "siglip2, embeddinggemma (needs the \\[transformers] extra) (default: clip when --query "
            "is set, else none).",
        ),
    ] = None,
    reid_merge: Annotated[
        bool,
        typer.Option(
            "--reid-merge/--no-reid-merge",
            help="Give a person who leaves and comes back their earlier ID (needs --reid vit-tiny or osnet). "
            "Off by default: look-alikes are left unmerged, but mistakes are still possible.",
        ),
    ] = False,
    mask_fallback: Annotated[
        str,
        typer.Option(
            "--mask-fallback",
            help="Optional Apache-2.0 mask model for ambiguous occlusion windows (needs \\[sam2] extra): "
            "none, sam2.1-tiny, edgetam, sam2.1-small, sam2.1-base-plus, sam2.1-large.",
        ),
    ] = "none",
    mask_budget: Annotated[
        float | None,
        typer.Option(
            "--mask-budget",
            min=0.01,
            max=1.0,
            help="Optional online cap on fraction of video frames dispatched to --mask-fallback (e.g. 0.10).",
        ),
    ] = None,
    postprocess: Annotated[
        bool,
        typer.Option(
            "--postprocess/--no-postprocess",
            help="Run offline post-processing (suspect-switch splitting, global CMC/Re-ID "
            "stitching, gated gap interpolation & adaptive smoothing) on recorded videos. "
            "Off by default; leaves live stream() untouched.",
        ),
    ] = False,
    postprocess_mode: Annotated[
        str | None,
        typer.Option(
            "--postprocess-mode",
            help="Post-processing mode: off, offline, or stream (bounded-RAM sliding window for live runs).",
        ),
    ] = None,
    static_crowd_gate: Annotated[
        str,
        typer.Option(
            "--static-crowd-gate",
            help="With --postprocess, drop seated spectators behind moving players: off, auto "
            "(only when a scene splits into moving players and a static crowd), or on "
            "(sports clips with sparse or cropped stands).",
        ),
    ] = "off",
    cmc: Annotated[
        bool,
        typer.Option(
            "--cmc/--no-cmc",
            help="Enable camera motion compensation for BoT-SORT, OC-SORT, BoostTrack++, "
            "and NLTrack. Pass --no-cmc on fixed cameras to save ~5-6 ms/frame.",
        ),
    ] = True,
    query: Annotated[
        str | None,
        typer.Option(
            "--query",
            "-q",
            help='Highlight tracks matching a text description, e.g. "person in red jacket".',
        ),
    ] = None,
    query_threshold: Annotated[
        float | None,
        typer.Option(
            "--query-threshold",
            help="Cosine similarity threshold for --query matches "
            "(default: 0.27 for clip, 0.08 for siglip, 0.09 for siglip2, 0.71 for embeddinggemma).",
        ),
    ] = None,
    anonymize: Annotated[
        str,
        typer.Option(
            "--anonymize",
            help="Privacy mode: none, blur, pixelate, face-blur (top 30% of each person box), skeleton.",
        ),
    ] = "none",
    save_crops: Annotated[
        bool | None,
        typer.Option(
            "--save-crops/--no-save-crops",
            help="Save one raw person-crop thumbnail per track under crops/ (default: on for files "
            "and folders, off for --roll-seconds runs; never with --anonymize).",
        ),
    ] = None,
    homography: Annotated[
        Path | None, typer.Option("--homography", help="4-point floorplan calibration JSON file.")
    ] = None,
    line: Annotated[
        list[str] | None,
        typer.Option(
            "--line",
            help="Count tracks crossing a line in image pixels: \\[name=]x1,y1,x2,y2. "
            "Crossings to the right of the direction from the first point to the second count "
            "as in. Repeat for more lines.",
        ),
    ] = None,
    skip: Annotated[
        int, typer.Option("--skip", min=0, help="Skip N frames between detections.")
    ] = 0,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", min=1, help="Stop after N source frames.")
    ] = None,
    fps: Annotated[
        float | None,
        typer.Option("--fps", help="Override source frame rate (image sequences default to 25)."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Empty output directory. By default a fresh directory under runs/.",
        ),
    ] = None,
    save_video: Annotated[
        bool | None,
        typer.Option(
            "--save-video/--no-video",
            help="Save annotated MP4 video (defaults to off when --roll-seconds is set).",
        ),
    ] = None,
    roll_seconds: Annotated[
        float | None,
        typer.Option(
            "--roll-seconds",
            min=1.0,
            help="Roll immutable Parquet/event segments every N seconds for 24/7 live runs.",
        ),
    ] = None,
    max_segments: Annotated[
        int | None,
        typer.Option(
            "--max-segments",
            min=1,
            help="Maximum closed segments to retain on disk in rolling mode (oldest evicted).",
        ),
    ] = None,
    camera_id: Annotated[
        str | None,
        typer.Option(
            "--camera-id",
            help="Stable camera name for stream and --roll-seconds runs, kept across restarts "
            "(default: the output folder name).",
        ),
    ] = None,
    read_timeout: Annotated[
        float,
        typer.Option(
            "--read-timeout",
            min=0.5,
            help="Seconds before a stalled RTSP/HTTP stream triggers reconnect.",
        ),
    ] = 5.0,
    reconnect: Annotated[
        bool,
        typer.Option(
            "--reconnect/--no-reconnect",
            help="Auto-reconnect dropped RTSP/HTTP streams with exponential backoff.",
        ),
    ] = True,
    export: Annotated[
        str, typer.Option("--export", help="Comma-separated exports: parquet,jsonl,csv,mot,html.")
    ] = "parquet,jsonl,html",
    display: Annotated[
        bool, typer.Option("--display", help="Show live preview window if OpenCV GUI is available.")
    ] = False,
) -> None:
    """Run detection and tracking on a video, image directory, or webcam."""
    class_list = [c.strip() for c in classes.split(",") if c.strip()]
    export_list = [e.strip() for e in export.split(",") if e.strip()]

    console.print(
        f"[bold cyan]Trackflow v{__version__}[/] · model=[bold]{model}[/] ({precision}) · "
        f"tracker=[bold]{tracker}[/] · privacy=[bold]{anonymize}[/]"
        + (" · [bold green]postprocess[/]" if postprocess else "")
    )

    with _user_errors():
        lines = [CountingLine.parse(spec, f"line-{i}") for i, spec in enumerate(line or [], 1)]
        mf_cfg = (
            MaskFallbackConfig(max_frame_rate=mask_budget) if mask_budget is not None else None
        )
        pipeline = TrackflowPipeline(
            model=model,
            precision=precision,  # type: ignore[arg-type]
            tracker=tracker,
            use_cmc=cmc,
            device=device or _default_device(),
            threshold=threshold,
            classes=class_list,
            reid=reid,  # type: ignore[arg-type]
            vlm=vlm,  # type: ignore[arg-type]
            reid_merge=reid_merge,
            mask_fallback=mask_fallback,
            mask_fallback_config=mf_cfg,
            postprocess=postprocess,
            postprocess_mode=postprocess_mode,  # type: ignore[arg-type]
            static_crowd_gate=static_crowd_gate,  # type: ignore[arg-type]
            query=query,
            query_threshold=query_threshold,
            anonymize=anonymize,  # type: ignore[arg-type]
            save_crops=save_crops,
            homography=homography,
            lines=lines,
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Tracking…", total=None)

            def _on_progress(done: int, total: int, fps: float) -> None:
                if total > 0:
                    progress.update(task_id, total=total)
                progress.update(task_id, completed=done, description=f"Tracking ({fps:.1f} FPS)")

            effective_save_video = (roll_seconds is None) if save_video is None else save_video
            summary = pipeline.run(
                source,
                output_dir=output,
                skip=skip,
                fps=fps,
                max_frames=max_frames,
                save_video=effective_save_video,
                exports=export_list,
                display=display,
                progress_callback=_on_progress,
                roll_seconds=roll_seconds,
                max_segments=max_segments,
                reconnect=reconnect,
                read_timeout_s=read_timeout,
                camera_id=camera_id,
            )

    if summary.source_ended_early is not None:
        _warn_ended_early("The video", summary.source_ended_early)
    table = Table(title="Run Summary", show_header=False, box=None)
    table.add_row("Provider", f"[cyan]{summary.device}[/]")
    table.add_row(
        "Speed",
        f"[bold green]{summary.avg_fps:.1f} FPS[/] (inf {summary.avg_inference_ms:.1f} ms · trk {summary.avg_tracking_ms:.2f} ms)",
    )
    table.add_row(
        "Unique Tracks",
        f"[bold]{summary.unique_tracks}[/] (recovered: {summary.recovered_tracks}, Re-ID merges: {summary.reid_merges})",
    )
    table.add_row("Frames", f"{summary.processed_frames} processed / {summary.total_frames} read")
    if summary.mask_fallback is not None:
        mf = summary.mask_fallback
        table.add_row(
            "Mask Fallback",
            f"[bold]{mf['backend']}[/] · {mf['windows_dispatched']} win ({mf['pct_frames']:.1f}% frames) · "
            f"{mf['overrides']} fixes (swaps: {mf['swaps']}, relinks: {mf['relinks']})",
        )
    for name, counts in summary.line_counts.items():
        table.add_row(f"Line {name}", f"[bold]{counts['in']}[/] in · [bold]{counts['out']}[/] out")
    for k, v in summary.output_files.items():
        table.add_row(f"Output ({k})", f"[dim]{v}[/]")
    console.print(table)


@app.command()
def search(
    run_dir: Annotated[
        Path, typer.Argument(help="Completed Trackflow run directory (or track_cards.json).")
    ],
    query: Annotated[
        str,
        typer.Argument(help='Natural-language search query, e.g. "person wearing blue backpack".'),
    ],
    top_k: Annotated[
        int, typer.Option("--top-k", "-k", help="Maximum Track Cards to return.")
    ] = 10,
    min_score: Annotated[
        float, typer.Option("--min-score", help="Minimum cosine similarity score.")
    ] = -1.0,
    export_prompts: Annotated[
        Path | None,
        typer.Option(
            "--export-prompts",
            help="Write top hits as a JSON prompt manifest (time windows + pixel/normalized boxes for SAM 3 or VLMs).",
        ),
    ] = None,
    pad_s: Annotated[
        float,
        typer.Option(
            "--pad-s",
            min=0.0,
            help="Seconds of context to pad before/after each hit window in --export-prompts.",
        ),
    ] = 0.0,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print search results as JSON.")
    ] = False,
) -> None:
    """Search saved Track Cards in a completed run using natural language."""
    with _user_errors():
        hits = search_track_cards(run_dir, query, top_k=top_k, min_score=min_score)
        out_path: Path | None = None
        if export_prompts is not None:
            out_path = export_search_prompts(run_dir, query, hits, export_prompts, pad_s=pad_s)
    if as_json:
        payload: dict[str, Any] = {"query": query, "results": hits}
        if out_path is not None:
            payload["exported_prompts"] = str(out_path)
        typer.echo(json.dumps(payload, indent=2))
        return
    table = Table(title=f'Track Card Search: "{query}"')
    table.add_column("Track ID", style="bold cyan")
    table.add_column("Score", justify="right", style="bold green")
    table.add_column("Class")
    table.add_column("Frames")
    table.add_column("Duration", justify="right")
    table.add_column("Thumbnail", style="dim")

    for h in hits:
        table.add_row(
            f"#{h['track_id']}",
            f"{h['search_score']:.4f}",
            str(h["class_name"]),
            f"{h['first_frame']}–{h['last_frame']}",
            f"{h['duration_s']:.1f}s",
            str(h.get("thumbnail") or "-"),
        )
    console.print(table)
    if export_prompts is not None:
        console.print(f"[dim]Exported {len(hits)} prompt(s) to {out_path}[/]")


@app.command()
def inspect(
    run_dir: Annotated[
        Path | None,
        typer.Argument(help="Completed run. Defaults to the most recent run under runs/."),
    ] = None,
    compare: Annotated[
        Path | None,
        typer.Option(
            "--compare", help="Optional second run directory for side-by-side tracker diff."
        ),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Local HTTP port.")] = 8765,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not automatically open the browser.")
    ] = False,
) -> None:
    """Open the local web inspector for a completed run (timeline, track cards, floorplan, compare)."""
    if run_dir is None:
        latest = max(
            Path("runs").glob("*/summary.json"), key=lambda p: p.stat().st_mtime_ns, default=None
        )
        if latest is None:
            raise typer.BadParameter("No completed runs under runs/. Supply a run directory.")
        run_dir = latest.parent
    console.print(
        f"[bold green]Trackflow Inspector[/] running at [link=http://{host}:{port}]http://{host}:{port}[/]"
    )
    if compare is not None:
        console.print(f"Comparing [cyan]{run_dir}[/] vs [magenta]{compare}[/]")
    console.print("Press Ctrl+C to stop.")
    serve_inspector(
        run_dir,
        compare_dir=compare,
        host=host,
        port=port,
        open_browser=not no_browser,
    )


@app.command()
def compare(
    source: Annotated[str, typer.Argument(help="Video path to compare trackers on.")],
    trackers: Annotated[
        str,
        typer.Option("--trackers", help="Two comma-separated trackers, e.g. bytetrack,botsort."),
    ] = "bytetrack,botsort",
    model: Annotated[str, typer.Option("--model", "-m", help="Detector preset.")] = "rtdetr-v2-r18",
    device: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Device: auto, cpu, coreml, cuda, tensorrt."),
    ] = None,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", help="Limit frames for quick comparison.")
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Parent directory for both runs. By default a fresh directory under runs/.",
        ),
    ] = None,
    open_inspector: Annotated[
        bool, typer.Option("--inspect", help="Open the local inspector after comparing.")
    ] = False,
) -> None:
    """Run two trackers on the same video and compare FPS, track counts, and recoveries."""
    names = [t.strip() for t in trackers.split(",") if t.strip()]
    if len(names) < 2:
        raise typer.BadParameter(
            "Provide at least two comma-separated trackers (e.g. bytetrack,botsort)."
        )

    runs: list[tuple[str, Path, object]] = []
    resolved_device = device or _default_device()
    with _user_errors():
        parent = output if output is not None else fresh_run_dir("compare")
        for tname in names[:2]:
            sub = parent / tname
            pipe = TrackflowPipeline(model=model, tracker=tname, device=resolved_device)
            summary = pipe.run(source, output_dir=sub, max_frames=max_frames, save_video=False)
            runs.append((tname, sub, summary))

    table = Table(title=f"Tracker Comparison ({model})")
    table.add_column("Metric", style="bold")
    for tname, _, _ in runs:
        table.add_column(tname, justify="right")

    s0, s1 = runs[0][2], runs[1][2]
    table.add_row("Avg FPS", f"{s0.avg_fps:.1f}", f"{s1.avg_fps:.1f}")  # type: ignore[attr-defined]
    table.add_row("Unique Tracks", str(s0.unique_tracks), str(s1.unique_tracks))  # type: ignore[attr-defined]
    table.add_row("Track Recoveries", str(s0.recovered_tracks), str(s1.recovered_tracks))  # type: ignore[attr-defined]
    table.add_row(
        "Observations", str(s0.total_track_observations), str(s1.total_track_observations)
    )  # type: ignore[attr-defined]
    console.print(table)

    if open_inspector:
        serve_inspector(runs[0][1], compare_dir=runs[1][1])


@app.command()
def benchmark(
    video: Annotated[
        Path | None,
        typer.Argument(help="Optional video file (generates synthetic crowd video if omitted)."),
    ] = None,
    models: Annotated[
        str, typer.Option("--models", help="Comma-separated models to benchmark.")
    ] = "rtdetr-v2-r18",
    trackers: Annotated[
        str, typer.Option("--trackers", help="Comma-separated trackers to benchmark.")
    ] = "bytetrack,botsort",
    device: Annotated[
        str | None, typer.Option("--device", help="Device: auto, coreml, cuda, tensorrt, cpu.")
    ] = None,
    max_frames: Annotated[int, typer.Option("--max-frames", help="Max frames per run.")] = 90,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Benchmark output directory. By default a fresh directory under runs/.",
        ),
    ] = None,
    split_screen: Annotated[
        bool, typer.Option("--split-screen", help="Generate a 2017 vs. 2026 split-screen MP4.")
    ] = False,
) -> None:
    """Benchmark detector and tracker combinations on a video."""
    with _user_errors():
        output = output if output is not None else fresh_run_dir("benchmark")
        output.mkdir(parents=True, exist_ok=True)
        target_video = (
            video
            if video is not None
            else generate_synthetic_crowd_video(output / "synthetic_crowd.mp4")
        )

        res = run_benchmark_suite(
            target_video,
            output_dir=output,
            models=[m.strip() for m in models.split(",") if m.strip()],
            trackers=[t.strip() for t in trackers.split(",") if t.strip()],
            device=device or _default_device(),
            max_frames=max_frames,
            split_screen=split_screen,
        )

    table = Table(title="2017 vs. 2026 Benchmark Results")
    table.add_column("Config")
    table.add_column("Provider")
    table.add_column("Avg FPS", justify="right", style="bold green")
    table.add_column("Inf (ms)", justify="right")
    table.add_column("Tracks", justify="right")

    table.add_row(
        f"[dim]2017 {LEGACY_2017_BASELINE['detector']} + DeepSORT[/]",
        f"[dim]{LEGACY_2017_BASELINE['hardware']}[/]",
        f"[dim]{LEGACY_2017_BASELINE['avg_fps']:.1f}[/]",
        "[dim]—[/]",
        "[dim]—[/]",
    )
    for row in res["results"]:
        table.add_row(
            f"{row['model']} + {row['tracker']}",
            row["device"],
            f"{row['avg_fps']:.1f}",
            f"{row['avg_inference_ms']:.1f}",
            str(row["unique_tracks"]),
        )
    console.print(table)
    console.print(f"Markdown report written to [cyan]{res['report_md']}[/]")


@app.command()
def models(
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the model catalog as JSON.")
    ] = False,
) -> None:
    """List built-in detectors, person Re-ID, vision-language, and mask fallback models."""
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "detectors": [
                        {**asdict(s), "precisions": s.precisions} for s in MODEL_REGISTRY.values()
                    ],
                    "reid": [asdict(s) for s in REID_REGISTRY.values()],
                    "vlm": [asdict(s) for s in VLM_REGISTRY.values()],
                    "mask_fallback": [asdict(s) for s in MASK_REGISTRY.values()],
                },
                indent=2,
            )
        )
        return
    det_table = Table(title="Object Detectors")
    det_table.add_column("Preset", style="bold cyan")
    det_table.add_column("Architecture")
    det_table.add_column("Runtime")
    det_table.add_column("Size", justify="right")
    det_table.add_column("License", style="green")
    det_table.add_column("Hugging Face Repo", style="dim")

    for spec in MODEL_REGISTRY.values():
        det_table.add_row(
            spec.name,
            spec.architecture,
            spec.backend,
            f"{spec.approx_size_mb:.1f} MB",
            spec.license,
            spec.repo_id,
        )
    console.print(det_table)

    reid_table = Table(
        title="Person Re-ID Models (--reid: BoT-SORT/BoostTrack appearance, --reid-merge)"
    )
    reid_table.add_column("Backend", style="bold magenta")
    reid_table.add_column("Size", justify="right")
    reid_table.add_column("License", style="green")
    reid_table.add_column("Hugging Face Repo", style="dim")
    for rspec in REID_REGISTRY.values():
        reid_table.add_row(
            rspec.name, f"{rspec.approx_size_mb:.1f} MB", rspec.license, rspec.repo_id
        )
    reid_table.add_row("color", "0 MB", "-", "built-in HSV histogram (weak, no download)")
    console.print(reid_table)

    vlm_table = Table(title="Vision-Language Models (--vlm: --query scoring & `trackflow search`)")
    vlm_table.add_column("Backend", style="bold magenta")
    vlm_table.add_column("Download", justify="right")
    vlm_table.add_column("License", style="green")
    vlm_table.add_column("Hugging Face Repo", style="dim")
    for vspec in VLM_REGISTRY.values():
        vlm_table.add_row(
            vspec.name, f"{vspec.approx_size_mb:.0f} MB", vspec.license, vspec.repo_id
        )
    console.print(vlm_table)

    mask_table = Table(
        title="Selective Mask Fallback Models (--mask-fallback, optional \\[sam2] extra)"
    )
    mask_table.add_column("Preset", style="bold cyan")
    mask_table.add_column("Architecture")
    mask_table.add_column("Download", justify="right")
    mask_table.add_column("License", style="green")
    mask_table.add_column("Hugging Face Repo", style="dim")
    for mspec in MASK_REGISTRY.values():
        mask_table.add_row(
            mspec.name,
            mspec.architecture,
            f"{mspec.approx_size_mb:.0f} MB",
            mspec.license,
            mspec.repo_id,
        )
    console.print(mask_table)


@app.command()
def info(
    as_json: Annotated[
        bool, typer.Option("--json", help="Print environment details as JSON.")
    ] = False,
) -> None:
    """Display system environment, Python version, and ONNX Runtime acceleration providers."""
    providers = ort.get_available_providers()
    trt_libs = list(preload_gpu_libraries())
    nvidia_gpu = detect_nvidia_gpu()
    apple_p_cores = _apple_p_cores()
    recommended_command: str | None = None
    if nvidia_gpu and "CUDAExecutionProvider" not in providers:
        recommended_command = (
            "uvx trackflow-python-cuda run <video>  # or uvx trackflow-python-tensorrt run <video>"
        )
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "version": __version__,
                    "native_backend": backend_name(),
                    "python": platform.python_version(),
                    "platform": f"{platform.system()} {platform.machine()}",
                    "onnxruntime": ort.__version__,
                    "available_providers": providers,
                    "nvidia_gpu": nvidia_gpu,
                    "apple_p_cores": apple_p_cores,
                    "tensorrt_libs": trt_libs,
                    "default_device": _default_device(),
                    "recommended_command": recommended_command,
                },
                indent=2,
            )
        )
        return
    table = Table(title="Trackflow Environment Info", show_header=False)
    table.add_row("Trackflow Version", f"[bold cyan]{__version__}[/]")
    table.add_row("Native Backend", f"[bold green]{backend_name()}[/]")
    table.add_row("Python", platform.python_version())
    table.add_row("Platform", f"{platform.system()} {platform.machine()}")
    if apple_p_cores is not None:
        table.add_row("Apple Silicon P-cores", str(apple_p_cores))
    if nvidia_gpu is not None:
        table.add_row("NVIDIA GPU", nvidia_gpu)
    table.add_row("ONNX Runtime", ort.__version__)
    table.add_row("Available EPs", ", ".join(providers))
    if trt_libs:
        table.add_row("TensorRT Libs", ", ".join(trt_libs))
    if recommended_command is not None:
        table.add_row("GPU Acceleration", f"[bold yellow]{recommended_command}[/]")
    console.print(table)


def _parse_camera_spec(spec: str) -> CameraSpec:
    """Parse ``id=source@homography.json`` (use ``@`` before the homography path)."""
    cam_id, sep_eq, rest = spec.partition("=")
    source, sep_at, hom_path = rest.rpartition("@")
    if not sep_eq or not sep_at or not cam_id.strip() or not source.strip() or not hom_path.strip():
        raise ValueError(
            f"--camera {spec!r} must follow 'id=source@homography.json' "
            "(e.g. cam0=cam0.mp4@cam0_homography.json)."
        )
    return CameraSpec(id=cam_id.strip(), source=source.strip(), homography=hom_path.strip())


@app.command()
def multi(
    config: Annotated[
        Path | None,
        typer.Argument(help="Optional multi-camera JSON config file."),
    ] = None,
    camera: Annotated[
        list[str] | None,
        typer.Option(
            "--camera",
            help="Camera spec 'id=source@homography.json'. Repeat for each calibrated view.",
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Detector preset or ONNX path.")
    ] = None,
    tracker: Annotated[
        str | None, typer.Option("--tracker", "-t", help="Per-camera 2D tracker.")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", "-d", help="Device: auto, cpu, coreml, cuda, tensorrt.")
    ] = None,
    reid: Annotated[
        str | None, typer.Option("--reid", help="Cross-camera person Re-ID: none, vit-tiny, osnet, color.")
    ] = None,
    vlm: Annotated[
        str | None, typer.Option("--vlm", help="Optional VLM for natural-language track search.")
    ] = None,
    anonymize: Annotated[
        str | None, typer.Option("--anonymize", help="Privacy mode: none, blur, pixelate, face-blur, skeleton.")
    ] = None,
    world_line: Annotated[
        list[str] | None,
        typer.Option(
            "--world-line",
            help="Deduplicated counting line in floorplan meters: \\[name=]x1,y1,x2,y2.",
        ),
    ] = None,
    roll_seconds: Annotated[
        float | None,
        typer.Option("--roll-seconds", min=1.0, help="Roll atomic Parquet segments every N seconds."),
    ] = None,
    max_segments: Annotated[
        int | None, typer.Option("--max-segments", min=1, help="Max closed rolling segments on disk.")
    ] = None,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", min=1, help="Stop after N synchronized ticks.")
    ] = None,
    fps: Annotated[
        float | None, typer.Option("--fps", help="Override source frame rate.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output directory (fresh runs/ subdir by default).")
    ] = None,
) -> None:
    """Fuse 2+ calibrated cameras into shared floorplan coordinates with world-space tracking."""
    with _user_errors():
        parsed_lines = [
            CountingLine.parse(spec, f"world-line-{i}")
            for i, spec in enumerate(world_line or [], 1)
        ]
        if config is not None:
            overrides: dict[str, Any] = {
                "model": model,
                "tracker": tracker,
                "device": device or _default_device(),
                "reid": reid,
                "vlm": vlm,
                "anonymize": anonymize,
            }
            if parsed_lines:
                overrides["world_lines"] = parsed_lines
            pipe = MultiCameraPipeline.from_config(config, **overrides)
        elif camera:
            cam_specs = [_parse_camera_spec(c) for c in camera]
            pipe = MultiCameraPipeline(
                cam_specs,
                model=model or "rtdetr-v2-r18",
                tracker=tracker or "bytetrack",
                device=device or _default_device(),
                reid=(reid or "none"),  # type: ignore[arg-type]
                vlm=vlm,  # type: ignore[arg-type]
                anonymize=(anonymize or "none"),  # type: ignore[arg-type]
                world_lines=parsed_lines,
            )
        else:
            raise ValueError("Provide a multi-camera config.json argument or repeat --camera id=src@hom.json.")

        summary = pipe.run(
            output_dir=output,
            max_frames=max_frames,
            fps=fps,
            roll_seconds=roll_seconds,
            max_segments=max_segments,
        )

    for cam_id, gap in summary.sources_ended_early.items():
        _warn_ended_early(f"Camera {cam_id}'s video", gap)
    table = Table(title="Multi-Camera Run Summary", show_header=False, box=None)
    table.add_row("Cameras", ", ".join(summary.cameras))
    table.add_row("Fusion Backend", f"[bold green]{summary.fusion_backend}[/]")
    table.add_row("Ticks", str(summary.ticks))
    table.add_row("Unique Global Tracks", f"[bold]{summary.unique_global_tracks}[/]")
    for name, counts in summary.world_line_counts.items():
        table.add_row(f"World Line {name}", f"[bold]{counts['in']}[/] in · [bold]{counts['out']}[/] out")
    for k, v in summary.output_files.items():
        table.add_row(f"Output ({k})", f"[dim]{v}[/]")
    console.print(table)


@app.command()
def mcp(
    runs_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing completed or live Trackflow runs."),
    ] = Path("runs"),
    export_dir: Annotated[
        Path | None,
        typer.Option(
            "--export-dir",
            help="Directory where `export_clip` writes anonymized MP4 clips (default: <runs_dir>/_mcp_clips).",
        ),
    ] = None,
    allow_raw_clips: Annotated[
        bool,
        typer.Option(
            "--allow-raw-clips",
            help="Allow `export_clip(anonymize='none')` on non-anonymized runs (off by default).",
        ),
    ] = False,
) -> None:
    """Start the local Trackflow MCP stdio server (needs the optional \\[mcp] extra)."""
    with _user_errors():
        from trackflow.mcp_server import serve_mcp

        serve_mcp(runs_dir, export_dir=export_dir, allow_raw_clips=allow_raw_clips)


@app.command()
def version() -> None:
    """Print the Trackflow version."""
    console.print(__version__)
