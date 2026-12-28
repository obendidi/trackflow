"""Trackflow MCP server exposing spatial Parquet/DuckDB analytics, VLM search & privacy-safe clips.

Requires the optional ``[mcp]`` extra (``duckdb>=1.3`` and ``mcp>=1.8``). Install with::

    uv pip install 'trackflow-python[mcp]'
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from trackflow.inspector import _resolve_frame_source
from trackflow.privacy import AnonymizeMode, PrivacyAnonymizer
from trackflow.reid import VlmEmbedder, search_track_cards
from trackflow.sinks import PARQUET_SCHEMA, TRACK_COLUMN_DOCS
from trackflow.tracker import create_tracker
from trackflow.types import Detection, Track

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_READONLY_SQL_START_RE = re.compile(
    r"^\s*(?:SELECT|WITH|EXPLAIN|DESCRIBE|SHOW|SUMMARIZE)\b", re.IGNORECASE
)
_MAX_SQL_LIMIT = 2000
# A running status.json not rewritten for this long means its process died or hung.
_STALE_STATUS_S = 5.0
# One line per column of the MCP views; tracks columns come from TRACK_COLUMN_DOCS.
_VIEW_COLUMN_DOCS: dict[str, dict[str, str]] = {
    "*": {
        "run_id": "Run folder the row comes from",
        "camera_id": "Camera the run recorded (--camera-id); null for runs without one",
    },
    "events": {
        "type": "Event type, such as line_crossed, track_started or stream_disconnected",
        "line": "Counting line name, for line_crossed",
        "direction": "in or out, for line_crossed",
        "track_id": "Track the event is about, if any",
        "wall_time_utc": "When the frame that produced the event was read (UTC); null for "
        "recorded files",
        "payload_json": "The full event as JSON",
    },
    "track_cards": {
        "first_frame": "First frame of the track",
        "last_frame": "Last frame of the track",
        "first_timestamp_s": "First appearance, seconds from the start of the run",
        "last_timestamp_s": "Last appearance, seconds from the start of the run",
        "duration_s": "Seconds between first and last appearance",
        "frame_count": "Frames the track appears in",
        "best_confidence": "Highest detection score of the track",
        "thumbnail": "Path of the track's crop thumbnail; null on anonymized runs",
        "zones_visited": "Floorplan zones the track entered, as a JSON list",
        "dwell_seconds_json": "Seconds spent in each zone, as a JSON object",
    },
    "id_aliases": {
        "raw_track_id": "Track ID as first assigned",
        "canonical_track_id": "Earlier track ID it was merged into by Re-ID",
        "valid_from_frame": "First frame the merge applies to",
        "similarity": "Re-ID similarity that justified the merge",
    },
    "tracks_canonical": {
        "track_id": "Track ID after Re-ID merges (id_aliases)",
        "raw_track_id": "Track ID as first assigned",
    },
    "world_tracks": {
        "tick_idx": "Synchronized multi-camera step",
        "global_track_id": "Track ID shared across cameras",
        "world_vx": "Floorplan x velocity in m/s",
        "world_vy": "Floorplan y velocity in m/s",
        "num_cameras": "Cameras that saw the track at this step",
        "camera_ids": "Those cameras, comma-separated",
    },
    "camera_tracks": {
        "camera_id": "Camera of a multi-camera run",
        "local_track_id": "Track ID within that camera",
        "global_track_id": "Track ID shared across cameras",
    },
}
_SCHEMA_NOTES = [
    "A track is (run_id, track_id): track IDs restart in every run.",
    "wall_time_utc is null for recorded files; use timestamp_s (seconds from the start of the run).",
    "observed is false on rows post-processing filled in between detections. Count observed rows "
    "for 'visible at that moment', all rows for 'present'.",
    "On a live run, rows and events before closed_through_utc are final.",
    "tracks_canonical applies Re-ID merges from id_aliases; tracks keeps the original IDs.",
    "Camera queries (camera_id + a UTC window) read the camera's --roll-seconds runs, cut to the "
    "window.",
    "coverage lists the times recorded and still kept, within the UTC window if one is given. "
    "Outside it the camera sent no frames or --max-segments deleted the data, so counts are "
    "unknown, not zero. A run_id query without coverage reads a run that can't report it.",
    "For a multi-camera run, coverage lists the times every camera was recording, and "
    "coverage_by_camera lists each camera's own. Where only some cameras were recording, counts "
    "may miss people that only the others could see.",
]


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _parse_window_utc(value: str, name: str) -> datetime:
    """An ISO 8601 window bound; a time without an offset is read as UTC."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO 8601 time such as 2026-12-05T08:00:00Z.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_z(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _sql_str(value: str | None) -> str:
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


def _sql_ts(value: datetime) -> str:
    return f"TIMESTAMPTZ '{value.astimezone(timezone.utc).isoformat()}'"


def _overlaps(span: list[str] | None, window: tuple[datetime, datetime] | None) -> bool:
    """Whether a segment's ``[first, last]`` wall time can hold rows in ``[start, end)``."""
    if window is None or not span:
        return True
    first, last = _parse_utc(span[0]), _parse_utc(span[1])
    return first is None or last is None or (last >= window[0] and first < window[1])


def _retained_from(manifest: dict[str, Any], kinds: tuple[str, ...], start: datetime) -> datetime:
    """When a run's remaining data of all ``kinds`` begins: ``start``, or after what was deleted."""
    begins = [start]
    deleted = manifest.get("deleted_through_utc")
    for kind in kinds:
        if deleted is not None:
            through = _parse_utc(deleted.get(kind))
            if through is not None:
                # Part of the frame at ``through`` may have been in the deleted segment.
                begins.append(through + timedelta(microseconds=1))
            continue
        # Trackflow 0.10.0 did not record deletions. A first file numbered above 1 may mean older
        # ones were deleted, so claim nothing before it.
        paths = manifest.get("segments", {}).get(kind) or []
        if paths and int(Path(paths[0]).stem.rpartition("_")[2]) > 1:
            span = manifest.get("segment_times", {}).get(paths[0])
            first = _parse_utc(span[0]) if span else None
            if first is not None:
                begins.append(first)
    return max(begins)


def _covered_spans(
    manifest: dict[str, Any],
    kinds: tuple[str, ...],
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[tuple[datetime, datetime]]:
    """Times within ``[start, end]`` that a ``--roll-seconds`` run recorded and still has."""
    first = _parse_utc(manifest.get("start_wall_time_utc"))
    last = _parse_utc(manifest.get("closed_through_utc"))
    if first is None or last is None:
        return []
    lo = _retained_from(manifest, kinds, first)
    lo, last = max(lo, start or lo), min(last, end or last)
    spans: list[tuple[datetime, datetime]] = []
    for gap in manifest.get("gaps_utc", []):
        gap_start, gap_end = _parse_utc(gap[0]), _parse_utc(gap[1])
        assert gap_start is not None and gap_end is not None
        spans.append((lo, min(gap_start, last)))
        lo = max(lo, gap_end)
    spans.append((lo, last))
    return [(a, b) for a, b in spans if a < b]


def _camera_coverage(
    run_dir: Path,
    manifest: dict[str, Any],
    kinds: tuple[str, ...],
    start: datetime | None,
    end: datetime | None,
) -> dict[str, list[tuple[datetime, datetime]]]:
    """Per camera of a multi-camera ``--roll-seconds`` run, what :func:`_covered_spans` returns."""
    kinds = tuple("world_tracks" if kind == "tracks" else kind for kind in kinds)
    deleted = dict(manifest["deleted_through_utc"])
    closed = [manifest["closed_through_utc"]]
    if "camera_tracks" in kinds:
        # These segments roll on their own, with their own manifest.
        path = run_dir / "camera_segments" / "manifest.json"
        cam_manifest = json.loads(path.read_text(encoding="utf-8"))
        deleted.update(cam_manifest["deleted_through_utc"])
        closed.append(cam_manifest["closed_through_utc"])
    out: dict[str, list[tuple[datetime, datetime]]] = {}
    for camera_id, last_frame in manifest["camera_last_frame_utc"].items():
        # A camera that is offline now, or never connected, is covered up to its last frame.
        ends = [_parse_utc(t) for t in (*closed, last_frame)]
        known = [t for t in ends if t is not None]
        view = {
            **manifest,
            "deleted_through_utc": deleted,
            "closed_through_utc": _iso_z(min(known)) if len(known) == len(ends) else None,
            "gaps_utc": manifest["camera_gaps_utc"][camera_id],
        }
        out[camera_id] = _covered_spans(view, kinds, start, end)
    return out


def _intersect_spans(
    cameras: list[list[tuple[datetime, datetime]]],
) -> list[tuple[datetime, datetime]]:
    """Times that lie in a span of every camera."""
    common = cameras[0]
    for spans in cameras[1:]:
        pairs = [(max(a, c), min(b, d)) for a, b in common for c, d in spans]
        common = [(lo, hi) for lo, hi in pairs if lo < hi]
    return common


def _merge_spans(spans: list[tuple[datetime, datetime]]) -> list[list[str]]:
    """Join overlapping spans into sorted ``[first, last]`` ISO pairs."""
    merged: list[list[datetime]] = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [[_iso_z(lo), _iso_z(hi)] for lo, hi in merged]


def _segment_paths(
    run_dir: Path,
    manifest: dict[str, Any] | None,
    kind: str,
    window: tuple[datetime, datetime] | None,
) -> list[Path]:
    """A run's ``kind`` segment files (``tracks`` or ``events``) that can hold rows in ``window``.

    The manifest lists the closed segments; without one, every segment file on disk is read.
    """
    if manifest is not None and kind in manifest.get("segments", {}):
        times = manifest.get("segment_times", {})
        return [
            run_dir / rel
            for rel in manifest["segments"][kind]
            if _overlaps(times.get(rel), window)
        ]
    suffix = "parquet" if kind == "tracks" else "jsonl"
    return sorted((run_dir / "segments").glob(f"{kind}_*.{suffix}"))


@dataclass(frozen=True)
class _RunRef:
    run_id: str
    run_dir: Path
    camera_id: str | None
    # Camera queries read a run only up to its closed_through_utc: a closed segment can end
    # with part of a later frame, whose other rows were never written.
    until: datetime | None = None


@dataclass(frozen=True)
class _Scope:
    """What a query reads: one run, or the runs of one camera within ``[start, end)``."""

    runs: list[_RunRef]
    camera_id: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    # Parts of the window that some run recorded and still has, as [first, last] ISO pairs.
    # ``None`` for a single run without a watermark: one file holds all of it, or it can't tell.
    coverage: list[list[str]] | None = field(default_factory=list)
    # For a multi-camera run, whose ``coverage`` is when every camera was recording.
    coverage_by_camera: dict[str, list[list[str]]] | None = None
    closed_through_utc: str | None = None

    def describe(self) -> dict[str, Any]:
        if self.camera_id is None:
            run: dict[str, Any] = {"run_id": self.runs[0].run_id}
            if self.coverage is not None:
                run["coverage"] = self.coverage
            if self.coverage_by_camera is not None:
                run["coverage_by_camera"] = self.coverage_by_camera
            return run
        return {
            "camera_id": self.camera_id,
            "min_wall_time_utc": _iso_z(self.start) if self.start else None,
            "max_wall_time_utc": _iso_z(self.end) if self.end else None,
            "runs": [r.run_id for r in self.runs],
            "coverage": self.coverage,
            "closed_through_utc": self.closed_through_utc,
        }


def _anonymize_satisfies(existing: str, requested: str) -> bool:
    """Return True iff recorded ``existing`` masking is at least as strong as ``requested``."""
    if requested == "none":
        return True
    if existing == requested:
        return True
    if existing == "skeleton":
        # Stick figures on a blank canvas contain zero original video pixels.
        return True
    # Full-person masking covers the head/face region.
    return existing in ("blur", "pixelate") and requested == "face-blur"


def _require_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "Trackflow MCP analytics requires DuckDB. Install with: "
            "uv pip install 'trackflow-python[mcp]'"
        ) from exc
    return duckdb


def _require_fastmcp() -> Any:
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP
    except ImportError as exc:
        raise ImportError(
            "Trackflow MCP server requires the `mcp` package. Install with: "
            "uv pip install 'trackflow-python[mcp]'"
        ) from exc


def _json_safe(val: Any) -> Any:
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if hasattr(val, "item") and callable(val.item):
        return val.item()
    return val


def _load_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TrackflowQueryService:
    """Sandboxed read-only spatial query, search, and privacy-enforced clip export engine."""

    def __init__(
        self,
        runs_dir: str | Path,
        *,
        export_dir: str | Path | None = None,
        allow_raw_clips: bool = False,
        memory_limit: str = "256MB",
        threads: int = 2,
        default_timeout_s: float = 5.0,
    ) -> None:
        self.runs_dir = Path(runs_dir).resolve()
        if not self.runs_dir.is_dir():
            raise FileNotFoundError(f"Runs directory does not exist: {self.runs_dir}")
        self.export_dir = (
            Path(export_dir).resolve()
            if export_dir is not None
            else (self.runs_dir / "_mcp_clips").resolve()
        )
        self.allow_raw_clips = bool(allow_raw_clips)
        self.memory_limit = memory_limit
        self.threads = max(1, int(threads))
        self.default_timeout_s = float(default_timeout_s)
        self._clip_detector: Any = None

    def _resolve_run_dir(self, run_id: str) -> Path:
        if not run_id or run_id.startswith("/") or ".." in Path(run_id).parts:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        if run_id == ".":
            candidate = self.runs_dir
        else:
            candidate = (self.runs_dir / run_id).resolve()
            if not candidate.is_relative_to(self.runs_dir):
                raise PermissionError(f"Run path escapes runs_dir: {run_id!r}")
        if not candidate.is_dir():
            raise FileNotFoundError(f"Run not found: {run_id!r}")
        if not ((candidate / "summary.json").is_file() or (candidate / "manifest.json").is_file()):
            raise FileNotFoundError(f"Directory {run_id!r} has neither summary.json nor manifest.json.")
        return candidate

    def _read_run_meta(self, run_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
        summary_path = run_dir / "summary.json"
        manifest_path = run_dir / "manifest.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file()
            else {}
        )
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else None
        )
        return summary, manifest

    def _rel(self, run_dir: Path) -> str:
        return "." if run_dir == self.runs_dir else run_dir.relative_to(self.runs_dir).as_posix()

    def _run_camera_id(self, run_dir: Path, manifest: dict[str, Any] | None) -> str | None:
        """The run's camera: from ``manifest.json``, or ``status.json`` for runs without one."""
        camera_id = (manifest or {}).get("camera_id")
        if camera_id is None and (run_dir / "status.json").is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                camera_id = json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get(
                    "camera_id"
                )
        return camera_id

    def _camera_runs(self, camera_id: str) -> list[tuple[Path, dict[str, Any]]]:
        """``--roll-seconds`` runs recorded under ``camera_id``, with their manifests."""
        runs: list[tuple[Path, dict[str, Any]]] = []
        for manifest_path in sorted(self.runs_dir.rglob("manifest.json")):
            run_dir = manifest_path.parent.resolve()
            if (
                not run_dir.is_relative_to(self.runs_dir)
                or run_dir.is_relative_to(self.export_dir)
                or run_dir.name == "camera_segments"
            ):
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue  # removed between listing and reading
            if manifest.get("camera_id") == camera_id and manifest.get("mode", "single") == "single":
                runs.append((run_dir, manifest))
        if not runs:
            raise FileNotFoundError(f"No --roll-seconds run has camera_id {camera_id!r}.")
        return runs

    def _scope(
        self,
        run_id: str | None,
        camera_id: str | None,
        min_wall_time_utc: str | None,
        max_wall_time_utc: str | None,
        *,
        kinds: tuple[str, ...] = ("tracks", "events", "camera_tracks"),
    ) -> _Scope:
        """Resolve a query to one run, or to the ``--roll-seconds`` runs of a camera in a window.

        ``kinds`` are the segments the query reads. ``coverage`` leaves out times for which
        ``--max-segments`` has deleted any of them. In a multi-camera run, "tracks" means its
        ``world_tracks``.
        """
        if (run_id is None) == (camera_id is None):
            raise ValueError("Pass either run_id or camera_id.")
        if run_id is not None:
            run_dir = self._resolve_run_dir(run_id)
            _, manifest = self._read_run_meta(run_dir)
            coverage: list[list[str]] | None = None
            by_camera: dict[str, list[list[str]]] | None = None
            multi = manifest is not None and manifest.get("mode", "single") != "single"
            # Trackflow 0.8.0, and 0.10.1 for multi-camera runs, did not record what this needs.
            needs = "camera_last_frame_utc" if multi else "closed_through_utc"
            if manifest is not None and needs in manifest:
                bounds: list[datetime | None] = [None, None]
                for i, bound in enumerate((min_wall_time_utc, max_wall_time_utc)):
                    # DuckDB reads these bounds and accepts more formats; then don't cut coverage.
                    if bound is not None:
                        with contextlib.suppress(ValueError):
                            bounds[i] = _parse_window_utc(bound, "")
                if multi:
                    spans_by_camera = _camera_coverage(run_dir, manifest, kinds, *bounds)
                    by_camera = {cid: _merge_spans(s) for cid, s in spans_by_camera.items()}
                    coverage = _merge_spans(_intersect_spans(list(spans_by_camera.values())))
                else:
                    coverage = _merge_spans(_covered_spans(manifest, kinds, *bounds))
            return _Scope(
                [_RunRef(run_id, run_dir, self._run_camera_id(run_dir, manifest))],
                coverage=coverage,
                coverage_by_camera=by_camera,
            )
        assert camera_id is not None
        if min_wall_time_utc is None:
            raise ValueError("A camera_id query needs min_wall_time_utc, the start of its UTC window.")
        start = _parse_window_utc(min_wall_time_utc, "min_wall_time_utc")
        end = (
            datetime.now(timezone.utc)
            if max_wall_time_utc is None
            else _parse_window_utc(max_wall_time_utc, "max_wall_time_utc")
        )
        if end <= start:
            raise ValueError("max_wall_time_utc must be after min_wall_time_utc.")

        matched: list[tuple[datetime, datetime, _RunRef, str]] = []
        spans: list[tuple[datetime, datetime]] = []
        for run_dir, manifest in self._camera_runs(camera_id):
            # A run holds final data from its start up to its closed_through_utc watermark.
            first = _parse_utc(manifest.get("start_wall_time_utc"))
            last = _parse_utc(manifest.get("closed_through_utc"))
            if first is None or last is None or last < start or first >= end:
                continue
            ref = _RunRef(self._rel(run_dir), run_dir, camera_id, until=last)
            matched.append((first, last, ref, str(manifest["closed_through_utc"])))
            spans.extend(_covered_spans(manifest, kinds, start, end))
        matched.sort(key=lambda m: m[0])
        return _Scope(
            [m[2] for m in matched],
            camera_id=camera_id,
            start=start,
            end=end,
            coverage=_merge_spans(spans),
            closed_through_utc=matched[-1][3] if matched else None,
        )

    def list_runs(self) -> list[dict[str, Any]]:
        """List all completed and live rolling runs inside ``self.runs_dir``."""
        candidates: set[Path] = set()
        if (self.runs_dir / "summary.json").is_file() or (self.runs_dir / "manifest.json").is_file():
            candidates.add(self.runs_dir)
        for marker in ("summary.json", "manifest.json"):
            for p in self.runs_dir.rglob(marker):
                parent = p.parent.resolve()
                if parent.is_relative_to(self.runs_dir) and parent.name != "camera_segments":
                    candidates.add(parent)

        runs: list[dict[str, Any]] = []
        for rdir in sorted(candidates):
            summary, manifest = self._read_run_meta(rdir)
            rel = "." if rdir == self.runs_dir else rdir.relative_to(self.runs_dir).as_posix()
            mode = (
                summary.get("mode")
                or (manifest or {}).get("mode")
                or ("multi" if (rdir / "world_tracks.parquet").is_file() else "single")
            )
            live = bool((manifest or {}).get("live", False))
            anon = str(
                summary.get("anonymize_mode")
                or (manifest or {}).get("anonymize_mode")
                or "none"
            )
            runs.append(
                {
                    "run_id": rel,
                    "camera_id": self._run_camera_id(rdir, manifest),
                    "mode": mode,
                    "live": live,
                    "anonymize_mode": anon,
                    "source": summary.get("source") or (manifest or {}).get("source"),
                    "cameras": summary.get("cameras") or (manifest or {}).get("cameras"),
                    "start_wall_time_utc": (
                        summary.get("start_wall_time_utc")
                        or (manifest or {}).get("start_wall_time_utc")
                    ),
                    "unique_tracks": summary.get("unique_tracks", summary.get("unique_global_tracks")),
                    "processed_frames": summary.get("processed_frames", summary.get("ticks")),
                    "line_counts": (
                        summary.get("world_line_counts")
                        or summary.get("line_counts")
                        or (manifest or {}).get("line_counts")
                        or {}
                    ),
                    "zone_dwell_totals_s": (
                        summary.get("zone_dwell_totals_s")
                        or (manifest or {}).get("zone_dwell_totals_s")
                        or {}
                    ),
                    "source_ended_early": (
                        summary.get("source_ended_early") or summary.get("sources_ended_early")
                    ),
                }
            )
        return runs

    def _open_sandboxed_connection(self, scope: _Scope) -> tuple[Any, list[str]]:
        """Create a locked-down in-memory DuckDB connection over the scope's whitelisted tables.

        ``tracks``, ``events``, ``track_cards``, ``id_aliases`` and ``tracks_canonical`` carry
        ``run_id`` and ``camera_id`` columns. For a camera scope they hold every run of the
        camera, cut to ``[scope.start, scope.end)`` on ``wall_time_utc``.
        """
        duckdb = _require_duckdb()
        con = duckdb.connect(":memory:")
        con.execute("SET autoload_known_extensions = false")
        con.execute("SET autoinstall_known_extensions = false")
        con.execute(f"SET memory_limit = '{self.memory_limit}'")
        con.execute(f"SET threads = {self.threads}")
        con.execute("SET allowed_directories = []")
        # Show times in UTC, and read a time without an offset as UTC.
        con.execute("SET TimeZone = 'UTC'")

        views: list[str] = []
        window = (scope.start, scope.end) if scope.camera_id is not None else None
        wall_filter = (
            ""
            if window is None
            else f" WHERE wall_time_utc >= {_sql_ts(window[0])} AND wall_time_utc < {_sql_ts(window[1])}"
        )

        def _readable(paths: list[Path], run_dir: Path) -> tuple[list[Path], list[pa.Schema]]:
            live_paths: list[Path] = []
            schemas: list[pa.Schema] = []
            for p in dict.fromkeys(p.resolve() for p in paths):
                if not (p.is_file() and p.is_relative_to(run_dir)):
                    continue
                try:
                    # Read Parquet footer metadata only (kilobytes, zero row data).
                    schemas.append(pq.read_schema(p))
                    live_paths.append(p)
                except FileNotFoundError:
                    continue
            return live_paths, schemas

        def _register_dataset(table: str, paths: list[Path], schemas: list[pa.Schema], base: pa.Schema | None) -> None:
            unified = pa.unify_schemas(
                [base, *schemas] if base is not None else schemas, promote_options="default"
            )
            # Register a lazy PyArrow Dataset over the exact allowlisted files so DuckDB
            # pushes projections/filters down without preloading history into RAM, while
            # keeping DuckDB external filesystem access completely disabled.
            con.register(table, ds.dataset(paths, format="parquet", schema=unified))

        def _register_rows(name: str, rows: list[dict[str, Any]]) -> None:
            if rows:
                con.register(f"_{name}_tbl", pa.Table.from_pylist(rows))
                con.execute(f"CREATE VIEW {name} AS SELECT * FROM _{name}_tbl")
                views.append(name)

        track_selects: list[str] = []
        alias_rows: list[dict[str, Any]] = []
        events_rows: list[dict[str, Any]] = []
        card_rows: dict[tuple[str, int], dict[str, Any]] = {}
        for i, ref in enumerate(scope.runs):
            summary, manifest = self._read_run_meta(ref.run_dir)
            segments = (manifest or {}).get("segments", {})
            anon_mode = str(
                summary.get("anonymize_mode") or (manifest or {}).get("anonymize_mode") or "none"
            )
            ids = {"run_id": ref.run_id, "camera_id": ref.camera_id}

            # Single-camera tracks (single file or live rolling segments)
            track_files = [ref.run_dir / "tracks.parquet"]
            track_files.extend(_segment_paths(ref.run_dir, manifest, "tracks", window))
            live_paths, schemas = _readable(track_files, ref.run_dir)
            if live_paths:
                _register_dataset(f"_tracks_{i}_ds", live_paths, schemas, PARQUET_SCHEMA)
                until = "" if ref.until is None else f" AND wall_time_utc <= {_sql_ts(ref.until)}"
                track_selects.append(
                    f"SELECT {_sql_str(ref.run_id)} AS run_id, {_sql_str(ref.camera_id)} AS camera_id, "
                    f"* FROM _tracks_{i}_ds{wall_filter}{until}"
                )

            # Immutable id_aliases (rolling live merges); kept whole, since a merge made before
            # the window still renames tracks inside it.
            alias_files = (
                [ref.run_dir / rel for rel in segments.get("id_aliases", [])]
                if manifest
                else sorted((ref.run_dir / "segments").glob("id_aliases_*.jsonl"))
            )
            alias_rows.extend({**ids, **a} for a in _load_jsonl(alias_files))

            # Events (events.json + rolling segments/events_*.jsonl)
            run_events: list[dict[str, Any]] = []
            if manifest and segments.get("events"):
                run_events.extend(_load_jsonl(_segment_paths(ref.run_dir, manifest, "events", window)))
            elif (ref.run_dir / "events.json").is_file():
                raw_ev = json.loads((ref.run_dir / "events.json").read_text(encoding="utf-8"))
                if isinstance(raw_ev, list):
                    run_events.extend(raw_ev)
            for e in run_events:
                wall = _parse_utc(e.get("wall_time_utc"))
                if window is not None and (
                    wall is None
                    or not window[0] <= wall < window[1]
                    or (ref.until is not None and wall > ref.until)
                ):
                    continue
                events_rows.append(
                    {
                        **ids,
                        "frame_idx": int(e.get("frame_idx", e.get("tick_idx", 0))),
                        "timestamp_s": float(e.get("timestamp_s", 0.0)),
                        "wall_time_utc": wall,
                        "type": str(e.get("type", "event")),
                        "line": e.get("line"),
                        "direction": e.get("direction"),
                        "track_id": None if e.get("track_id") is None else int(e["track_id"]),
                        "class_name": e.get("class_name"),
                        "payload_json": json.dumps(e),
                    }
                )

            # Track cards (active track_cards.json + retired segments/cards_*.jsonl; strip
            # embeddings & anonymized thumbs)
            cards: list[dict[str, Any]] = []
            if manifest and segments.get("cards"):
                cards.extend(_load_jsonl([ref.run_dir / rel for rel in segments["cards"]]))
            if (ref.run_dir / "track_cards.json").is_file():
                payload = json.loads((ref.run_dir / "track_cards.json").read_text(encoding="utf-8"))
                cards.extend(payload.get("cards", []))
            for c in cards:
                tid = int(c["track_id"])
                card_rows[(ref.run_id, tid)] = {
                    **ids,
                    "track_id": tid,
                    "class_name": str(c.get("class_name", "")),
                    "first_frame": int(c.get("first_frame", 0)),
                    "last_frame": int(c.get("last_frame", 0)),
                    "first_timestamp_s": float(c.get("first_timestamp_s", 0.0)),
                    "last_timestamp_s": float(c.get("last_timestamp_s", 0.0)),
                    "duration_s": float(c.get("duration_s", 0.0)),
                    "frame_count": int(c.get("frame_count", 0)),
                    "best_confidence": float(c.get("best_confidence", 0.0)),
                    "thumbnail": None if anon_mode != "none" else c.get("thumbnail"),
                    "zones_visited": json.dumps(c.get("zones_visited", [])),
                    "dwell_seconds_json": json.dumps(c.get("dwell_seconds", {})),
                }

        if track_selects:
            con.execute("CREATE VIEW tracks AS " + " UNION ALL BY NAME ".join(track_selects))
            views.append("tracks")

        # Multi-camera runs are queried one run at a time.
        if scope.camera_id is None:
            run_dir = scope.runs[0].run_dir
            _, manifest = self._read_run_meta(run_dir)
            segments = (manifest or {}).get("segments", {})
            world_files = [run_dir / "world_tracks.parquet"]
            if manifest and "world_tracks" in segments:
                world_files.extend(run_dir / rel for rel in segments["world_tracks"])
            else:
                world_files.extend(sorted((run_dir / "segments").glob("world_tracks_*.parquet")))
            cam_files = [run_dir / "camera_tracks.parquet"]
            cam_seg_dir = run_dir / "camera_segments" / "segments"
            if cam_seg_dir.is_dir():
                cam_files.extend(sorted(cam_seg_dir.glob("camera_tracks_*.parquet")))
            for name, files in (("world_tracks", world_files), ("camera_tracks", cam_files)):
                live_paths, schemas = _readable(files, run_dir)
                if live_paths:
                    _register_dataset(f"_{name}_ds", live_paths, schemas, None)
                    con.execute(f"CREATE VIEW {name} AS SELECT * FROM _{name}_ds")
                    views.append(name)

        _register_rows("id_aliases", alias_rows)
        if "id_aliases" in views and "tracks" in views:
            con.execute(
                """
                CREATE VIEW tracks_canonical AS
                SELECT
                    t.* EXCLUDE (track_id),
                    COALESCE(a.canonical_track_id, t.track_id) AS track_id,
                    t.track_id AS raw_track_id
                FROM tracks t
                LEFT JOIN (
                    SELECT run_id, raw_track_id, LAST(canonical_track_id) AS canonical_track_id
                    FROM id_aliases
                    GROUP BY run_id, raw_track_id
                ) a ON t.run_id = a.run_id AND t.track_id = a.raw_track_id
                """
            )
            views.append("tracks_canonical")
        _register_rows("events", events_rows)
        _register_rows("track_cards", list(card_rows.values()))

        # Lock down external file access and configuration after views are bound.
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        return con, views

    def _run_with_timeout(
        self, con: Any, sql: str, params: list[Any] | None = None, *, timeout_s: float | None = None
    ) -> tuple[list[str], list[tuple[Any, ...]]]:
        t_lim = self.default_timeout_s if timeout_s is None else min(30.0, max(0.1, float(timeout_s)))
        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            with contextlib.suppress(Exception):
                con.interrupt()

        timer = threading.Timer(t_lim, _interrupt)
        timer.daemon = True
        timer.start()
        try:
            cur = con.execute(sql, params) if params is not None else con.execute(sql)
            cols = [desc[0] for desc in (cur.description or [])]
            rows = cur.fetchall()
            return cols, rows
        except Exception as exc:
            if timed_out.is_set():
                raise TimeoutError(f"Query exceeded {t_lim:.1f}s timeout and was interrupted.") from exc
            raise
        finally:
            timer.cancel()

    def _with_sandboxed_connection(self, scope: _Scope, fn: Any, *, retries: int = 1) -> Any:
        """Run ``fn(con, views)`` and retry once if concurrent rolling eviction removes a segment."""
        for attempt in range(retries + 1):
            con, views = self._open_sandboxed_connection(scope)
            try:
                return fn(con, views)
            except Exception as exc:
                msg = str(exc).lower()
                is_eviction_race = isinstance(exc, FileNotFoundError) or (
                    type(exc).__name__
                    in ("IOException", "InvalidInputException", "ArrowInvalid", "OSError")
                    and ("no such file" in msg or "cannot open" in msg or "failed to open" in msg)
                )
                if attempt < retries and is_eviction_race:
                    continue
                raise
            finally:
                con.close()

    def live_status(self, camera_id: str | None = None) -> list[dict[str, Any]]:
        """State of each camera from the ``status.json`` its runs keep current."""
        now = datetime.now(timezone.utc)
        runs_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for path in sorted(self.runs_dir.rglob("status.json")):
            run_dir = path.parent.resolve()
            if not run_dir.is_relative_to(self.runs_dir) or run_dir.is_relative_to(self.export_dir):
                continue
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue  # removed between listing and reading
            updated = _parse_utc(status.get("updated_utc"))
            if status.get("state") == "ended":
                state = "ended"
            elif updated is None or (now - updated).total_seconds() > _STALE_STATUS_S:
                state = "unknown"
            else:
                state = "online" if status.get("online") else "offline"
            rel = "." if run_dir == self.runs_dir else run_dir.relative_to(self.runs_dir).as_posix()
            runs_by_camera[str(status.get("camera_id") or rel)].append(
                {**status, "run_id": rel, "state": state}
            )
        if camera_id is not None and camera_id not in runs_by_camera:
            raise FileNotFoundError(f"No run with a status.json for camera {camera_id!r}.")

        cameras: list[dict[str, Any]] = []
        for cid in sorted(runs_by_camera):
            if camera_id is not None and cid != camera_id:
                continue
            runs = sorted(runs_by_camera[cid], key=lambda r: str(r.get("start_wall_time_utc")))
            current, previous = runs[-1], (runs[-2] if len(runs) > 1 else None)
            camera = {
                "camera_id": cid,
                "state": current["state"],
                "run_id": current["run_id"],
                "start_wall_time_utc": current.get("start_wall_time_utc"),
                "end_reason": current.get("end_reason"),
                "last_frame_utc": current.get("last_frame_utc"),
                "fps": current.get("fps"),
                "in_view": current.get("in_view") if current["state"] == "online" else None,
                "line_totals": current.get("line_totals") or {},
                "closed_through_utc": current.get("closed_through_utc"),
                "updated_utc": current.get("updated_utc"),
                "previous_run": None
                if previous is None
                else {
                    "run_id": previous["run_id"],
                    "state": previous["state"],
                    "end_reason": previous.get("end_reason"),
                    "last_frame_utc": previous.get("last_frame_utc"),
                    "line_totals": previous.get("line_totals") or {},
                },
            }
            running = [r["run_id"] for r in runs if r["state"] in ("online", "offline")]
            if len(running) > 1:
                camera["conflicting_run_ids"] = running
            cameras.append(camera)
        return cameras

    def describe_schema(
        self, run_id: str | None = None, camera_id: str | None = None
    ) -> dict[str, Any]:
        """Views, columns, types and one-line meanings for a run, or a camera's newest run."""
        if (run_id is None) == (camera_id is None):
            raise ValueError("Pass either run_id or camera_id.")
        if camera_id is not None:
            run_dir, _ = max(
                self._camera_runs(camera_id), key=lambda r: str(r[1].get("start_wall_time_utc"))
            )
            run_id = self._rel(run_dir)
        scope = self._scope(run_id, None, None, None)

        def _exec(con: Any, views: list[str]) -> dict[str, Any]:
            described: dict[str, Any] = {}
            for view in views:
                described[view] = [
                    {
                        "column": col,
                        "type": col_type,
                        "description": _VIEW_COLUMN_DOCS.get(view, {}).get(col)
                        or _VIEW_COLUMN_DOCS["*"].get(col)
                        or TRACK_COLUMN_DOCS.get(col),
                    }
                    for col, col_type, *_ in con.execute(f"DESCRIBE {view}").fetchall()
                ]
            return described

        return {
            **({"camera_id": camera_id} if camera_id is not None else {}),
            "run_id": run_id,
            "views": self._with_sandboxed_connection(scope, _exec),
            "notes": _SCHEMA_NOTES,
        }

    def query_sql(
        self,
        run_id: str | None,
        sql: str,
        *,
        camera_id: str | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
        limit: int = 200,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run a read-only DuckDB SQL query against a run's (or a camera window's) views."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned or not _READONLY_SQL_START_RE.match(cleaned):
            raise ValueError("Only read-only SELECT/WITH/EXPLAIN/DESCRIBE/SHOW queries are allowed.")
        unquoted = re.sub(r"'(?:''|[^'])*'", "", cleaned)
        if ";" in unquoted:
            raise ValueError("Multi-statement SQL queries are forbidden.")
        row_cap = min(_MAX_SQL_LIMIT, max(1, int(limit)))

        scope = self._scope(run_id, camera_id, min_wall_time_utc, max_wall_time_utc)
        wrapped = (
            f"SELECT * FROM ({cleaned}) AS _tf_q LIMIT {row_cap + 1}"
            if cleaned.upper().startswith(("SELECT", "WITH"))
            else cleaned
        )

        def _exec(con: Any, views: list[str]) -> dict[str, Any]:
            cols, rows = self._run_with_timeout(con, wrapped, timeout_s=timeout_s)
            truncated = len(rows) > row_cap
            rows = rows[:row_cap]
            return {
                **scope.describe(),
                "available_views": views,
                "columns": cols,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": [
                    {c: _json_safe(v) for c, v in zip(cols, row, strict=True)} for row in rows
                ],
            }

        return self._with_sandboxed_connection(scope, _exec)

    def query_dwell(
        self,
        run_id: str | None = None,
        *,
        camera_id: str | None = None,
        zone: str | None = None,
        class_name: str | None = None,
        min_timestamp_s: float | None = None,
        max_timestamp_s: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Parameterized dwell-time & occupancy query (deduplicated via world_tracks on multi-cam).

        Tracks are told apart by ``(run_id, track_id)``, so a camera window that spans a restart
        never merges two people who got the same ID in different runs.
        """
        scope = self._scope(
            run_id, camera_id, min_wall_time_utc, max_wall_time_utc, kinds=("tracks",)
        )
        run_meta = {ref.run_id: self._read_run_meta(ref.run_dir) for ref in scope.runs}
        summary, manifest = run_meta[scope.runs[0].run_id] if scope.camera_id is None else ({}, None)
        summary_totals = (
            None
            if scope.camera_id is not None
            else (
                summary.get("zone_dwell_totals_s")
                or (manifest or {}).get("zone_dwell_totals_s")
                or {}
            )
        )

        def _frame_dt(meta: tuple[dict[str, Any], dict[str, Any] | None]) -> float:
            run_summary, run_manifest = meta
            src_fps = float(run_summary.get("source_fps") or 30.0)
            stride = max(
                1, int(run_summary.get("frame_stride") or (run_manifest or {}).get("frame_stride") or 1)
            )
            return stride / max(src_fps, 1e-3)

        def _exec_dwell(con: Any, views: list[str]) -> dict[str, Any]:
            if "world_tracks" in views:
                table = "world_tracks"
                partition = "global_track_id"
                entity = "global_track_id"
                default_dt = str(float(summary.get("avg_tick_dt_s") or 0.1))
            elif "tracks_canonical" in views or "tracks" in views:
                table = "tracks_canonical" if "tracks_canonical" in views else "tracks"
                partition = "run_id, track_id"
                entity = "run_id || '#' || CAST(track_id AS VARCHAR)"
                # The time credited to a track's first observation in a zone is one frame of
                # its own run.
                default_dt = (
                    "CASE run_id "
                    + " ".join(
                        f"WHEN {_sql_str(rid)} THEN {_frame_dt(meta)!r}"
                        for rid, meta in run_meta.items()
                    )
                    + " END"
                )
            else:
                return {
                    **scope.describe(),
                    "source_table": None,
                    "zones": [],
                    "summary_zone_dwell_totals_s": summary_totals,
                }

            col_names = {row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()}
            # Compute LAG over ALL track observations before zone filtering so exiting and
            # re-entering a zone never credits time spent away to the zone, and handle NULL
            # explicitly (DuckDB's GREATEST(0.0, NULL) returns 0.0, bypassing COALESCE).
            time_clauses: list[str] = []
            time_params: list[Any] = []
            if class_name is not None:
                time_clauses.append("class_name = ?")
                time_params.append(class_name)
            if min_timestamp_s is not None:
                time_clauses.append("timestamp_s >= ?")
                time_params.append(float(min_timestamp_s))
            if max_timestamp_s is not None:
                time_clauses.append("timestamp_s <= ?")
                time_params.append(float(max_timestamp_s))
            # A camera scope's views are already cut to its window.
            if scope.camera_id is None:
                for bound, op in ((min_wall_time_utc, ">="), (max_wall_time_utc, "<=")):
                    if bound is None:
                        continue
                    if "wall_time_utc" not in col_names:
                        raise ValueError(f"Run {run_id!r} has no wall_time_utc column.")
                    time_clauses.append(f"wall_time_utc {op} CAST(? AS TIMESTAMPTZ)")
                    time_params.append(bound)

            base_where = ("WHERE " + " AND ".join(time_clauses)) if time_clauses else ""
            zone_clauses = ["zone IS NOT NULL"]
            zone_params: list[Any] = []
            if zone is not None:
                zone_clauses.append("zone = ?")
                zone_params.append(zone)
            zone_where = " AND ".join(zone_clauses)

            sql = f"""
                WITH lagged AS (
                    SELECT
                        zone,
                        {entity} AS entity_id,
                        {default_dt} AS default_dt,
                        timestamp_s,
                        LAG(timestamp_s) OVER (
                            PARTITION BY {partition} ORDER BY timestamp_s
                        ) AS prev_ts,
                        LAG(zone) OVER (
                            PARTITION BY {partition} ORDER BY timestamp_s
                        ) AS prev_zone
                    FROM {table}
                    {base_where}
                ),
                ordered AS (
                    SELECT
                        zone,
                        entity_id,
                        timestamp_s,
                        CASE
                            WHEN prev_ts IS NULL OR prev_zone IS DISTINCT FROM zone THEN default_dt
                            ELSE LEAST(2.0, GREATEST(0.0, timestamp_s - prev_ts))
                        END AS obs_dt_s
                    FROM lagged
                    WHERE {zone_where}
                )
                SELECT
                    zone,
                    COUNT(*) AS observations,
                    COUNT(DISTINCT entity_id) AS unique_tracks,
                    ROUND(SUM(obs_dt_s), 3) AS total_dwell_s,
                    ROUND(MIN(timestamp_s), 3) AS first_timestamp_s,
                    ROUND(MAX(timestamp_s), 3) AS last_timestamp_s
                FROM ordered
                GROUP BY zone
                ORDER BY total_dwell_s DESC
            """
            cols, rows = self._run_with_timeout(con, sql, [*time_params, *zone_params])
            return {
                **scope.describe(),
                "source_table": table,
                "zones": [
                    {c: _json_safe(v) for c, v in zip(cols, r, strict=True)} for r in rows
                ],
                "summary_zone_dwell_totals_s": summary_totals,
            }

        return self._with_sandboxed_connection(scope, _exec_dwell)

    def query_line_counts(
        self,
        run_id: str | None = None,
        *,
        camera_id: str | None = None,
        line_name: str | None = None,
        bucket_seconds: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Return directional line-crossing totals and optional time-bucketed counts.

        ``min_wall_time_utc`` (inclusive) and ``max_wall_time_utc`` (exclusive) limit
        ``crossings`` to a clock-time window, so consecutive windows never count a crossing twice.
        With ``camera_id``, ``crossings`` add up every run of the camera in the window, buckets
        start at ``min_wall_time_utc``, and there are no run ``totals``.
        """
        scope = self._scope(
            run_id, camera_id, min_wall_time_utc, max_wall_time_utc, kinds=("events",)
        )
        by_camera = scope.camera_id is not None
        if by_camera and bucket_seconds is not None and bucket_seconds <= 0:
            raise ValueError("bucket_seconds must be positive.")

        def _exec_lines(con: Any, views: list[str]) -> list[dict[str, Any]]:
            if "events" not in views:
                return []
            clauses = ["type = 'line_crossed'"]
            params: list[Any] = []
            if line_name is not None:
                clauses.append("line = ?")
                params.append(line_name)
            if not by_camera and (min_wall_time_utc is not None or max_wall_time_utc is not None):
                untimed = con.execute(
                    "SELECT count(*) FROM events WHERE type = 'line_crossed' "
                    "AND wall_time_utc IS NULL"
                ).fetchone()[0]
                if untimed:
                    raise ValueError(
                        f"Run {run_id!r} records no wall_time_utc on line crossings (a recorded "
                        "file or an older version), so it can't be filtered by clock time."
                    )
                if min_wall_time_utc is not None:
                    clauses.append("wall_time_utc >= CAST(? AS TIMESTAMPTZ)")
                    params.append(min_wall_time_utc)
                if max_wall_time_utc is not None:
                    clauses.append("wall_time_utc < CAST(? AS TIMESTAMPTZ)")
                    params.append(max_wall_time_utc)
            where_sql = " AND ".join(clauses)
            counts = """
                SUM(CASE WHEN direction = 'in' THEN 1 ELSE 0 END) AS count_in,
                SUM(CASE WHEN direction = 'out' THEN 1 ELSE 0 END) AS count_out
            """
            if bucket_seconds is not None and bucket_seconds > 0 and by_camera:
                assert scope.start is not None
                sql = f"""
                    SELECT
                        line,
                        CAST(FLOOR((epoch(wall_time_utc) - ?) / ?) AS BIGINT) AS bucket,
                        {counts}
                    FROM events
                    WHERE {where_sql}
                    GROUP BY line, bucket
                    ORDER BY bucket ASC, line ASC
                """
                start_epoch = scope.start.timestamp()
                _, rows = self._run_with_timeout(
                    con, sql, [start_epoch, float(bucket_seconds), *params]
                )
                return [
                    {
                        "line": line,
                        "bucket_start_utc": _iso_z(
                            datetime.fromtimestamp(start_epoch + bucket * bucket_seconds, timezone.utc)
                        ),
                        "count_in": int(count_in),
                        "count_out": int(count_out),
                    }
                    for line, bucket, count_in, count_out in rows
                ]
            if bucket_seconds is not None and bucket_seconds > 0:
                sql = f"""
                    SELECT
                        line,
                        CAST(FLOOR(timestamp_s / ?) * ? AS DOUBLE) AS bucket_start_s,
                        {counts}
                    FROM events
                    WHERE {where_sql}
                    GROUP BY line, bucket_start_s
                    ORDER BY bucket_start_s ASC, line ASC
                """
                cols, rows = self._run_with_timeout(
                    con, sql, [float(bucket_seconds), float(bucket_seconds), *params]
                )
            else:
                sql = f"""
                    SELECT line, {counts}
                    FROM events
                    WHERE {where_sql}
                    GROUP BY line
                    ORDER BY line ASC
                """
                cols, rows = self._run_with_timeout(con, sql, params)
            return [{c: _json_safe(v) for c, v in zip(cols, r, strict=True)} for r in rows]

        crossings = self._with_sandboxed_connection(scope, _exec_lines)
        if by_camera:
            return {**scope.describe(), "crossings": crossings}

        summary, manifest = self._read_run_meta(scope.runs[0].run_dir)
        totals = (
            summary.get("world_line_counts")
            or summary.get("line_counts")
            or (manifest or {}).get("line_counts")
            or {}
        )
        if line_name is not None:
            totals = {k: v for k, v in totals.items() if k == line_name}
        return {
            **scope.describe(),
            "totals": totals,
            "crossings": crossings,
            "closed_through_utc": (manifest or {}).get("closed_through_utc"),
        }

    def search_tracks(
        self,
        run_id: str,
        query: str,
        *,
        top_k: int = 10,
        min_score: float = -1.0,
        embedder: VlmEmbedder | None = None,
    ) -> dict[str, Any]:
        """Natural-language VLM search over saved Track Cards (suppressing anonymized thumbs)."""
        run_dir = self._resolve_run_dir(run_id)
        summary, manifest = self._read_run_meta(run_dir)
        anon_mode = str(
            summary.get("anonymize_mode") or (manifest or {}).get("anonymize_mode") or "none"
        )
        hits = search_track_cards(
            run_dir, query, top_k=max(1, min(100, int(top_k))), min_score=float(min_score), embedder=embedder
        )
        if anon_mode != "none":
            for h in hits:
                h["thumbnail"] = None
        return {
            "run_id": run_id,
            "query": query,
            "anonymize_mode": anon_mode,
            "results": hits,
        }

    def export_clip(
        self,
        run_id: str,
        *,
        track_id: int | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        pad_s: float = 1.0,
        anonymize: AnonymizeMode = "blur",
        output_name: str | None = None,
        detector: Any = None,
    ) -> dict[str, Any]:
        """Export a privacy-enforced MP4 clip for a track or time range (fail-closed)."""
        if anonymize not in ("none", "blur", "pixelate", "face-blur", "skeleton"):
            raise ValueError(f"Unknown anonymize mode: {anonymize!r}")
        run_dir = self._resolve_run_dir(run_id)
        summary, manifest = self._read_run_meta(run_dir)
        run_anon = str(
            summary.get("anonymize_mode") or (manifest or {}).get("anonymize_mode") or "none"
        )

        # Privacy gate 1: raw export requires explicit server opt-in on un-anonymized runs.
        if run_anon == "none" and anonymize == "none" and not self.allow_raw_clips:
            raise PermissionError(
                "Raw un-anonymized clip export is disabled. Pass anonymize='blur' (default) "
                "or start `trackflow mcp --allow-raw-clips`."
            )
        if run_anon != "none" and anonymize == "none":
            # Already-anonymized runs can ONLY serve their pre-anonymized video.
            anonymize = run_anon  # type: ignore[assignment]
        source_satisfies = _anonymize_satisfies(run_anon, anonymize)
        needs_mask = anonymize != "none" and not source_satisfies

        # Privacy gate 2: resolve seekable media using inspector's exact privacy rule.
        resolved = _resolve_frame_source(run_dir, summary)
        if resolved is None:
            raise FileNotFoundError(
                f"No seekable recorded or anonymized video available for run {run_id!r}. "
                "Live runs require recorded or rolled video segments to export clips."
            )
        kind, target, stride = resolved
        if kind != "video" or not isinstance(target, Path):
            raise ValueError(f"Run {run_id!r} source is not a seekable video file.")

        src_fps = float(summary.get("source_fps") or 30.0)
        # Resolve [start_s, end_s] from track_id when omitted.
        if track_id is not None and (start_s is None or end_s is None):
            cards_path = run_dir / "track_cards.json"
            if not cards_path.is_file():
                raise FileNotFoundError(f"No track_cards.json found in run {run_id!r}.")
            cards = json.loads(cards_path.read_text(encoding="utf-8")).get("cards", [])
            match = next((c for c in cards if int(c["track_id"]) == int(track_id)), None)
            if match is None:
                raise ValueError(f"Track #{track_id} not found in run {run_id!r}.")
            if start_s is None:
                start_s = max(0.0, float(match["first_timestamp_s"]) - max(0.0, pad_s))
            if end_s is None:
                end_s = float(match["last_timestamp_s"]) + max(0.0, pad_s)

        if start_s is None or end_s is None or end_s <= start_s:
            raise ValueError("Provide valid start_s < end_s or an existing track_id.")

        # Frame times are not evenly spaced in every video, so map seconds to frames through the
        # recorded rows and use the nominal rate only outside them.
        def _load_times(con: Any, views: list[str]) -> list[tuple[int, float]]:
            if "tracks" not in views:
                return []
            return con.execute(
                "SELECT frame_idx, MIN(timestamp_s) FROM tracks GROUP BY frame_idx ORDER BY frame_idx"
            ).fetchall()

        rows = self._with_sandboxed_connection(self._scope(run_id, None, None, None), _load_times)
        known_f = np.array([r[0] for r in rows] or [0], dtype=np.float64)
        known_t = np.array([r[1] for r in rows] or [0.0], dtype=np.float64)

        def _frame_at(seconds: float) -> int:
            if seconds <= known_t[0]:
                frame = known_f[0] - (known_t[0] - seconds) * src_fps
            elif seconds >= known_t[-1]:
                frame = known_f[-1] + (seconds - known_t[-1]) * src_fps
            else:
                frame = np.interp(seconds, known_t, known_f)
            return max(0, int(round(float(frame))))

        start_frame = _frame_at(start_s)
        end_frame = max(start_frame + 1, _frame_at(end_s))
        uneven_frames = bool(np.abs(known_t - known_f / src_fps).max() > 2.0 / src_fps)

        # Fail-closed privacy: on-demand masking (raw footage OR upgrading a weaker mode like
        # face-blur to full-body blur/pixelate/skeleton) REQUIRES a working person detector so
        # unconfirmed bystanders and skipped frames are never written unmasked.
        active_detector = detector
        if active_detector is None and needs_mask:
            from trackflow.detector import create_detector
            from trackflow.models import MODEL_REGISTRY

            model_name = str(summary.get("model") or "")
            if model_name in MODEL_REGISTRY:
                if self._clip_detector is None:
                    self._clip_detector = create_detector(
                        model=model_name, threshold=0.15, classes=["person"]
                    )
                active_detector = self._clip_detector
            else:
                raise PermissionError(
                    f"Cannot safely apply anonymize={anonymize!r} to run {run_id!r} "
                    f"(recorded anonymize_mode={run_anon!r}) without a person detector "
                    f"(model {model_name!r} is not a built-in preset). Re-run with "
                    f"`--anonymize {anonymize}`, pass a detector, or request a compatible mode."
                )

        # Load stored track boxes per frame so on-demand anonymization covers every tracked box
        # even if a fresh detector misses a frame.
        stored_boxes_by_frame: dict[int, list[Track]] = {}
        if needs_mask:

            def _load_boxes(con: Any, views: list[str]) -> dict[int, list[Track]]:
                out: dict[int, list[Track]] = {}
                if "tracks" in views:
                    rows = con.execute(
                        "SELECT frame_idx, track_id, x1, y1, x2, y2, confidence, class_id, class_name "
                        "FROM tracks WHERE frame_idx >= ? AND frame_idx <= ?",
                        [start_frame, end_frame],
                    ).fetchall()
                    for f_i, tid, x1, y1, x2, y2, conf, cid, cname in rows:
                        out.setdefault(int(f_i), []).append(
                            Track(
                                int(tid),
                                (float(x1), float(y1), float(x2), float(y2)),
                                float(conf),
                                int(cid),
                                str(cname),
                            )
                        )
                return out

            stored_boxes_by_frame = self._with_sandboxed_connection(
                self._scope(run_id, None, None, None), _load_boxes
            )

        # Sanitize output filename strictly inside export_dir.
        if output_name is None:
            safe_run = re.sub(r"[^A-Za-z0-9_-]+", "_", run_id).strip("_") or "run"
            tag = f"track_{track_id}" if track_id is not None else f"{start_s:.1f}s_{end_s:.1f}s"
            output_name = f"{safe_run}_{tag}_{anonymize}.mp4"
        if not _SAFE_NAME_RE.match(output_name) or not output_name.endswith(".mp4"):
            raise ValueError("output_name must be a safe basename ending in '.mp4'.")
        self.export_dir.mkdir(parents=True, exist_ok=True)
        out_path = (self.export_dir / output_name).resolve()
        if not out_path.is_relative_to(self.export_dir):
            raise PermissionError("Clip output path escapes export_dir.")

        cap = cv2.VideoCapture(str(target))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video at {target}")

        anonymizer = PrivacyAnonymizer(mode=anonymize)
        # Warm-up tracker for on-demand anonymization so coasting tracks cover brief dropouts.
        warmup_frames = 5 if (needs_mask and active_detector is not None) else 0
        read_start_pos = max(0, (start_frame - warmup_frames) // max(1, stride))
        end_pos = max(read_start_pos + 1, end_frame // max(1, stride))
        if uneven_frames and target.name != "annotated.mp4":
            # OpenCV seeks by frame / rate, which lands on the wrong frame in a variable-rate
            # file and would put the stored privacy boxes on the wrong picture.
            for _ in range(read_start_pos):
                if not cap.grab():
                    break
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(read_start_pos))

        tracker_for_blur = (
            create_tracker("bytetrack") if (needs_mask and active_detector is not None) else None
        )
        out_fps = src_fps / max(1, stride)
        writer: cv2.VideoWriter | None = None
        written = 0
        try:
            pos = read_start_pos
            while pos <= end_pos:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cur_frame_idx = pos * stride
                dets: list[Detection] = []
                coasting: list[Track] = []
                if tracker_for_blur is not None and active_detector is not None:
                    dets = [
                        d for d in active_detector.detect(frame) if d.class_name.lower() == "person"
                    ]
                    tracker_for_blur.update(dets, frame_bgr=frame)
                    if hasattr(tracker_for_blur, "coasting_tracks"):
                        coasting = tracker_for_blur.coasting_tracks(3)

                if cur_frame_idx >= start_frame:
                    if needs_mask:
                        stored = stored_boxes_by_frame.get(cur_frame_idx, [])
                        frame = anonymizer.apply(frame, stored, detections=dets, coasting=coasting)
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h)
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Could not open clip writer at {out_path}")
                    writer.write(frame)
                    written += 1
                pos += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if written == 0:
            out_path.unlink(missing_ok=True)
            raise ValueError(f"No frames found in range [{start_s}s, {end_s}s] for run {run_id!r}.")

        return {
            "run_id": run_id,
            "clip_path": str(out_path),
            "frames_written": written,
            "start_s": round(float(start_s), 3),
            "end_s": round(float(end_s), 3),
            "anonymize_mode": anonymize if needs_mask else run_anon,
            "source_already_anonymized": not needs_mask and run_anon != "none",
        }


def create_mcp_server(
    runs_dir: str | Path,
    *,
    export_dir: str | Path | None = None,
    allow_raw_clips: bool = False,
) -> Any:
    """Build a FastMCP stdio server exposing Trackflow spatial analytics & privacy-safe clips."""
    FastMCP = _require_fastmcp()
    _require_duckdb()
    service = TrackflowQueryService(
        runs_dir, export_dir=export_dir, allow_raw_clips=allow_raw_clips
    )
    mcp = FastMCP("trackflow")

    @mcp.tool()
    def list_runs() -> list[dict[str, Any]]:
        """List completed and live rolling Trackflow runs with mode, cameras, privacy, and KPIs."""
        return service.list_runs()

    @mcp.tool()
    def describe_schema(run_id: str | None = None, camera_id: str | None = None) -> dict[str, Any]:
        """Views, columns, types and the meaning of each column for a run (or a camera's newest
        run), plus the rules for reading them. Call it before writing query_sql."""
        return service.describe_schema(run_id, camera_id)

    @mcp.tool()
    def query_dwell(
        run_id: str | None = None,
        camera_id: str | None = None,
        zone: str | None = None,
        class_name: str | None = None,
        min_timestamp_s: float | None = None,
        max_timestamp_s: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Query per-zone dwell time and unique track occupancy (deduplicated on multi-cam runs).

        Pass run_id for one run, or camera_id with min_wall_time_utc (and optionally
        max_wall_time_utc, default now) to cover every --roll-seconds run of that camera in the
        UTC window [min, max). coverage, returned for --roll-seconds runs, lists
        the times recorded and still kept; outside it the time is unknown, not zero. For a
        multi-camera run it lists when every camera was recording; coverage_by_camera has each."""
        return service.query_dwell(
            run_id,
            camera_id=camera_id,
            zone=zone,
            class_name=class_name,
            min_timestamp_s=min_timestamp_s,
            max_timestamp_s=max_timestamp_s,
            min_wall_time_utc=min_wall_time_utc,
            max_wall_time_utc=max_wall_time_utc,
        )

    @mcp.tool()
    def live_status(camera_id: str | None = None) -> list[dict[str, Any]]:
        """Current state of each camera: online, offline, unknown (no update for 5 s: crashed
        or hung), or ended; people in view; line totals since its run started; and
        closed_through_utc, before which data is final. To count new crossings, subtract two
        readings that have the same run_id (totals restart with each run; previous_run holds the
        last run's final totals)."""
        return service.live_status(camera_id)

    @mcp.tool()
    def query_line_counts(
        run_id: str | None = None,
        camera_id: str | None = None,
        line_name: str | None = None,
        bucket_seconds: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Query directional line-crossing counts (in/out) with optional time bucketing.

        With run_id: totals cover the whole run so far, and crossings can be limited to a UTC
        window [min_wall_time_utc, max_wall_time_utc), e.g. "2026-12-04T14:00:00Z". totals include
        crossings that --max-segments has since deleted; crossings can't.
        With camera_id and min_wall_time_utc (max defaults to now): crossings add up every
        --roll-seconds run of the camera in the window, even across restarts, and buckets start
        at min_wall_time_utc. coverage, returned for --roll-seconds runs, lists the times recorded
        and still kept; outside it the count is unknown, not zero. For a multi-camera run it lists
        when every camera was recording; coverage_by_camera has each. Only data before closed_through_utc is
        final: keep max_wall_time_utc at or below it and the same window returns the same counts
        until --max-segments deletes it, which shrinks coverage."""
        return service.query_line_counts(
            run_id,
            camera_id=camera_id,
            line_name=line_name,
            bucket_seconds=bucket_seconds,
            min_wall_time_utc=min_wall_time_utc,
            max_wall_time_utc=max_wall_time_utc,
        )

    @mcp.tool()
    def query_sql(
        sql: str,
        run_id: str | None = None,
        camera_id: str | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
        limit: int = 200,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Run a read-only sandboxed DuckDB SQL query against a run's views, or against a
        camera's --roll-seconds runs cut to the UTC window [min_wall_time_utc,
        max_wall_time_utc) (camera_id needs min_wall_time_utc; max defaults to now). Views carry
        run_id and camera_id; a track is (run_id, track_id). describe_schema lists the columns."""
        return service.query_sql(
            run_id,
            sql,
            camera_id=camera_id,
            min_wall_time_utc=min_wall_time_utc,
            max_wall_time_utc=max_wall_time_utc,
            limit=limit,
            timeout_s=timeout_s,
        )

    @mcp.tool()
    def search_tracks(
        run_id: str,
        query: str,
        top_k: int = 10,
        min_score: float = -1.0,
    ) -> dict[str, Any]:
        """Search saved Track Cards by natural-language description using the run's VLM embeddings."""
        return service.search_tracks(run_id, query, top_k=top_k, min_score=min_score)

    @mcp.tool()
    def export_clip(
        run_id: str,
        track_id: int | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        pad_s: float = 1.0,
        anonymize: AnonymizeMode = "blur",
        output_name: str | None = None,
    ) -> dict[str, Any]:
        """Export an anonymized MP4 clip for a track or time window (fail-closed on raw/live media)."""
        return service.export_clip(
            run_id,
            track_id=track_id,
            start_s=start_s,
            end_s=end_s,
            pad_s=pad_s,
            anonymize=anonymize,
            output_name=output_name,
        )

    return mcp


def serve_mcp(
    runs_dir: str | Path,
    *,
    export_dir: str | Path | None = None,
    allow_raw_clips: bool = False,
) -> None:
    """Start the Trackflow MCP server over stdio transport."""
    server = create_mcp_server(
        runs_dir, export_dir=export_dir, allow_raw_clips=allow_raw_clips
    )
    server.run(transport="stdio")


__all__ = [
    "TrackflowQueryService",
    "create_mcp_server",
    "serve_mcp",
]
