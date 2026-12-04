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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from trackflow.inspector import _resolve_frame_source
from trackflow.privacy import AnonymizeMode, PrivacyAnonymizer
from trackflow.reid import VlmEmbedder, search_track_cards
from trackflow.tracker import create_tracker
from trackflow.types import Detection, Track

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_READONLY_SQL_START_RE = re.compile(
    r"^\s*(?:SELECT|WITH|EXPLAIN|DESCRIBE|SHOW|SUMMARIZE)\b", re.IGNORECASE
)
_MAX_SQL_LIMIT = 2000
# A running status.json not rewritten for this long means its process died or hung.
_STALE_STATUS_S = 5.0


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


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
                    "camera_id": (manifest or {}).get("camera_id"),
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
                }
            )
        return runs

    def _open_sandboxed_connection(self, run_dir: Path) -> tuple[Any, list[str]]:
        """Create a locked-down in-memory DuckDB connection over one run's whitelisted tables."""
        duckdb = _require_duckdb()
        summary, manifest = self._read_run_meta(run_dir)
        anon_mode = str(
            summary.get("anonymize_mode") or (manifest or {}).get("anonymize_mode") or "none"
        )
        con = duckdb.connect(":memory:")
        con.execute("SET autoload_known_extensions = false")
        con.execute("SET autoinstall_known_extensions = false")
        con.execute(f"SET memory_limit = '{self.memory_limit}'")
        con.execute(f"SET threads = {self.threads}")
        con.execute("SET allowed_directories = []")

        views: list[str] = []

        def _register_parquet_view(name: str, paths: list[Path]) -> None:
            valid = [p.resolve() for p in paths if p.is_file() and p.resolve().is_relative_to(run_dir)]
            if not valid:
                return
            schemas: list[pa.Schema] = []
            live_paths: list[Path] = []
            for p in valid:
                try:
                    # Read Parquet footer metadata only (kilobytes, zero row data).
                    schemas.append(pq.read_schema(p))
                    live_paths.append(p)
                except FileNotFoundError:
                    continue
            if not live_paths:
                return
            unified_schema = (
                schemas[0]
                if len(schemas) == 1
                else pa.unify_schemas(schemas, promote_options="default")
            )
            # Register a lazy PyArrow Dataset over the exact allowlisted files so DuckDB
            # pushes projections/filters down without preloading history into RAM, while
            # keeping DuckDB external filesystem access completely disabled.
            dataset = ds.dataset(live_paths, format="parquet", schema=unified_schema)
            tbl_name = f"_{name}_ds"
            con.register(tbl_name, dataset)
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM {tbl_name}")
            views.append(name)

        # Single-camera tracks (single file or live rolling segments)
        track_files: list[Path] = []
        if (run_dir / "tracks.parquet").is_file():
            track_files.append(run_dir / "tracks.parquet")
        if manifest and "tracks" in manifest.get("segments", {}):
            track_files.extend(run_dir / rel for rel in manifest["segments"]["tracks"])
        else:
            track_files.extend(sorted((run_dir / "segments").glob("tracks_*.parquet")))
        _register_parquet_view("tracks", list(dict.fromkeys(track_files)))

        # Multi-camera world_tracks
        world_files: list[Path] = []
        if (run_dir / "world_tracks.parquet").is_file():
            world_files.append(run_dir / "world_tracks.parquet")
        if manifest and "world_tracks" in manifest.get("segments", {}):
            world_files.extend(run_dir / rel for rel in manifest["segments"]["world_tracks"])
        else:
            world_files.extend(sorted((run_dir / "segments").glob("world_tracks_*.parquet")))
        _register_parquet_view("world_tracks", list(dict.fromkeys(world_files)))

        # Multi-camera camera_tracks
        cam_files: list[Path] = []
        if (run_dir / "camera_tracks.parquet").is_file():
            cam_files.append(run_dir / "camera_tracks.parquet")
        cam_seg_dir = run_dir / "camera_segments" / "segments"
        if cam_seg_dir.is_dir():
            cam_files.extend(sorted(cam_seg_dir.glob("camera_tracks_*.parquet")))
        _register_parquet_view("camera_tracks", list(dict.fromkeys(cam_files)))

        # Immutable id_aliases (rolling live merges) -> resolve tracks_canonical view
        alias_files = (
            [run_dir / rel for rel in manifest["segments"].get("id_aliases", [])]
            if manifest
            else sorted((run_dir / "segments").glob("id_aliases_*.jsonl"))
        )
        aliases = _load_jsonl(alias_files)
        if aliases:
            con.register("_id_aliases_tbl", pa.Table.from_pylist(aliases))
            con.execute("CREATE VIEW id_aliases AS SELECT * FROM _id_aliases_tbl")
            views.append("id_aliases")
            if "tracks" in views:
                con.execute(
                    """
                    CREATE VIEW tracks_canonical AS
                    SELECT
                        t.* EXCLUDE (track_id),
                        COALESCE(a.canonical_track_id, t.track_id) AS track_id,
                        t.track_id AS raw_track_id
                    FROM tracks t
                    LEFT JOIN (
                        SELECT raw_track_id, LAST(canonical_track_id) AS canonical_track_id
                        FROM id_aliases
                        GROUP BY raw_track_id
                    ) a ON t.track_id = a.raw_track_id
                    """
                )
                views.append("tracks_canonical")

        # Events (events.json + rolling segments/events_*.jsonl)
        events_rows: list[dict[str, Any]] = []
        if manifest and manifest.get("segments", {}).get("events"):
            events_rows.extend(_load_jsonl([run_dir / rel for rel in manifest["segments"]["events"]]))
        elif (run_dir / "events.json").is_file():
            raw_ev = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
            if isinstance(raw_ev, list):
                events_rows.extend(raw_ev)
        if events_rows:
            norm_events = [
                {
                    "frame_idx": int(e.get("frame_idx", e.get("tick_idx", 0))),
                    "timestamp_s": float(e.get("timestamp_s", 0.0)),
                    "wall_time_utc": _parse_utc(e.get("wall_time_utc")),
                    "type": str(e.get("type", "event")),
                    "line": e.get("line"),
                    "direction": e.get("direction"),
                    "track_id": None if e.get("track_id") is None else int(e["track_id"]),
                    "class_name": e.get("class_name"),
                    "payload_json": json.dumps(e),
                }
                for e in events_rows
            ]
            con.register("_events_tbl", pa.Table.from_pylist(norm_events))
            con.execute("CREATE VIEW events AS SELECT * FROM _events_tbl")
            views.append("events")

        # Track cards (active track_cards.json + retired segments/cards_*.jsonl; strip embeddings & anonymized thumbs)
        card_rows: list[dict[str, Any]] = []
        if manifest and manifest.get("segments", {}).get("cards"):
            card_rows.extend(_load_jsonl([run_dir / rel for rel in manifest["segments"]["cards"]]))
        if (run_dir / "track_cards.json").is_file():
            payload = json.loads((run_dir / "track_cards.json").read_text(encoding="utf-8"))
            card_rows.extend(payload.get("cards", []))
        if card_rows:
            dedup_cards: dict[int, dict[str, Any]] = {}
            for c in card_rows:
                tid = int(c["track_id"])
                dedup_cards[tid] = {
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
            con.register("_track_cards_tbl", pa.Table.from_pylist(list(dedup_cards.values())))
            con.execute("CREATE VIEW track_cards AS SELECT * FROM _track_cards_tbl")
            views.append("track_cards")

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

    def _with_sandboxed_connection(
        self, run_dir: Path, fn: Any, *, retries: int = 1
    ) -> Any:
        """Run ``fn(con, views)`` and retry once if concurrent rolling eviction removes a segment."""
        for attempt in range(retries + 1):
            con, views = self._open_sandboxed_connection(run_dir)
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

    def query_sql(
        self,
        run_id: str,
        sql: str,
        *,
        limit: int = 200,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run a read-only DuckDB SQL query against a run's sandboxed views."""
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned or not _READONLY_SQL_START_RE.match(cleaned):
            raise ValueError("Only read-only SELECT/WITH/EXPLAIN/DESCRIBE/SHOW queries are allowed.")
        unquoted = re.sub(r"'(?:''|[^'])*'", "", cleaned)
        if ";" in unquoted:
            raise ValueError("Multi-statement SQL queries are forbidden.")
        row_cap = min(_MAX_SQL_LIMIT, max(1, int(limit)))

        run_dir = self._resolve_run_dir(run_id)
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
                "run_id": run_id,
                "available_views": views,
                "columns": cols,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": [
                    {c: _json_safe(v) for c, v in zip(cols, row, strict=True)} for row in rows
                ],
            }

        return self._with_sandboxed_connection(run_dir, _exec)

    def query_dwell(
        self,
        run_id: str,
        *,
        zone: str | None = None,
        class_name: str | None = None,
        min_timestamp_s: float | None = None,
        max_timestamp_s: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Parameterized dwell-time & occupancy query (deduplicated via world_tracks on multi-cam)."""
        run_dir = self._resolve_run_dir(run_id)
        summary, manifest = self._read_run_meta(run_dir)

        def _exec_dwell(con: Any, views: list[str]) -> dict[str, Any]:
            if "world_tracks" in views:
                table = "world_tracks"
                id_col = "global_track_id"
                default_dt = float(summary.get("avg_tick_dt_s") or 0.1)
            elif "tracks_canonical" in views:
                table = "tracks_canonical"
                id_col = "track_id"
                src_fps = float(summary.get("source_fps") or 30.0)
                stride = max(1, int(summary.get("frame_stride") or 1))
                default_dt = stride / max(src_fps, 1e-3)
            elif "tracks" in views:
                table = "tracks"
                id_col = "track_id"
                src_fps = float(summary.get("source_fps") or 30.0)
                stride = max(1, int(summary.get("frame_stride") or 1))
                default_dt = stride / max(src_fps, 1e-3)
            else:
                return {
                    "run_id": run_id,
                    "source_table": None,
                    "zones": [],
                    "summary_zone_dwell_totals_s": (
                        summary.get("zone_dwell_totals_s")
                        or (manifest or {}).get("zone_dwell_totals_s")
                        or {}
                    ),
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
            if min_wall_time_utc is not None:
                if "wall_time_utc" not in col_names:
                    raise ValueError(f"Run {run_id!r} has no wall_time_utc column.")
                time_clauses.append("wall_time_utc >= CAST(? AS TIMESTAMPTZ)")
                time_params.append(min_wall_time_utc)
            if max_wall_time_utc is not None:
                if "wall_time_utc" not in col_names:
                    raise ValueError(f"Run {run_id!r} has no wall_time_utc column.")
                time_clauses.append("wall_time_utc <= CAST(? AS TIMESTAMPTZ)")
                time_params.append(max_wall_time_utc)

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
                        {id_col} AS entity_id,
                        timestamp_s,
                        LAG(timestamp_s) OVER (
                            PARTITION BY {id_col} ORDER BY timestamp_s
                        ) AS prev_ts,
                        LAG(zone) OVER (
                            PARTITION BY {id_col} ORDER BY timestamp_s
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
                            WHEN prev_ts IS NULL OR prev_zone IS DISTINCT FROM zone THEN ?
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
            cols, rows = self._run_with_timeout(
                con, sql, [*time_params, default_dt, *zone_params]
            )
            return {
                "run_id": run_id,
                "source_table": table,
                "zones": [
                    {c: _json_safe(v) for c, v in zip(cols, r, strict=True)} for r in rows
                ],
                "summary_zone_dwell_totals_s": (
                    summary.get("zone_dwell_totals_s")
                    or (manifest or {}).get("zone_dwell_totals_s")
                    or {}
                ),
            }

        return self._with_sandboxed_connection(run_dir, _exec_dwell)

    def query_line_counts(
        self,
        run_id: str,
        *,
        line_name: str | None = None,
        bucket_seconds: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Return directional line-crossing totals and optional time-bucketed counts.

        ``min_wall_time_utc`` (inclusive) and ``max_wall_time_utc`` (exclusive) limit
        ``crossings`` to a clock-time window, so consecutive windows never count a crossing twice.
        """
        run_dir = self._resolve_run_dir(run_id)
        summary, manifest = self._read_run_meta(run_dir)
        totals = (
            summary.get("world_line_counts")
            or summary.get("line_counts")
            or (manifest or {}).get("line_counts")
            or {}
        )
        if line_name is not None:
            totals = {k: v for k, v in totals.items() if k == line_name}

        def _exec_lines(con: Any, views: list[str]) -> list[dict[str, Any]]:
            if "events" not in views:
                return []
            clauses = ["type = 'line_crossed'"]
            params: list[Any] = []
            if line_name is not None:
                clauses.append("line = ?")
                params.append(line_name)
            if min_wall_time_utc is not None or max_wall_time_utc is not None:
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
            if bucket_seconds is not None and bucket_seconds > 0:
                sql = f"""
                    SELECT
                        line,
                        CAST(FLOOR(timestamp_s / ?) * ? AS DOUBLE) AS bucket_start_s,
                        SUM(CASE WHEN direction = 'in' THEN 1 ELSE 0 END) AS count_in,
                        SUM(CASE WHEN direction = 'out' THEN 1 ELSE 0 END) AS count_out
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
                    SELECT
                        line,
                        SUM(CASE WHEN direction = 'in' THEN 1 ELSE 0 END) AS count_in,
                        SUM(CASE WHEN direction = 'out' THEN 1 ELSE 0 END) AS count_out
                    FROM events
                    WHERE {where_sql}
                    GROUP BY line
                    ORDER BY line ASC
                """
                cols, rows = self._run_with_timeout(con, sql, params)
            return [{c: _json_safe(v) for c, v in zip(cols, r, strict=True)} for r in rows]

        buckets = self._with_sandboxed_connection(run_dir, _exec_lines)

        return {
            "run_id": run_id,
            "totals": totals,
            "crossings": buckets,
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

        start_frame = max(0, int(round(start_s * src_fps)))
        end_frame = max(start_frame + 1, int(round(end_s * src_fps)))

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

            stored_boxes_by_frame = self._with_sandboxed_connection(run_dir, _load_boxes)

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
    def query_dwell(
        run_id: str,
        zone: str | None = None,
        class_name: str | None = None,
        min_timestamp_s: float | None = None,
        max_timestamp_s: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Query per-zone dwell time and unique track occupancy (deduplicated on multi-cam runs)."""
        return service.query_dwell(
            run_id,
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
        run_id: str,
        line_name: str | None = None,
        bucket_seconds: float | None = None,
        min_wall_time_utc: str | None = None,
        max_wall_time_utc: str | None = None,
    ) -> dict[str, Any]:
        """Query directional line-crossing counts (in/out) with optional time bucketing.

        totals cover the whole run so far. crossings can be limited to a UTC window
        [min_wall_time_utc, max_wall_time_utc), e.g. "2026-12-04T14:00:00Z". On a live run,
        only data before closed_through_utc is final: keep max_wall_time_utc at or below it and
        the same window always returns the same counts."""
        return service.query_line_counts(
            run_id,
            line_name=line_name,
            bucket_seconds=bucket_seconds,
            min_wall_time_utc=min_wall_time_utc,
            max_wall_time_utc=max_wall_time_utc,
        )

    @mcp.tool()
    def query_sql(
        run_id: str,
        sql: str,
        limit: int = 200,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Run a read-only sandboxed DuckDB SQL query against a run's registered views."""
        return service.query_sql(run_id, sql, limit=limit, timeout_s=timeout_s)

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
