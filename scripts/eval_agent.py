"""Agent benchmark: can an AI agent answer questions about video through Trackflow?

Plan S5 v0 (`output/research/agent-first/plan-v3.md`). Three subcommands:

  prepare  Record Trackflow runs on static-camera MOT17/MOT20 validation clips, then write
           questions with two answers each: ground truth (from the dataset's labeled tracks)
           and a reference (computed from Trackflow's own outputs, the way a correct tool user
           would). Also writes 1 FPS frames with the lines and zone drawn, for the VLM arm.
  ask      Ask one arm every question through headless Claude Code and record each answer
           with tokens, cost, turns, and wall time. Arms:
             cli  shell agent with the trackflow CLI, Python, and the trackflow skill (no MCP)
             mcp  agent with only the trackflow MCP tools
             vlm  agent that reads the 1 FPS frames itself (no Trackflow), on a 10-question subset
  score    Tool fidelity (answer vs reference) gates usability; end-to-end accuracy (answer vs
           ground truth) is reported. 95% Wilson intervals, tokens per correct answer, and the
           plan's pre-registered gates.

    uv run python scripts/eval_agent.py prepare --device coreml
    uv run python scripts/eval_agent.py ask --arm mcp --model claude-opus-5-5 --dry-run
    uv run python scripts/eval_agent.py score

`ask` uses Claude Code's `--bare` mode when ANTHROPIC_API_KEY is set, so the agent sees no
personal CLAUDE.md, skills, hooks, or memory; without a key it falls back to the logged-in
account and says so in the answers file.
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from trackflow.lines import CountingLine, LineCounter
from trackflow.types import Track

DATA_ROOT = Path.home() / ".cache" / "trackflow" / "benchmarks"
WORK_ROOT = Path.home() / ".cache" / "trackflow" / "eval_agent"
REPO = Path(__file__).resolve().parents[1]

# Static-camera validation halves only: fixed lines and zones are meaningless on a moving camera.
CLIPS = {
    "mot17-02": "mot17/mot17/val/MOT17-02-FRCNN",
    "mot17-04": "mot17/mot17/val/MOT17-04-FRCNN",
    "mot17-09": "mot17/mot17/val/MOT17-09-FRCNN",
    "mot20-01": "MOT20/val/MOT20-01",
    "mot20-02": "MOT20/val/MOT20-02",
}
MIN_VISIBILITY = 0.25  # a labeled person counts as "visible" from this visibility up
VLM_KINDS = ("unique_people", "peak_people")  # the matched subset the VLM arm answers


# --------------------------------------------------------------------------- clips & answers


@dataclass(frozen=True)
class Clip:
    name: str
    seq: Path
    fps: float
    width: int
    height: int
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


def load_clip(name: str, data_root: Path) -> Clip:
    seq = data_root / CLIPS[name]
    info = configparser.ConfigParser()
    info.read(seq / "seqinfo.ini")
    s = info["Sequence"]
    return Clip(
        name, seq, float(s["framerate"]), int(s["imwidth"]), int(s["imheight"]), int(s["seqlength"])
    )


@dataclass
class Box:
    frame: int  # 0-based, matching Trackflow's frame_idx on an image folder
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    visible: bool

    @property
    def foot(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)


def load_ground_truth(clip: Clip) -> list[Box]:
    """Pedestrians (class 1) marked for evaluation (flag 1), with a visibility flag."""
    raw = np.loadtxt(clip.seq / "gt" / "gt.txt", delimiter=",", ndmin=2)
    keep = (raw[:, 6] == 1) & (raw[:, 7] == 1)
    return [
        Box(int(f) - 1, int(i), x, y, x + w, y + h, bool(v >= MIN_VISIBILITY))
        for f, i, x, y, w, h, _flag, _cls, v in raw[keep]
    ]


def load_run(run_dir: Path) -> tuple[list[Box], list[dict[str, Any]], dict[str, Any]]:
    table = pq.read_table(run_dir / "tracks.parquet").to_pylist()
    boxes = [
        Box(int(r["frame_idx"]), int(r["track_id"]), r["x1"], r["y1"], r["x2"], r["y2"], True)
        for r in table
        if r["class_name"] == "person"
    ]
    events = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return boxes, events, summary


def by_frame(boxes: list[Box], *, visible_only: bool) -> dict[int, list[Box]]:
    frames: dict[int, list[Box]] = defaultdict(list)
    for b in boxes:
        if b.visible or not visible_only:
            frames[b.frame].append(b)
    return frames


def crossings(boxes: list[Box], lines: list[CountingLine], fps: float) -> list[dict[str, Any]]:
    """Run Trackflow's own LineCounter over boxes so ground truth uses the same crossing rule."""
    counter = LineCounter(lines)
    events: list[dict[str, Any]] = []
    frames = by_frame(boxes, visible_only=False)
    for f in sorted(frames):
        tracks = [Track(b.track_id, (b.x1, b.y1, b.x2, b.y2), 1.0, 0, "person") for b in frames[f]]
        for ev in counter.update(tracks, f / fps):
            events.append({**ev, "timestamp_s": f / fps})
    return events


def in_rect(point: tuple[float, float], rect: tuple[float, float, float, float]) -> bool:
    x, y = point
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def answers_for(
    boxes: list[Box],
    line_events: list[dict[str, Any]],
    clip: Clip,
    rect: tuple[float, float, float, float],
) -> dict[str, float | None]:
    """Every question's answer from one set of boxes (ground truth or a Trackflow run).

    Unique people and peak occupancy count visible people; zone dwell uses every box, since a
    person standing in the zone is there even while occluded.
    """
    out: dict[str, float | None] = {}
    for name in ("vertical", "horizontal"):
        evs = [e for e in line_events if e["line"] == name]
        out[f"line_in:{name}"] = float(sum(e["direction"] == "in" for e in evs))
        out[f"line_out:{name}"] = float(sum(e["direction"] == "out" for e in evs))
        out[f"first_cross:{name}"] = min((e["timestamp_s"] for e in evs), default=None)
    half = clip.duration_s / 2.0
    for key, (t0, t1) in {
        "all": (0.0, clip.duration_s + 1.0),
        "first_half": (0.0, half),
        "second_half": (half, clip.duration_s + 1.0),
    }.items():
        ids = {b.track_id for b in boxes if b.visible and t0 <= b.frame / clip.fps < t1}
        out[f"unique_people:{key}"] = float(len(ids))
    visible = by_frame(boxes, visible_only=True)
    out["peak_people"] = float(max((len(v) for v in visible.values()), default=0))
    inside: dict[int, int] = defaultdict(int)
    for b in boxes:
        if in_rect(b.foot, rect):
            inside[b.track_id] += 1
    out["zone_visitors"] = float(len(inside))
    out["zone_mean_dwell_s"] = (
        float(np.mean([n / clip.fps for n in inside.values()])) if inside else None
    )
    return out


def run_answers(
    boxes: list[Box], events: list[dict[str, Any]], summary: dict[str, Any], clip: Clip, rect
) -> dict[str, float | None]:
    """Reference answers from a run, taking line totals from the run as the tools report them."""
    line_events = [e for e in events if e.get("type") == "line_crossed"]
    out = answers_for(boxes, line_events, clip, rect)
    for name, counts in summary.get("line_counts", {}).items():
        out[f"line_in:{name}"] = float(counts["in"])
        out[f"line_out:{name}"] = float(counts["out"])
    return out


def choose_geometry(clip: Clip, gt: list[Box]) -> tuple[list[CountingLine], tuple]:
    """Pick the vertical and horizontal line and the quadrant zone with the most GT traffic."""
    w, h = clip.width, clip.height

    def best(candidates: list[CountingLine]) -> CountingLine:
        return max(candidates, key=lambda ln: len(crossings(gt, [ln], clip.fps)))

    vertical = best(
        [
            CountingLine("vertical", (w * k, 0.0), (w * k, float(h)))
            for k in (0.3, 0.4, 0.5, 0.6, 0.7)
        ]
    )
    horizontal = best(
        [CountingLine("horizontal", (0.0, h * k), (float(w), h * k)) for k in (0.5, 0.6, 0.7, 0.8)]
    )
    quads = [
        (0.0, 0.0, w / 2, h / 2),
        (w / 2, 0.0, float(w), h / 2),
        (0.0, h / 2, w / 2, float(h)),
        (w / 2, h / 2, float(w), float(h)),
    ]
    rect = max(quads, key=lambda r: len({b.track_id for b in gt if in_rect(b.foot, r)}))
    return [vertical, horizontal], tuple(round(v) for v in rect)


# ------------------------------------------------------------------------------- questions


TOLERANCE = {  # pre-registered: a count is correct within max(1, 10%)
    "count": lambda truth: max(1.0, 0.1 * abs(truth)),
    "seconds": lambda truth: 1.0,
    "dwell": lambda truth: max(0.5, 0.1 * abs(truth)),
}


def question_texts(clip: Clip, lines: list[CountingLine], rect) -> dict[str, tuple[str, str]]:
    half = clip.duration_s / 2.0
    x0, y0, x1, y1 = rect
    texts = {}
    for ln in lines:
        n = ln.name
        texts[f"line_in:{n}"] = (
            f"How many people crossed the counting line `{n}` in the `in` direction?",
            "count",
        )
        texts[f"line_out:{n}"] = (
            f"How many people crossed the counting line `{n}` in the `out` direction?",
            "count",
        )
        texts[f"first_cross:{n}"] = (
            f"At what time, in seconds from the start of the video, did someone first cross the counting line `{n}` (either direction)?",
            "seconds",
        )
    texts["unique_people:all"] = ("How many different people appear in the video?", "count")
    texts["unique_people:first_half"] = (
        f"How many different people appear between 0 s and {half:.1f} s?",
        "count",
    )
    texts["unique_people:second_half"] = (
        f"How many different people appear from {half:.1f} s to the end of the video?",
        "count",
    )
    texts["peak_people"] = (
        "What is the largest number of people visible at the same time?",
        "count",
    )
    zone = (
        f"the rectangle from x={x0} to x={x1} and y={y0} to y={y1} (image pixels, origin top-left), "
        "taking each person's position as the bottom-center of their box"
    )
    texts["zone_visitors"] = (
        f"How many different people stood inside {zone} at some point?",
        "count",
    )
    texts["zone_mean_dwell_s"] = (
        f"On average, how many seconds did each person who stood inside {zone} spend inside it?",
        "dwell",
    )
    return texts


def cmd_prepare(args: argparse.Namespace) -> None:
    work: Path = args.work
    (work / "runs").mkdir(parents=True, exist_ok=True)
    trackflow = Path(sys.executable).with_name("trackflow")
    questions: list[dict[str, Any]] = []
    for name in args.clips:
        clip = load_clip(name, args.data_root)
        gt = load_ground_truth(clip)
        lines, rect = choose_geometry(clip, gt)
        run_dir = work / "runs" / name
        if not (run_dir / "summary.json").is_file():
            shutil.rmtree(run_dir, ignore_errors=True)
            cmd = [str(trackflow), "run", str(clip.seq / "img1"), "-o", str(run_dir)]
            cmd += [
                "--fps",
                f"{clip.fps:g}",
                "--no-video",
                "--vlm",
                "clip",
                "--device",
                args.device,
                *shlex.split(args.run_args),
            ]
            for ln in lines:
                (sx, sy), (ex, ey) = ln.start, ln.end
                cmd += ["--line", f"{ln.name}={sx:.0f},{sy:.0f},{ex:.0f},{ey:.0f}"]
            print(f"[{name}] recording: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True, env={**os.environ, "OMP_NUM_THREADS": "4"})
        boxes, events, summary = load_run(run_dir)
        gt_ans = answers_for(gt, crossings(gt, lines, clip.fps), clip, rect)
        ref_ans = run_answers(boxes, events, summary, clip, rect)
        for key, (text, kind) in question_texts(clip, lines, rect).items():
            if gt_ans[key] is None or ref_ans[key] is None:
                continue  # e.g. no crossing at all: the question has no defined answer
            questions.append(
                {
                    "id": f"{name}:{key}",
                    "clip": name,
                    "kind": key.split(":")[0],
                    "text": text,
                    "tolerance": kind,
                    "ground_truth": round(gt_ans[key], 3),
                    "reference": round(ref_ans[key], 3),
                }
            )
        write_frames(clip, lines, rect, work / "frames" / name)
        meta = {
            **asdict(clip),
            "seq": str(clip.seq),
            "lines": [{"name": ln.name, "start": ln.start, "end": ln.end} for ln in lines],
            "zone": list(rect),
        }
        (run_dir.parent / f"{name}.clip.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    (work / "questions.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8"
    )
    print(f"{len(questions)} questions -> {work / 'questions.jsonl'}")


def write_frames(clip: Clip, lines: list[CountingLine], rect, out: Path) -> None:
    """1 FPS JPEGs at 1280 px wide with the lines and the zone drawn, for the VLM arm."""
    out.mkdir(parents=True, exist_ok=True)
    scale = 1280 / clip.width
    for t in range(int(clip.duration_s) + 1):
        idx = min(round(t * clip.fps), clip.n_frames - 1)
        img = cv2.imread(str(clip.seq / "img1" / f"{idx + 1:06d}.jpg"))
        img = cv2.resize(img, (1280, round(clip.height * scale)))
        for ln in lines:
            p, q = (tuple(round(v * scale) for v in pt) for pt in (ln.start, ln.end))
            cv2.line(img, p, q, (0, 255, 255), 2)
            cv2.putText(
                img, ln.name, (p[0] + 6, p[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
        x0, y0, x1, y1 = (round(v * scale) for v in rect)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 128, 0), 2)
        cv2.putText(img, f"t={t}s", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"t{t:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------------------------- ask


def context_for(arm: str, clip_meta: dict[str, Any], work: Path) -> str:
    name = clip_meta["name"]
    lines = "; ".join(
        f"`{ln['name']}` from ({ln['start'][0]:.0f}, {ln['start'][1]:.0f}) to ({ln['end'][0]:.0f}, {ln['end'][1]:.0f})"
        for ln in clip_meta["lines"]
    )
    geometry = (
        f"Video: {clip_meta['width']}x{clip_meta['height']} px at {clip_meta['fps']:g} FPS, "
        f"{clip_meta['n_frames'] / clip_meta['fps']:.1f} s long; times are seconds from the start. "
        f"Counting lines (image pixels): {lines}. A crossing to the right of the direction from "
        "a line's first point to its second counts as `in`, the other way as `out`."
    )
    if arm == "mcp":
        how = f"Trackflow already tracked this video as run `{name}`; use the trackflow MCP tools."
    elif arm == "cli":
        how = (
            f"Trackflow already tracked this video; its run folder is `runs/{name}` in the current "
            "directory. Use the trackflow CLI, or read the run files with Python (pyarrow and duckdb "
            "are installed)."
        )
    else:
        frames = sorted((work / "frames" / name).glob("t*.jpg"))
        how = (
            "Frames sampled once per second, with the counting lines (yellow) and the zone (blue) "
            "drawn on them, are at:\n" + "\n".join(str(p) for p in frames) + "\n"
            "Frame tNNN.jpg shows the video at NNN seconds. Read the frames you need."
        )
    return f"{geometry}\n{how}"


def claude_command(arm: str, args: argparse.Namespace, work: Path) -> tuple[list[str], Path, dict]:
    cmd = ["claude", "-p", "--output-format", "json", "--model", args.model]
    cmd += ["--no-session-persistence", "--max-turns", str(args.max_turns)]
    env = dict(os.environ)
    if os.environ.get("ANTHROPIC_API_KEY"):
        cmd.append("--bare")
    else:
        cmd += ["--setting-sources", "project"]
    venv_bin = str(Path(sys.executable).parent)
    if arm == "mcp":
        config = {
            "mcpServers": {
                "trackflow": {
                    "command": f"{venv_bin}/trackflow",
                    "args": ["mcp", str(work / "runs")],
                }
            }
        }
        cfg = work / "mcp.json"
        cfg.write_text(json.dumps(config), encoding="utf-8")
        cmd += [
            "--tools",
            "",
            "--mcp-config",
            str(cfg),
            "--strict-mcp-config",
            "--allowedTools",
            "mcp__trackflow",
        ]
        cwd = work / "empty"
    elif arm == "cli":
        skill = (REPO / "skills" / "trackflow" / "SKILL.md").read_text(encoding="utf-8")
        cmd += [
            "--tools",
            "Bash,Read",
            "--allowedTools",
            "Bash,Read",
            "--append-system-prompt",
            skill,
        ]
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        cwd = work
    else:
        cmd += ["--tools", "Read", "--allowedTools", "Read", "--add-dir", str(work / "frames")]
        cwd = work / "empty"
    cwd.mkdir(parents=True, exist_ok=True)
    return cmd, cwd, env


ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*(-?\d+(?:\.\d+)?)")


def ask_one(q: dict[str, Any], arm: str, args: argparse.Namespace, work: Path) -> dict[str, Any]:
    meta = json.loads((work / "runs" / f"{q['clip']}.clip.json").read_text(encoding="utf-8"))
    prompt = (
        f"{context_for(arm, meta, work)}\n\nQuestion: {q['text']}\n"
        "Work it out, then end your reply with exactly one line: `ANSWER: <number>`."
    )
    cmd, cwd, env = claude_command(arm, args, work)
    record: dict[str, Any] = {
        "id": q["id"],
        "arm": arm,
        "model": args.model,
        "bare": "--bare" in cmd,
    }
    if args.dry_run:
        return {**record, "dry_run": True, "command": cmd, "cwd": str(cwd), "prompt": prompt}
    start = time.monotonic()
    proc = subprocess.run(
        cmd, input=prompt, capture_output=True, text=True, cwd=cwd, env=env, timeout=args.timeout_s
    )
    record["wall_s"] = round(time.monotonic() - start, 1)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {**record, "error": (proc.stderr or proc.stdout)[-2000:], "answer": None}
    text = out.get("result") or ""
    matches = ANSWER_RE.findall(text)
    return {
        **record,
        "answer": float(matches[-1]) if matches else None,
        "is_error": out.get("is_error"),
        "num_turns": out.get("num_turns"),
        "cost_usd": out.get("total_cost_usd"),
        "usage": out.get("usage"),
        "result_tail": text[-600:],
    }


def cmd_ask(args: argparse.Namespace) -> None:
    work: Path = args.work
    questions = [
        json.loads(line)
        for line in (work / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if args.arm == "vlm":
        questions = [
            q
            for q in questions
            if q["kind"] in VLM_KINDS and q["id"].endswith((":all", "peak_people"))
        ]
    out_path = work / f"answers_{args.arm}.jsonl"
    done = set()
    if out_path.is_file() and not args.dry_run:
        done = {
            json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines()
        }
    todo = [q for q in questions if q["id"] not in done][
        : args.limit or (1 if args.dry_run else None)
    ]
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "note: ANTHROPIC_API_KEY not set; using the logged-in account without --bare",
            file=sys.stderr,
        )
    lock = threading.Lock()

    def run(q: dict[str, Any]) -> None:
        rec = ask_one(q, args.arm, args, work)
        with lock:
            if args.dry_run:
                print(json.dumps(rec, indent=2)[:3000])
                return
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"{rec['id']}: answer={rec.get('answer')} cost=${rec.get('cost_usd')}", flush=True
            )

    with ThreadPoolExecutor(max_workers=1 if args.dry_run else args.jobs) as pool:
        list(pool.map(run, todo))


# ----------------------------------------------------------------------------------- score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def correct(answer: float | None, truth: float, kind: str) -> bool:
    return answer is not None and abs(answer - truth) <= TOLERANCE[kind](truth)


def tokens(rec: dict[str, Any]) -> int:
    u = rec.get("usage") or {}
    return sum(
        int(u.get(k) or 0)
        for k in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens",
        )
    )


def summarize(questions: dict[str, dict], recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    fid = sum(
        correct(r.get("answer"), questions[r["id"]]["reference"], questions[r["id"]]["tolerance"])
        for r in recs
    )
    acc = sum(
        correct(
            r.get("answer"), questions[r["id"]]["ground_truth"], questions[r["id"]]["tolerance"]
        )
        for r in recs
    )
    tok = sum(tokens(r) for r in recs)
    cost = sum(float(r.get("cost_usd") or 0.0) for r in recs)
    return {
        "n": n,
        "fidelity": fid / n if n else 0.0,
        "fidelity_ci": wilson(fid, n),
        "accuracy": acc / n if n else 0.0,
        "accuracy_ci": wilson(acc, n),
        "tokens_total": tok,
        "tokens_per_question": tok / n if n else 0.0,
        "tokens_per_correct_gt": tok / acc if acc else None,
        "cost_usd": round(cost, 4),
        "unanswered": sum(r.get("answer") is None for r in recs),
    }


def cmd_score(args: argparse.Namespace) -> None:
    work: Path = args.work
    questions = {
        q["id"]: q
        for q in (
            json.loads(line)
            for line in (work / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm in ("cli", "mcp", "vlm"):
        path = work / f"answers_{arm}.jsonl"
        if path.is_file():
            arms[arm] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    report: dict[str, Any] = {
        "questions": len(questions),
        "arms": {a: summarize(questions, r) for a, r in arms.items()},
    }
    if "vlm" in arms:  # token case on the matched subset only
        subset = {r["id"] for r in arms["vlm"]}
        report["matched_subset"] = {
            a: summarize(questions, [r for r in recs if r["id"] in subset])
            for a, recs in arms.items()
        }
    report["gates"] = gates(report)
    (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def gates(report: dict[str, Any]) -> dict[str, Any]:
    """The plan's pre-registered gates (plan-v3.md, S5 v0)."""
    a, b = report["arms"].get("cli"), report["arms"].get("mcp")
    out: dict[str, Any] = {}
    if a and b:
        best = max(a["fidelity"], b["fidelity"])
        out["usability"] = "pass" if best >= 0.8 else ("fix tools first" if best < 0.6 else "fail")
        cheaper = (
            b["tokens_per_question"] <= 0.5 * a["tokens_per_question"]
            and b["fidelity"] >= a["fidelity"]
        )
        out["mcp_investment"] = (
            "pass" if b["fidelity"] >= a["fidelity"] - 0.05 or cheaper else "shift to CLI + skill"
        )
    m = report.get("matched_subset", {})
    if (
        "mcp" in m
        and "vlm" in m
        and m["mcp"]["tokens_per_correct_gt"]
        and m["vlm"]["tokens_per_correct_gt"]
    ):
        ratio = m["mcp"]["tokens_per_correct_gt"] / m["vlm"]["tokens_per_correct_gt"]
        out["token_case"] = {
            "mcp_over_vlm": round(ratio, 4),
            "result": "pass" if ratio <= 0.1 else "fail",
        }
    elif "vlm" in m:
        out["token_case"] = "undefined: an arm had no correct answers on the matched subset"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work", type=Path, default=WORK_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--clips", nargs="+", default=list(CLIPS), choices=list(CLIPS))
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--run-args",
        default="",
        help='extra `trackflow run` options, e.g. "--model dfine-m-amodal --tracker nltrack"',
    )
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("ask")
    p.add_argument("--arm", required=True, choices=("cli", "mcp", "vlm"))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--timeout-s", type=float, default=600.0)
    p.add_argument(
        "--dry-run", action="store_true", help="print one command and prompt, call nothing"
    )
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("score")
    p.set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
