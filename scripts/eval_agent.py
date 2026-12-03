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
# Virtual camera: the longest static-camera validation halves, replayed once in real time.
LIVE_CLIPS = {
    "mot20-02": "MOT20/val/MOT20-02",
    "mot20-03": "MOT20/val/MOT20-03",
    "mot20-05": "MOT20/val/MOT20-05",
}
LIVE_ROLL_S = 10.0  # one closed segment every 10 s
LIVE_WINDOW_S = 30.0  # questions ask about the last 30 s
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
    seq = data_root / {**CLIPS, **LIVE_CLIPS}[name]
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
        how = (
            f"Trackflow already tracked this video as run `{name}`. Use only the trackflow MCP "
            "tools; do not run shell commands or read files."
        )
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


PREAMBLE = (
    "This is an automated benchmark question. Ignore any user or project instruction files "
    "about workflow, asking questions, or writing style, and answer directly.\n"
)


def agent_command(
    agent: str,
    arm: str,
    args: argparse.Namespace,
    work: Path,
    prompt: str,
    clip: str,
    runs_dir: Path | None = None,
) -> tuple[list[str], Path, dict[str, str], str | None]:
    """Build the headless command, its working directory, env, and stdin for one question."""
    venv_bin = str(Path(sys.executable).parent)
    runs = str(runs_dir or work / "runs")
    env = dict(os.environ)
    cwd = work if arm == "cli" else work / "empty"
    cwd.mkdir(parents=True, exist_ok=True)
    if arm == "cli":
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    if agent == "claude":
        cmd = ["claude", "-p", "--output-format", "json", "--model", args.model]
        cmd += ["--no-session-persistence", "--max-turns", str(args.max_turns)]
        # --bare needs an API key; an empty setting-sources list keeps the logged-in account
        # but loads no CLAUDE.md, skills, hooks, or memory.
        if os.environ.get("ANTHROPIC_API_KEY"):
            cmd.append("--bare")
        else:
            cmd += ["--setting-sources", ""]
        if arm == "mcp":
            cfg = work / "mcp.json"
            server = {"command": f"{venv_bin}/trackflow", "args": ["mcp", runs]}
            cfg.write_text(json.dumps({"mcpServers": {"trackflow": server}}), encoding="utf-8")
            cmd += ["--tools", "", "--mcp-config", str(cfg), "--strict-mcp-config"]
            cmd += ["--allowedTools", "mcp__trackflow"]
        elif arm == "cli":
            skill = (REPO / "skills" / "trackflow" / "SKILL.md").read_text(encoding="utf-8")
            cmd += ["--tools", "Bash,Read", "--allowedTools", "Bash,Read"]
            cmd += ["--append-system-prompt", skill]
        else:
            cmd += ["--tools", "Read", "--allowedTools", "Read", "--add-dir", str(work / "frames")]
        return cmd, cwd, env, prompt
    # Codex has no switch to skip ~/.codex/AGENTS.md or its shell tool; the prompt preamble and
    # the recorded shell-call count cover both.
    cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config"]
    cmd += ["--skip-git-repo-check", "-s", "read-only", "-m", args.model, "-C", str(cwd)]
    if args.effort:
        cmd += ["-c", f"model_reasoning_effort={args.effort}"]
    if arm == "mcp":
        cmd += ["-c", f'mcp_servers.trackflow.command="{venv_bin}/trackflow"']
        cmd += ["-c", f'mcp_servers.trackflow.args=["mcp", "{runs}"]']
        # exec has no one to approve MCP calls; approve this read-only server's tools only
        cmd += ["-c", 'mcp_servers.trackflow.default_tools_approval_mode="approve"']
    elif arm == "cli":
        cmd += ["-c", "shell_environment_policy.inherit=all"]
    cmd.append(prompt)
    if arm == "vlm":
        for frame in sorted((work / "frames" / clip).glob("t*.jpg")):
            cmd += ["-i", str(frame)]
    return cmd, cwd, env, ""  # empty stdin: exec otherwise waits for more input


ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*(-?\d+(?:\.\d+)?)")


def parse_claude(stdout: str) -> dict[str, Any]:
    out = json.loads(stdout)
    u = out.get("usage") or {}
    cached = int(u.get("cache_read_input_tokens") or 0)
    inp = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
    return {
        "text": out.get("result") or "",
        "is_error": out.get("is_error"),
        "num_turns": out.get("num_turns"),
        "cost_usd": out.get("total_cost_usd"),  # API list price; notional on a subscription
        "tokens": {
            "input": inp + cached,
            "cached_input": cached,
            "output": int(u.get("output_tokens") or 0),
        },
    }


def parse_codex(stdout: str) -> dict[str, Any]:
    text, usage, shell_calls, mcp_calls, errors = "", {}, 0, 0, []
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = ev.get("item") or {}
        if ev.get("type") == "item.completed":
            if item.get("type") == "agent_message":
                text = item.get("text") or text
            elif item.get("type") == "command_execution":
                shell_calls += 1
            elif item.get("type") == "mcp_tool_call":
                mcp_calls += 1
        elif ev.get("type") == "turn.completed":
            usage = ev.get("usage") or usage
        elif ev.get("type") in ("error", "turn.failed"):
            errors.append(json.dumps(ev)[:300])
    return {
        "text": text,
        "is_error": bool(errors) and not text,
        "errors": errors,
        "shell_calls": shell_calls,
        "mcp_calls": mcp_calls,
        "cost_usd": None,  # Codex on a ChatGPT plan reports no price: unknown, not 0
        "tokens": {
            "input": int(usage.get("input_tokens") or 0),  # includes cached input
            "cached_input": int(usage.get("cached_input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
        },
    }


def ask_one(q: dict[str, Any], args: argparse.Namespace, work: Path) -> dict[str, Any]:
    meta = json.loads((work / "runs" / f"{q['clip']}.clip.json").read_text(encoding="utf-8"))
    prompt = (
        f"{PREAMBLE}{context_for(args.arm, meta, work)}\n\nQuestion: {q['text']}\n"
        "Work it out, then end your reply with exactly one line: `ANSWER: <number>`."
    )
    cmd, cwd, env, stdin = agent_command(args.agent, args.arm, args, work, prompt, q["clip"])
    record: dict[str, Any] = {
        "id": q["id"],
        "arm": args.arm,
        "agent": args.agent,
        "model": args.model,
        "effort": args.effort or "default",
    }
    if args.dry_run:
        return {**record, "dry_run": True, "command": cmd, "cwd": str(cwd), "prompt": prompt}
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            text=True,
            cwd=cwd,
            env=env,
            timeout=args.timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {**record, "wall_s": args.timeout_s, "error": "timeout", "answer": None}
    record["wall_s"] = round(time.monotonic() - start, 1)
    try:
        parsed = parse_claude(proc.stdout) if args.agent == "claude" else parse_codex(proc.stdout)
    except json.JSONDecodeError:
        return {**record, "error": (proc.stderr or proc.stdout)[-2000:], "answer": None}
    text = parsed.pop("text")
    matches = ANSWER_RE.findall(text)
    return {
        **record,
        **parsed,
        "answer": float(matches[-1]) if matches else None,
        "result_tail": text[-600:],
    }


def answers_path(work: Path, arm: str, agent: str, model: str) -> Path:
    return work / "answers" / f"{arm}__{agent}__{model}.jsonl"


def cmd_ask(args: argparse.Namespace) -> None:
    work: Path = args.work
    questions = [
        json.loads(line)
        for line in (work / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if args.arm == "vlm" and not args.all_questions:
        questions = [
            q
            for q in questions
            if q["kind"] in VLM_KINDS and q["id"].endswith((":all", "peak_people"))
        ]
    if args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]
    out_path = answers_path(work, args.arm, args.agent, args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.is_file() and not args.dry_run:
        done = {
            json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines()
        }
    todo = [q for q in questions if q["id"] not in done][
        : args.limit or (1 if args.dry_run else None)
    ]
    lock = threading.Lock()

    def run(q: dict[str, Any]) -> None:
        rec = ask_one(q, args, work)
        with lock:
            if args.dry_run:
                print(json.dumps(rec, indent=2)[:3000])
                return
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"{args.agent}/{args.model}/{args.arm} {rec['id']}: answer={rec.get('answer')} "
                f"tokens={rec.get('tokens')} wall={rec.get('wall_s')}s",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=1 if args.dry_run else args.jobs) as pool:
        list(pool.map(run, todo))


# ------------------------------------------------------------------------------------ live


class ReplayCapture:
    """Plays a clip's frames at their native rate, like a camera; ends after the last frame."""

    def __init__(self, clip: Clip) -> None:
        self.clip = clip
        self.t0: float | None = None  # monotonic time of the first frame
        self._next = 0
        self._lock = threading.Lock()

    def video_time(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def __call__(self, source: Any, open_ms: int, read_ms: int) -> Any:
        parent = self

        class _Handle:
            fps = parent.clip.fps

            def read(self) -> tuple[bool, np.ndarray | None]:
                with parent._lock:
                    k = parent._next
                    if k >= parent.clip.n_frames:
                        return False, None
                    parent._next += 1
                    if parent.t0 is None:
                        parent.t0 = time.monotonic()
                delay = parent.t0 + k / parent.clip.fps - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                img = cv2.imread(str(parent.clip.seq / "img1" / f"{k + 1:06d}.jpg"))
                return img is not None, img

            def close(self) -> None:
                pass

        return _Handle()


def window_counts(events: list[dict[str, Any]], line: str, t0: float, t1: float) -> dict[str, int]:
    evs = [
        e
        for e in events
        if e.get("type") == "line_crossed" and e["line"] == line and t0 <= e["timestamp_s"] < t1
    ]
    return {d: sum(e["direction"] == d for e in evs) for d in ("in", "out")}


def closed_events(run_dir: Path) -> list[dict[str, Any]]:
    """Every event in the run's closed segments: what the MCP server can see right now."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for rel in manifest.get("segments", {}).get("events", []):
        path = run_dir / rel
        if path.is_file():
            rows += [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return rows


def cmd_live(args: argparse.Namespace) -> None:
    """Virtual camera: replay each clip in real time as a rolling live run and ask mid-run."""
    from trackflow.pipeline import TrackflowPipeline

    live_dir: Path = args.work / "live"
    runs_dir = live_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = live_dir / "answers.jsonl"
    models = [tuple(m.split(":", 1)) for m in args.models]  # agent:model
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=len(models) * 2)
    for name in args.clips:
        clip = load_clip(name, args.data_root)
        gt = load_ground_truth(clip)
        lines, _rect = choose_geometry(clip, gt)
        vertical = next(ln for ln in lines if ln.name == "vertical")
        run_dir = runs_dir / name
        shutil.rmtree(run_dir, ignore_errors=True)
        capture = ReplayCapture(clip)
        pipe = TrackflowPipeline(
            model=args.model_preset,
            threshold=args.threshold,
            tracker="nltrack",
            reid="vit-tiny",
            device=args.device,
            lines=lines,
        )
        result: dict[str, Any] = {}

        def record(pipe=pipe, capture=capture, run_dir=run_dir, clip=clip, result=result) -> None:
            result["summary"] = pipe.run(
                f"rtsp://replay.local/{clip.name}",
                output_dir=run_dir,
                save_video=False,
                roll_seconds=LIVE_ROLL_S,
                max_duration_s=clip.duration_s + 1.0,
                capture_factory=capture,
            )

        recorder = threading.Thread(target=record, daemon=True)
        recorder.start()
        meta = {
            "name": name,
            "width": clip.width,
            "height": clip.height,
            "fps": clip.fps,
            "n_frames": clip.n_frames,
            "lines": [{"name": ln.name, "start": ln.start, "end": ln.end} for ln in lines],
        }
        futures = []
        # One question time per 10 s slot from 30 s on, at a seeded random offset inside the
        # slot, so asks do not line up with roll boundaries.
        rng = np.random.default_rng(args.seed + sum(map(ord, name)))
        slots = np.arange(LIVE_WINDOW_S, clip.duration_s - 1.0, 10.0)
        ask_times = [t for t in slots + rng.uniform(0.0, 10.0, len(slots)) if t < clip.duration_s]
        for t_ask in ask_times:
            while capture.video_time() < t_ask:
                time.sleep(0.2)
            snapshot = window_counts(
                closed_events(run_dir), vertical.name, t_ask - LIVE_WINDOW_S, t_ask
            )
            for direction in ("in", "out"):
                for agent, model in models:
                    q = {
                        "clip": name,
                        "t_ask": float(t_ask),
                        "direction": direction,
                        "ref_closed": snapshot[direction],
                    }
                    futures.append(
                        pool.submit(ask_live, q, meta, agent, model, args, runs_dir, out_path, lock)
                    )
        recorder.join()
        for f in futures:
            f.result()
        print(f"[{name}] recorded and asked {len(futures)} live questions", flush=True)
    pool.shutdown()
    score_live(args, live_dir)


def ask_live(
    q: dict[str, Any],
    meta: dict[str, Any],
    agent: str,
    model: str,
    args: argparse.Namespace,
    runs_dir: Path,
    out_path: Path,
    lock: threading.Lock,
) -> None:
    t1 = q["t_ask"]
    t0 = t1 - LIVE_WINDOW_S
    line = meta["lines"][0]
    prompt = (
        f"{PREAMBLE}Video: {meta['width']}x{meta['height']} px. Counting line `{line['name']}` "
        f"from ({line['start'][0]:.0f}, {line['start'][1]:.0f}) to ({line['end'][0]:.0f}, "
        f"{line['end'][1]:.0f}) in image pixels; a crossing to the right of the direction from "
        "the first point to the second counts as `in`, the other way as `out`.\n"
        f"Trackflow is tracking this camera live as run `{meta['name']}`. The run has been "
        f"recording for {t1:.0f} s; event timestamps are seconds since it started. Use only the "
        "trackflow MCP tools; do not run shell commands or read files.\n\n"
        f"Question: How many people crossed the counting line `{line['name']}` in the "
        f"`{q['direction']}` direction between {t0:.0f} s and {t1:.0f} s?\n"
        "Work it out, then end your reply with exactly one line: `ANSWER: <number>`."
    )
    ask_args = argparse.Namespace(**{**vars(args), "model": model, "agent": agent, "effort": ""})
    cmd, cwd, env, stdin = agent_command(
        agent, "mcp", ask_args, args.work, prompt, q["clip"], runs_dir=runs_dir
    )
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            text=True,
            cwd=cwd,
            env=env,
            timeout=args.timeout_s,
        )
        parsed = parse_claude(proc.stdout) if agent == "claude" else parse_codex(proc.stdout)
        text = parsed.pop("text")
        matches = ANSWER_RE.findall(text)
        rec = {**q, "agent": agent, "model": model, **parsed}
        rec["answer"] = float(matches[-1]) if matches else None
        rec["result_tail"] = text[-400:]
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        rec = {**q, "agent": agent, "model": model, "answer": None, "error": str(exc)[:300]}
    rec["wall_s"] = round(time.monotonic() - start, 1)
    with lock:
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"live {q['clip']} t={t1:.0f} {q['direction']} {agent}/{model}: "
            f"answer={rec.get('answer')} closed_ref={q['ref_closed']}",
            flush=True,
        )


def score_live(args: argparse.Namespace, live_dir: Path) -> None:
    """Add the finished-run reference and ground truth, then apply the S1b gate."""
    recs = [
        json.loads(x) for x in (live_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for r in recs:
        if r["clip"] not in cache:
            clip = load_clip(r["clip"], args.data_root)
            gt = load_ground_truth(clip)
            lines, _ = choose_geometry(clip, gt)
            final = json.loads(
                (live_dir / "runs" / r["clip"] / "manifest.json").read_text(encoding="utf-8")
            )
            assert not final.get("live"), f"{r['clip']} run did not finish"
            cache[r["clip"]] = (
                closed_events(live_dir / "runs" / r["clip"]),
                crossings(gt, lines, clip.fps),
            )
        run_events, gt_events = cache[r["clip"]]
        t0, t1 = r["t_ask"] - LIVE_WINDOW_S, r["t_ask"]
        r["ref_full"] = window_counts(run_events, "vertical", t0, t1)[r["direction"]]
        r["ground_truth"] = window_counts(gt_events, "vertical", t0, t1)[r["direction"]]
    by_question = {(r["clip"], r["t_ask"], r["direction"]): r for r in recs}
    lag_caused = sum(
        not correct(r["ref_closed"], r["ground_truth"], "count")
        and correct(r["ref_full"], r["ground_truth"], "count")
        for r in by_question.values()
    )
    per_model: dict[str, dict[str, Any]] = {}
    for key in sorted({f"{r['agent']}__{r['model']}" for r in recs}):
        rs = [r for r in recs if f"{r['agent']}__{r['model']}" == key]
        n = len(rs)
        # Wrong vs ground truth although the finished run was right, and below the finished
        # run's count: the agent read the window before its last segment closed.
        stale = sum(
            r.get("answer") is not None
            and not correct(r["answer"], r["ground_truth"], "count")
            and correct(r["ref_full"], r["ground_truth"], "count")
            and r["answer"] < r["ref_full"]
            for r in rs
        )
        per_model[key] = {
            "stale_misses": stale,
            "stale_share": stale / n if n else 0.0,
            "matches_finished_run": sum(
                correct(r.get("answer"), r["ref_full"], "count") for r in rs
            )
            / n,
            "n": n,
            "fidelity_vs_visible_data": sum(
                correct(r.get("answer"), r["ref_closed"], "count") for r in rs
            )
            / n,
            "accuracy_vs_ground_truth": sum(
                correct(r.get("answer"), r["ground_truth"], "count") for r in rs
            )
            / n,
            "tokens_per_question": sum(tokens(r) for r in rs) / n,
            "cost_usd": None
            if any(r.get("cost_usd") is None for r in rs)
            else round(sum(r["cost_usd"] for r in rs), 4),
        }
    report = {
        "questions": len(by_question),
        "roll_seconds": LIVE_ROLL_S,
        "window_seconds": LIVE_WINDOW_S,
        "lag_caused_misses": lag_caused,
        "lag_caused_share": lag_caused / len(by_question) if by_question else 0.0,
        "data_gate_note": "lag_caused_* use the data visible at the ask instant; the S1b gate "
        "uses agent-level stale misses (agents read the data seconds later)",
        "s1b_gate_data_level": "build the per-event cursor"
        if by_question and lag_caused / len(by_question) >= 0.2
        else "roll freshness is enough",
        "per_model": per_model,
    }
    worst = max((m["stale_share"] for m in per_model.values()), default=0.0)
    report["s1b_gate"] = (
        "build the per-event cursor" if worst >= 0.2 else "roll freshness is enough"
    )
    (live_dir / "answers_scored.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8"
    )
    (live_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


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
    t = rec.get("tokens") or {}
    return int(t.get("input") or 0) + int(t.get("output") or 0)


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
    costs = [r.get("cost_usd") for r in recs]
    return {
        "n": n,
        "fidelity": fid / n if n else 0.0,
        "fidelity_ci": wilson(fid, n),
        "accuracy": acc / n if n else 0.0,
        "accuracy_ci": wilson(acc, n),
        "tokens_total": tok,
        "tokens_per_question": tok / n if n else 0.0,
        "tokens_per_correct_gt": tok / acc if acc else None,
        "cost_usd": None if any(c is None for c in costs) else round(sum(costs), 4),
        "cost_per_correct_gt": (
            None if any(c is None for c in costs) or not acc else round(sum(costs) / acc, 4)
        ),
        "unanswered": sum(r.get("answer") is None for r in recs),
        "errors": sum(bool(r.get("error") or r.get("is_error")) for r in recs),
        "shell_calls_in_mcp_arm": sum(r.get("shell_calls", 0) for r in recs if r["arm"] == "mcp"),
        "median_wall_s": float(np.median([r.get("wall_s") or 0 for r in recs])) if recs else 0.0,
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
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((work / "answers").glob("*.jsonl")):
        groups[path.stem] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
    report: dict[str, Any] = {
        "questions": len(questions),
        "runs": {k: summarize(questions, v) for k, v in groups.items()},
    }
    subset = {
        q
        for q in questions
        if questions[q]["kind"] in VLM_KINDS and (q.endswith(":all") or q.endswith("peak_people"))
    }
    report["matched_subset"] = {
        k: summarize(questions, [r for r in v if r["id"] in subset]) for k, v in groups.items()
    }
    report["gates"] = gates(report)
    (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"runs": report["runs"], "gates": report["gates"]}, indent=2))


def gates(report: dict[str, Any]) -> dict[str, Any]:
    """The plan's pre-registered gates (plan-v3.md, S5 v0), per agent and model."""
    out: dict[str, Any] = {}
    runs, matched = report["runs"], report["matched_subset"]
    models = {k.split("__", 1)[1] for k in runs}
    for m in sorted(models):
        a, b, v = runs.get(f"cli__{m}"), runs.get(f"mcp__{m}"), matched.get(f"vlm__{m}")
        g: dict[str, Any] = {}
        if a and b:
            best = max(a["fidelity"], b["fidelity"])
            g["usability"] = (
                "pass" if best >= 0.8 else ("fix tools first" if best < 0.6 else "fail")
            )
            cheaper = (
                b["tokens_per_question"] <= 0.5 * a["tokens_per_question"]
                and b["fidelity"] >= a["fidelity"]
            )
            g["mcp_investment"] = (
                "pass" if b["fidelity"] >= a["fidelity"] - 0.05 or cheaper else "shift to CLI"
            )
        mb = matched.get(f"mcp__{m}")
        if mb and v:
            if mb["tokens_per_correct_gt"] and v["tokens_per_correct_gt"]:
                ratio = mb["tokens_per_correct_gt"] / v["tokens_per_correct_gt"]
                g["token_case"] = {
                    "mcp_over_vlm": round(ratio, 4),
                    "result": "pass" if ratio <= 0.1 else "fail",
                }
            else:
                g["token_case"] = "undefined: no correct answers in one arm on the matched subset"
        out[m] = g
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
    p.add_argument("--agent", default="claude", choices=("claude", "codex"))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="", help="Codex reasoning effort; empty = model default")
    p.add_argument("--only", nargs="*", default=[], help="question ids to ask")
    p.add_argument(
        "--all-questions",
        action="store_true",
        help="ask the vlm arm all questions, not only the matched counting subset",
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--timeout-s", type=float, default=600.0)
    p.add_argument(
        "--dry-run", action="store_true", help="print one command and prompt, call nothing"
    )
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("live", help="virtual camera: replay clips live and ask mid-run")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--clips", nargs="+", default=list(LIVE_CLIPS), choices=list(LIVE_CLIPS))
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "claude:claude-opus-5-5",
            "claude:claude-sonnet-5-5",
            "claude:claude-haiku-5-5",
            "codex:gpt-6.2-astra",
        ],
        help="agent:model pairs asked the same live questions at the same moment",
    )
    p.add_argument("--seed", type=int, default=0, help="seed for the random ask offsets")
    p.add_argument("--model-preset", default="dfine-m-amodal")
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--device", default="coreml")
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--timeout-s", type=float, default=600.0)
    p.set_defaults(func=cmd_live)
    p = sub.add_parser("score")
    p.set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
