"""Live sources cap Re-ID crops per frame; files and in-memory frames embed every person."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trackflow import Detection, TrackflowPipeline
from trackflow.reid import REID_CROPS_PER_FRAME, ReidEmbedder, reid_subset

N_PEOPLE = 100  # budget 48: every 3rd detection per frame


class _Crowd:
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return [
            Detection((4.0 * i, 10.0, 4.0 * i + 3.0, 40.0), 0.9, 0, "person")
            for i in range(N_PEOPLE)
        ]


class _UnitReid(ReidEmbedder):
    def __init__(self) -> None:
        self.backend = "osnet"

    def encode_images(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
        return [np.ones(4, dtype=np.float32) for _ in crops]


class _RecordingTracker:
    """Records which detections reached the tracker with an embedding."""

    embedding_min_confidence = 0.5
    seen: list[list[int]] = []

    def update(self, detections: list[Detection], frame_bgr: np.ndarray | None = None) -> list:
        type(self).seen.append([i for i, d in enumerate(detections) if d.embedding is not None])
        return []


def _pipeline() -> TrackflowPipeline:
    _RecordingTracker.seen = []
    return TrackflowPipeline(
        detector=_Crowd(), tracker_factory=_RecordingTracker, reid_embedder=_UnitReid()
    )


class _Camera:
    """Fake live capture: a few frames, then end of stream."""

    def __init__(self, n_frames: int) -> None:
        self.left = n_frames

    @property
    def fps(self) -> float:
        return 25.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((60, 512, 3), np.uint8)

    def close(self) -> None:
        pass


def test_live_source_embeds_a_rotating_subset(tmp_path: Path) -> None:
    pipe = _pipeline()

    def factory(source: Any, open_ms: int, read_ms: int) -> _Camera:
        return _Camera(6)

    pipe.run(
        "rtsp://fake/crowd",
        output_dir=tmp_path / "run",
        save_video=False,
        reconnect=False,
        max_frames=6,
        capture_factory=factory,
    )

    seen = _RecordingTracker.seen
    assert len(seen) >= 3
    # k-th processed frame embeds every 3rd detection from offset k % 3, so any 3 in a row
    # cover everyone, even when the stream drops frames in between.
    for k, embedded in enumerate(seen):
        assert embedded == list(range(k % 3, N_PEOPLE, 3))


def test_in_memory_frames_embed_every_person() -> None:
    pipe = _pipeline()
    list(pipe.stream([np.zeros((60, 512, 3), np.uint8)] * 3, fps=10))
    assert _RecordingTracker.seen == [list(range(N_PEOPLE))] * 3


@pytest.mark.parametrize("n", [10, REID_CROPS_PER_FRAME, 183])
def test_reid_subset_is_bounded_and_covers_everyone(n: int) -> None:
    picks = [set(reid_subset(n, rotation=r)) for r in range(4)]
    assert all(len(p) <= REID_CROPS_PER_FRAME for p in picks)
    assert set().union(*picks) == set(range(n))
