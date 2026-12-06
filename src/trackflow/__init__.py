"""Trackflow — Modern real-time people & object tracking toolkit."""

from __future__ import annotations

from trackflow.boosttrack import BoostTracker
from trackflow.detector import Detector, OnnxDetrDetector, create_detector
from trackflow.homography import DwellZone, FloorplanHomography
from trackflow.lines import CountingLine
from trackflow.mask_fallback import (
    MaskFallbackConfig,
    MaskFallbackResolver,
    MaskFallbackStats,
    MaskPropagator,
    Sam3MaskPropagator,
)
from trackflow.models import (
    MASK_REGISTRY,
    MODEL_REGISTRY,
    REID_REGISTRY,
    VLM_REGISTRY,
    MaskModelSpec,
    ModelSpec,
)
from trackflow.multicam import (
    CAMERA_TRACKS_SCHEMA,
    WORLD_TRACKS_SCHEMA,
    CameraSpec,
    MultiCameraPipeline,
    MultiCameraSummary,
    WorldFusionTracker,
    WorldObservation,
    WorldTrack,
)
from trackflow.nltrack import NonLinearTracker
from trackflow.ocsort import OcSortTracker
from trackflow.pipeline import TrackflowPipeline
from trackflow.postprocess import (
    PostprocessResult,
    StreamingPostprocessor,
    postprocess_records,
    postprocess_tracks_array,
)
from trackflow.privacy import PrivacyAnonymizer
from trackflow.reid import ReidEmbedder, TrackCardIndex, VlmEmbedder
from trackflow.streaming import (
    STREAM_PARQUET_SCHEMA,
    RollingObservationWriter,
    StreamFrame,
    StreamHealth,
    StreamSupervisor,
)
from trackflow.tracker import (
    TRACKER_NAMES,
    BotSortTracker,
    ByteTracker,
    Tracker,
    create_tracker,
)
from trackflow.types import (
    Detection,
    FrameResult,
    HomographyPoint,
    RunSummary,
    Track,
    TrackCard,
)

__version__ = "0.10.0"

__all__ = [
    "__version__",
    "BoostTracker",
    "BotSortTracker",
    "ByteTracker",
    "CAMERA_TRACKS_SCHEMA",
    "CameraSpec",
    "CountingLine",
    "Detection",
    "Detector",
    "DwellZone",
    "FloorplanHomography",
    "FrameResult",
    "HomographyPoint",
    "MASK_REGISTRY",
    "MODEL_REGISTRY",
    "MaskFallbackConfig",
    "MaskFallbackResolver",
    "MaskFallbackStats",
    "MaskModelSpec",
    "MaskPropagator",
    "ModelSpec",
    "MultiCameraPipeline",
    "MultiCameraSummary",
    "NonLinearTracker",
    "OcSortTracker",
    "OnnxDetrDetector",
    "PostprocessResult",
    "PrivacyAnonymizer",
    "REID_REGISTRY",
    "ReidEmbedder",
    "RollingObservationWriter",
    "RunSummary",
    "STREAM_PARQUET_SCHEMA",
    "Sam3MaskPropagator",
    "StreamFrame",
    "StreamHealth",
    "StreamSupervisor",
    "StreamingPostprocessor",
    "Track",
    "TrackCard",
    "TRACKER_NAMES",
    "TrackCardIndex",
    "TrackflowPipeline",
    "Tracker",
    "VLM_REGISTRY",
    "VlmEmbedder",
    "WORLD_TRACKS_SCHEMA",
    "WorldFusionTracker",
    "WorldObservation",
    "WorldTrack",
    "create_detector",
    "create_tracker",
    "postprocess_records",
    "postprocess_tracks_array",
]
