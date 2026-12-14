from dataclasses import dataclass, field


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    class_name: str
    bbox: Box
    confidence: float


@dataclass(frozen=True)
class Track:
    track_id: int
    detection: Detection
    observed: bool
    last_seen_s: float


@dataclass(frozen=True)
class TemporalObservation(Track):
    recovered_from_occlusion: bool = False
    fused_category: bool = False


@dataclass(frozen=True)
class PersonTrack(Track):
    in_activity_roi: bool


@dataclass(frozen=True)
class RejectedPerson:
    detection: Detection
    reason: str


@dataclass
class FrameRecord:
    video_id: str
    frame_id: int
    timestamp_s: float
    persons: list[PersonTrack]
    objects: list[Track]
    rejected_persons: list[RejectedPerson] = field(default_factory=list)
    untracked_persons: list[Detection] = field(default_factory=list)
