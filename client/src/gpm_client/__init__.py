"""Client SDK for a GPM pool.

An app knows one URL, one API key, and the contract in docs/spec/app-contract.md. Waiting for
capacity is the default behaviour — an app opts *out*, not in.
"""

from .client import (
    AsyncPoolClient,
    Enhanced,
    Pictures,
    PoolClient,
    Prediction,
    Ranked,
    Ranking,
    ReadAs,
    Reply,
    Sound,
    Speech,
    Transcript,
    image_part,
    picture_seed,
)
from .errors import (
    ClientRefInUse,
    ContentRefused,
    PoolAuthError,
    PoolError,
    PoolOptionNotHonoured,
    PoolRequestError,
    PoolStreamInterrupted,
    PoolUnavailable,
    VideoFailed,
    VideoWaitTimedOut,
)
from .localcache import LocalAnswers
from .retry import RetryPolicy
from .transport import (
    AsyncCachedTransport,
    AsyncPoolTransport,
    CachedTransport,
    PoolTransport,
    async_pool_transport,
    pool_transport,
    stream_cost,
)
from .video import (
    Frame,
    VideoAnswer,
    VideoUnreadable,
    clip_part,
    clip_question,
    frame_times,
    video_frames,
    video_question,
    video_sound,
)
from .video_jobs import VideoClip, VideoJob
from .workloads import Workload, WorkloadProvisioner, WorkloadRefused, serving_plan_schema

__all__ = [
    "Frame",
    "VideoAnswer",
    "VideoClip",
    "VideoFailed",
    "VideoJob",
    "VideoUnreadable",
    "VideoWaitTimedOut",
    "clip_part",
    "clip_question",
    "frame_times",
    "video_frames",
    "video_question",
    "video_sound",
    "AsyncCachedTransport",
    "AsyncPoolClient",
    "Enhanced",
    "AsyncPoolTransport",
    "CachedTransport",
    "ClientRefInUse",
    "ContentRefused",
    "LocalAnswers",
    "PoolAuthError",
    "PoolClient",
    "Pictures",
    "picture_seed",
    "Prediction",
    "PoolError",
    "PoolOptionNotHonoured",
    "PoolRequestError",
    "PoolStreamInterrupted",
    "PoolTransport",
    "PoolUnavailable",
    "Ranked",
    "Ranking",
    "ReadAs",
    "Reply",
    "Sound",
    "Speech",
    "RetryPolicy",
    "Transcript",
    "Workload",
    "WorkloadProvisioner",
    "WorkloadRefused",
    "async_pool_transport",
    "image_part",
    "pool_transport",
    "stream_cost",
    "serving_plan_schema",
]

CONTRACT_VERSION = "1"
