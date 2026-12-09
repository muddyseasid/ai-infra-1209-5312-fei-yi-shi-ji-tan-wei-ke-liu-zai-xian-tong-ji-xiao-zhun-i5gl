"""Night-market crowd-flow replay with checkpoint resume, idempotent chunks,
immutable guide snapshots, late-withdrawal handling, and adaptive checkpoint
tradeoff logging.

Public facade (DAG boundary for the ``flow_replay`` subpackage):
"""

from .benchmark import run_replay_benchmark
from .checkpoint_policy import CheckpointPlanner
from .contracts import (
    BOOTH_CLOSED,
    BOOTH_OPEN,
    BOOTH_WITHDRAWN,
    CHUNK_CONTENT_MISMATCH,
    CHUNK_DUPLICATE,
    REPLAY_INTERRUPTED,
    ChunkConflictError,
    ChunkReceipt,
    CalibrationScore,
    CountdownEntry,
    FlowRecord,
    GuideSnapshot,
    PolicyDecision,
    ReplayConfig,
    ReplayInterrupted,
    ReplayReport,
    chunk_key,
)
from .flow_data import (
    GeneratedDataset,
    generate_flow_dataset,
    group_records_into_chunks,
    iter_jsonl_records,
    load_schedule_for_source,
    read_chunk_records,
)
from .flow_state import ReplayState, build_config_state
from .flow_store import FlowReplayStore
from .service import FlowReplayService
from .verification import run_fault_replay_scenario, run_fuzz_trials

# Descriptive alias for callers that think of the subsystem as an engine.
FlowReplayEngine = FlowReplayService

__all__ = [
    # service / store
    "FlowReplayService",
    "FlowReplayEngine",
    "FlowReplayStore",
    "ReplayState",
    "build_config_state",
    "CheckpointPlanner",
    # contracts
    "ReplayConfig",
    "ReplayReport",
    "FlowRecord",
    "ChunkReceipt",
    "GuideSnapshot",
    "CountdownEntry",
    "CalibrationScore",
    "PolicyDecision",
    "ChunkConflictError",
    "ReplayInterrupted",
    "chunk_key",
    # constants / codes
    "BOOTH_OPEN",
    "BOOTH_WITHDRAWN",
    "BOOTH_CLOSED",
    "CHUNK_DUPLICATE",
    "CHUNK_CONTENT_MISMATCH",
    "REPLAY_INTERRUPTED",
    # data + verification + benchmark
    "GeneratedDataset",
    "generate_flow_dataset",
    "group_records_into_chunks",
    "iter_jsonl_records",
    "load_schedule_for_source",
    "read_chunk_records",
    "run_fault_replay_scenario",
    "run_fuzz_trials",
    "run_replay_benchmark",
]
