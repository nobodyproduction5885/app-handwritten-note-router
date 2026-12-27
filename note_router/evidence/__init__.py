"""Transport-neutral Capture Evidence draft v0; no capture or delivery side effects."""

from .contract import (
    CONTRACT_VERSION,
    ContractError,
    EvidenceFragment,
    Interpretation,
    ProcessingRequest,
    ProcessingResult,
    SourceRef,
    load_request,
    load_result,
    validate_evidence_fragment,
    validate_interpretation,
    validate_request,
    validate_result,
    validate_source_ref,
)
from .processor import process_semantic_interpretation
from .grouping import GROUPING_RULESET_VERSION, GroupSuggestion, suggest_fragment_groups
from .pilot import (
    GroupingPilotError, PILOT_REPORT_VERSION, PILOT_TRUTH_VERSION,
    evaluate_grouping_pilot,
)
from .capabilities import (
    CAPABILITY_OWNERS, PLAN_VERSION, CapabilityPlan, CapabilityPlanError,
    CapabilityStep, plan_capture_capabilities,
)
from .sessions import (
    SESSION_VERSION, MAX_SESSION_BYTES, CaptureSessionError,
    make_capture_session, validate_capture_session, bind_semantic_handoff,
    load_capture_session,
)
from .session_files import (
    SessionCheckpointError, save_capture_session_checkpoint,
    load_capture_session_checkpoint, inspect_capture_session_checkpoint,
)

__all__ = [
    "CONTRACT_VERSION", "ContractError", "EvidenceFragment", "Interpretation",
    "ProcessingRequest", "ProcessingResult", "SourceRef", "load_request", "load_result",
    "validate_evidence_fragment", "validate_interpretation", "validate_request",
    "validate_result", "validate_source_ref", "process_semantic_interpretation",
    "GROUPING_RULESET_VERSION", "GroupSuggestion", "suggest_fragment_groups",
    "GroupingPilotError", "PILOT_REPORT_VERSION", "PILOT_TRUTH_VERSION",
    "evaluate_grouping_pilot",
    "CAPABILITY_OWNERS", "PLAN_VERSION", "CapabilityPlan",
    "CapabilityPlanError", "CapabilityStep", "plan_capture_capabilities",
    "SESSION_VERSION", "MAX_SESSION_BYTES", "CaptureSessionError",
    "make_capture_session", "validate_capture_session", "bind_semantic_handoff",
    "load_capture_session",
    "SessionCheckpointError", "save_capture_session_checkpoint",
    "load_capture_session_checkpoint", "inspect_capture_session_checkpoint",
]
