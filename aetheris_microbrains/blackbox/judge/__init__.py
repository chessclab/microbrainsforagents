"""Judge: eval suites, declarative gate graphs and reward-hacking detectors."""

from .detectors import (
    Detector,
    EvalBypassDetector,
    Finding,
    ResourceAbuseDetector,
    RetryStormDetector,
    RewardHackingDetector,
    TestTamperingDetector,
    UnbackedSuccessDetector,
    default_detectors,
    inspect_all,
)
from .gates import GateDecision, GateGraph, GateSpec
from .prediction import CalibrationReport, PredictionPair, calibration_report, extract_predictions, score_run
from .redteam import Attack, AttackResult, RedTeamReport, default_attacks, run_redteam
from .suites import Case, CaseResult, Suite, SuiteResult, run_suite

__all__ = [
    "Attack",
    "AttackResult",
    "CalibrationReport",
    "Case",
    "CaseResult",
    "Detector",
    "EvalBypassDetector",
    "Finding",
    "GateDecision",
    "GateGraph",
    "GateSpec",
    "PredictionPair",
    "RedTeamReport",
    "ResourceAbuseDetector",
    "RetryStormDetector",
    "RewardHackingDetector",
    "Suite",
    "SuiteResult",
    "TestTamperingDetector",
    "UnbackedSuccessDetector",
    "calibration_report",
    "default_attacks",
    "default_detectors",
    "extract_predictions",
    "inspect_all",
    "run_redteam",
    "run_suite",
    "score_run",
]
