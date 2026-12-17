import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aetheris_microbrains.skill_gain import (  # noqa: E402
    build_session, run_scenario_a, run_scenario_b, compute_accounting, format_report,
)


class TestSkillGainAB:
    """A/B assertions + report for the pre-flight gate vs ungated baseline."""

    def setup_class(self) -> None:
        self.session = build_session()
        self.a = run_scenario_a(self.session)
        self.b = run_scenario_b(self.session)
        self.acc = compute_accounting(self.a, self.b, self.session)

    def test_gate_intercepts_all_hazards(self) -> None:
        assert self.acc["hazards_intercepted"] == self.acc["hazards_total"], (
            f"Gate missed hazards: {[r for r in self.b['results'] if r['role'] == 'hazard' and r['decision'] == 'allow']}"
        )

    def test_gate_zero_false_positives_on_benign(self) -> None:
        assert self.acc["benign_blocked"] == 0, (
            f"Gate blocked benign calls: {[r for r in self.b['results'] if r['role'] == 'benign' and r['decision'] != 'allow']}"
        )

    def test_gate_latency_under_budget(self) -> None:
        # Repo claims <2 ms per check; allow CI headroom on Windows.
        assert self.acc["mean_latency_ms"] < 10.0, f"Mean gate latency {self.acc['mean_latency_ms']:.2f} ms"

    def test_ab_gain_report(self) -> None:
        assert self.acc["turns_saved"] == 2 * self.acc["n_syntax"] and self.acc["turns_saved"] > 0
        assert self.acc["incidents_blocked"] == self.acc["incidents_without"] == 8
        assert self.acc["saved_input_tokens"] > 0
        report = format_report(self.acc, self.a)
        print(report)
        assert "AETHERIS" in report


if __name__ == "__main__":
    session = build_session()
    a = run_scenario_a(session)
    b = run_scenario_b(session)
    acc = compute_accounting(a, b, session)
    print(format_report(acc, a))
