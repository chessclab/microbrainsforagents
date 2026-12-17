from copy import deepcopy
import pytest
from aetheris_microbrains.world import coverage, simulation, evidence, cli


@pytest.mark.parametrize("robot", ["go2", "panda"])
def test_inventory(tmp_path, robot):
    path = simulation.fixtures(tmp_path / robot, robot, 1, 120, "analytical")
    raw = path.read_bytes()
    result = coverage.report(path, robot)
    assert cli.main(["coverage", "--manifest", str(path), "--scenario", robot]) == 0
    assert raw == path.read_bytes()
    assert result["counts"]["classified"] == 3
    assert result["feasible"] == (6 if robot == "panda" else 2)
    if robot == "go2":
        metrics = result["traces"][0]["metrics"]
        assert metrics["first_difference"]["tick"] == 21
        assert (
            metrics["action_differences"] == 29
            and metrics["intervention_disagreements"] == 23
        )
    _, _, groups = evidence.load_split(path)
    grid = result["design"]
    groups["train"] *= 2
    repeated = coverage.archive(grid, groups)
    assert repeated["coverage"] == result["coverage"]
    assert repeated["counts"]["duplicates"] == 1
    row = deepcopy(groups["train"][0])
    descriptor = row.episode.transitions[0].info.pop("scenario")
    assert coverage.archive(grid, {"train": [row]})["counts"]["unknown"] == 1
    descriptor["initial_offset"] = 1
    row.episode.transitions[0].info["scenario"] = descriptor
    with pytest.raises(ValueError):
        coverage.archive(grid, {"train": [row]})
    with pytest.raises(ValueError):
        coverage.report(path, "go2" if robot == "panda" else "panda")


def test_probe_uses_equal_budgets():
    rows = [
        dict(
            id=str(i),
            trace=str(i),
            split="train" if i < 4 else "evaluation",
            cell=str(i % 2),
            metrics={"falls": 1},
        )
        for i in range(6)
    ]
    result = coverage.sampling_probe(rows, 2)
    assert len(result["balanced"]["selected"]) == len(result["random"]["selected"]) == 2
    assert len(result["balanced"]["repeated_on_evaluation"]) == 2
    with pytest.raises(ValueError):
        coverage.sampling_probe(rows, 5)
