from pathlib import Path

import pytest

from experiments.configuration import ExecutionConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.storage import load_npz, read_json


EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"


@pytest.mark.parametrize("max_workers", [1, 3])
def test_pilot_with_relative_results_root_completes_all_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_workers: int,
) -> None:
    margins = load_stability_margins(EXAMPLE)
    monkeypatch.chdir(tmp_path)
    config = PilotConfig(
        pilot_id=f"relative{max_workers}", results_root="Results/pilots",
        n_realizations=2, n_agents=20, t_horizon=4, snapshot_interval=2,
    )
    assert not config.pilot_dir.is_absolute()

    summary = run_pilot(config, margins, ExecutionConfig(max_workers=max_workers))

    assert (summary.completed, summary.failed, summary.total) == (18, 0, 18)
    manifest = read_json(config.pilot_dir / "manifest.json")
    statuses = [
        entry["status"]
        for realization in manifest["realizations"].values()
        for entry in realization["configurations"].values()
    ]
    assert statuses == ["completed"] * 18
    for realization_id in range(2):
        directory = config.pilot_dir / "raw" / f"realization_{realization_id:03d}"
        files = [p for p in directory.glob("*.npz") if p.name != "common_inputs.npz"]
        assert len(files) == 9
        assert all(load_npz(path)["gini"].shape == (8,) for path in files)
