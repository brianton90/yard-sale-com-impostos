from pathlib import Path

import numpy as np
import pytest

from experiments.configuration import ExecutionConfig
from experiments.pilot_configuration import PilotConfig, load_stability_margins
from experiments.pilot_runner import run_pilot
from experiments.pilot_validation import (
    RESULT_FIELDS,
    load_and_validate_common,
    validate_result_file,
)
from experiments.storage import load_npz, read_json
from simulation.engine import run_simulation


EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "stability_margins.example.json"


def _reference(result: object) -> dict[str, np.ndarray]:
    return {
        "series_steps": result.series.steps,
        "gini": result.series.gini,
        "max_share": result.series.max_share,
        "volume": result.series.volume,
        "revenue": result.series.revenue,
        "history_steps": result.history.steps,
        "history_wealth": result.history.wealth,
        "final_wealth": result.state.wealth,
        "final_cash": np.array(result.state.cash),
        "final_total_wealth": np.array(result.metrics.total_wealth),
        "final_mean_wealth": np.array(result.metrics.mean_wealth),
        "final_median_wealth": np.array(result.metrics.median_wealth),
        "final_min_wealth": np.array(result.metrics.min_wealth),
        "final_max_wealth": np.array(result.metrics.max_wealth),
        "final_gini": np.array(result.metrics.gini),
        "final_max_share": np.array(result.metrics.max_share),
        "max_conservation_error": np.array(result.metrics.max_conservation_error),
        "min_wealth_observed": np.array(result.metrics.min_wealth_observed),
        "max_cash": np.array(result.metrics.max_cash),
    }


@pytest.mark.parametrize("max_workers", [1, 3])
def test_batch_path_matches_run_simulation_oracle(tmp_path: Path, max_workers: int) -> None:
    config = PilotConfig(
        pilot_id=f"equivalence-{max_workers}", results_root=str(tmp_path),
        n_realizations=2, n_agents=20, t_horizon=4, snapshot_interval=2,
    )
    margins = load_stability_margins(EXAMPLE)
    summary = run_pilot(config, margins, ExecutionConfig(max_workers=max_workers))
    assert (summary.completed, summary.skipped, summary.failed, summary.total) == (18, 0, 0, 18)
    assert summary.slots == max_workers

    protocol_sha256 = read_json(config.pilot_dir / "protocol.json")["protocol_sha256"]
    for realization_id in range(config.n_realizations):
        common_path = config.pilot_dir / "raw" / f"realization_{realization_id:03d}" / "common_inputs.npz"
        randomness, _, common_hash = load_and_validate_common(
            common_path, config, realization_id, protocol_sha256
        )
        for key in config.configurations:
            path = common_path.parent / f"{key.tag}.npz"
            persisted = validate_result_file(
                path, config, realization_id, key, protocol_sha256, margins.sha256, common_hash
            )
            assert set(persisted) == RESULT_FIELDS
            oracle = run_simulation(
                config.simulation_config(key), randomness=randomness,
                required_snapshot_steps=config.required_snapshot_steps,
            )
            for name, expected in _reference(oracle).items():
                assert np.array_equal(load_npz(path)[name], expected), (key.tag, name)
