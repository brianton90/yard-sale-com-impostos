from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.metrics_vs_tau import (
    METRICS,
    WindowCoverageError,
    aggregate_metrics_vs_tau,
)
from visualization.experiment_plots import plot_metrics_vs_tau_publication


RATES = (0.05, 0.10, 0.20, 0.30)


def _synthetic_outputs(steps: np.ndarray) -> tuple[SimpleNamespace, dict[int, dict[str, dict[str, np.ndarray]]]]:
    keys = [SimpleNamespace(regime="none", tax_rate=0.0, tag="none")]
    keys.extend(SimpleNamespace(regime=regime, tax_rate=rate, tag=f"{regime}_tau{rate:g}")
               for regime in ("wealth", "transaction") for rate in RATES)
    config = SimpleNamespace(configurations=tuple(keys), regime=None, n_realizations=2)
    outputs: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for realization_id in range(2):
        outputs[realization_id] = {}
        for key in keys:
            volume = np.array([0.10, 0.20, 0.30], dtype=float) + realization_id * 0.01
            if key.regime == "none":
                revenue = np.zeros(3)
            elif key.regime == "wealth":
                revenue = np.full(3, key.tax_rate)
            else:
                revenue = key.tax_rate * volume
            outputs[realization_id][key.tag] = {
                "series_steps": steps.copy(),
                "gini": np.array([0.1, 0.2, 0.3]) + realization_id * 0.01,
                "max_share": np.array([0.01, 0.02, 0.03]) + realization_id * 0.001,
                "volume": volume,
                "revenue": revenue,
                "regime": np.array(key.regime),
                "tax_rate": np.array(key.tax_rate),
            }
    return config, outputs


def test_aggregate_is_temporal_then_realization_and_checks_tax_identities(monkeypatch, tmp_path: Path) -> None:
    config, outputs = _synthetic_outputs(np.array([1, 2, 3], dtype=np.int64))
    monkeypatch.setattr(
        "analysis.metrics_vs_tau._load_complete_experiment",
        lambda _: (config, {"protocol_sha256": "hash"}, {}, outputs, {}),
    )

    result = aggregate_metrics_vs_tau(tmp_path, 2, 3)
    gini = next(row for row in result.rows if row["configuration_tag"] == "none" and row["metric"] == "gini")
    assert gini["mean"] == pytest.approx(0.255)
    assert gini["standard_error"] == pytest.approx(0.005)
    assert gini["n_realizations"] == 2
    assert result.fiscal_errors == {
        "none_q": 0.0,
        "wealth_q_minus_tau": 0.0,
        "transaction_q_minus_tau_v": 0.0,
    }
    paired = next(row for row in result.paired_differences if row["tax_rate"] == 0.05 and row["metric"] == "gini")
    assert paired["standard_error"] >= 0.0
    assert result.paired_source.startswith("pares brutos")


def test_aggregate_reports_all_scenarios_when_window_is_missing(monkeypatch, tmp_path: Path) -> None:
    config, outputs = _synthetic_outputs(np.array([1, 2, 3], dtype=np.int64))
    monkeypatch.setattr(
        "analysis.metrics_vs_tau._load_complete_experiment",
        lambda _: (config, {"protocol_sha256": "hash"}, {}, outputs, {}),
    )

    with pytest.raises(WindowCoverageError) as error:
        aggregate_metrics_vs_tau(tmp_path, 2, 4)
    assert len(error.value.available) == 9
    assert all(available == (1, 3) for available in error.value.available.values())


def test_aggregate_reports_interior_missing_step(monkeypatch, tmp_path: Path) -> None:
    config, outputs = _synthetic_outputs(np.array([1, 2, 4], dtype=np.int64))
    monkeypatch.setattr(
        "analysis.metrics_vs_tau._load_complete_experiment",
        lambda _: (config, {"protocol_sha256": "hash"}, {}, outputs, {}),
    )

    with pytest.raises(WindowCoverageError) as error:
        aggregate_metrics_vs_tau(tmp_path, 1, 4)
    assert error.value.missing["none"] == (3,)


    rows = []
    for metric in METRICS:
        rows.append({
            "configuration_tag": "none", "regime": "none", "tax_rate": 0.0,
            "metric": metric, "mean": 0.1, "standard_error": 0.0,
        })
        for regime, marker_value in (("transaction", 0.02), ("wealth", 0.2)):
            for rate in RATES:
                rows.append({
                    "configuration_tag": f"{regime}_tau{rate:g}",
                    "regime": regime,
                    "tax_rate": rate,
                    "metric": metric,
                    "mean": marker_value * (1.0 + rate),
                    "standard_error": 0.001,
                })
    pdf, png = plot_metrics_vs_tau_publication(rows, tmp_path, 2, 3, 2)
    assert pdf.is_file() and pdf.stat().st_size > 0
    assert png.is_file() and png.stat().st_size > 0
    assert pdf.read_bytes().startswith(b"%PDF")
    import struct

    png_bytes = png.read_bytes()
    width, height = struct.unpack(">II", png_bytes[16:24])
    assert width >= 1800
    assert height >= 1400
