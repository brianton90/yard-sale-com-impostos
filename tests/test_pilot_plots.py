from pathlib import Path

from visualization.pilot_plots import (
    plot_final_windows_comparison,
    plot_series_to_2t,
    plot_series_to_2t_loglog,
    plot_stabilization_process,
)


def test_pilot_plots_are_nonempty(tmp_path: Path) -> None:
    series_rows = [
        {"configuration_tag": "none", "metric": metric, "step": step, "mean": 0.1 * step, "standard_error": 0.01}
        for metric in ("gini", "max_share", "volume") for step in range(1, 5)
    ]
    summary_rows = [
        {"configuration_tag": "none", "metric": metric, "horizon": horizon, "window_index": index, "mean": 0.1, "standard_error": 0.01}
        for metric in ("gini", "max_share", "volume") for horizon in (2, 4) for index in range(2)
    ]
    series_rows[0]["mean"] = 0.0
    series = plot_series_to_2t(series_rows, tmp_path / "series.png", 2, (3, 4))
    loglog = plot_series_to_2t_loglog(series_rows, tmp_path / "series_loglog.png", 2, (3, 4))
    windows = plot_final_windows_comparison(summary_rows, tmp_path / "windows.png")
    assert series.stat().st_size > 0
    assert loglog.stat().st_size > 0
    assert windows.stat().st_size > 0


def test_stabilization_process_plot_is_nonempty(tmp_path: Path) -> None:
    rows = [
        {"configuration_tag": tag, "metric": metric, "step": step, "mean": 1.0 - 1.0 / step, "standard_error": 0.01}
        for tag in ("none", "wealth_tau0.05", "transaction_tau0.05")
        for metric in ("gini", "max_share", "volume") for step in range(1, 41)
    ]
    margins = {"gini": (0.01, 0.0), "max_share": (0.01, 0.0), "volume": (0.01, 0.1)}
    statuses = {"none": "finite_time", "wealth_tau0.05": "stabilized"}
    path = plot_stabilization_process(rows, tmp_path / "stab.png", 20, 5, margins, statuses)
    assert path.stat().st_size > 0
