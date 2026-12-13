from pathlib import Path

import pytest

from visualization.pilot_plots import (
    plot_cross_regime_series_to_2t,
    plot_cross_regime_stabilization_diagnostic,
    plot_final_windows_comparison,
    plot_publication_series_to_2t,
    plot_publication_series_to_2t_split,
    _publication_y_limits,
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


def test_cross_regime_pilot_plots_are_nonempty(tmp_path: Path) -> None:
    tags = (
        ("none", "none"),
        ("transaction", "transaction_tau0.05"),
        ("transaction", "transaction_tau0.1"),
        ("wealth", "wealth_tau0.05"),
        ("wealth", "wealth_tau0.1"),
    )
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "metric": metric,
            "step": step,
            "mean": 0.1 * step,
            "standard_error": 0.01,
        }
        for regime, tag in tags
        for metric in ("gini", "max_share", "volume")
        for step in range(0, 41, 10)
    ]
    series = plot_cross_regime_series_to_2t(rows, tmp_path / "cross_series.png", 20)
    diagnostic = plot_cross_regime_stabilization_diagnostic(rows, tmp_path / "cross_diagnostic.png", 20, 10)
    assert series.stat().st_size > 0
    assert diagnostic.stat().st_size > 0


def test_publication_series_exports_png_and_vector_pdf(tmp_path: Path) -> None:
    configurations = (
        ("none", "none", 0.0),
        *( ("transaction", f"transaction_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3) ),
        *( ("wealth", f"wealth_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3) ),
    )
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": metric,
            "step": step,
            "mean": 0.01 * step if metric == "max_share" else 0.1 + 0.001 * step,
            "standard_error": 0.002,
        }
        for regime, tag, rate in configurations
        for metric in ("gini", "max_share", "volume")
        for step in range(0, 41, 10)
    ]
    png_path, pdf_path = plot_publication_series_to_2t(
        rows, tmp_path / "series_to_2t.png", tmp_path / "series_to_2t.pdf", 20, 40,
    )
    png = png_path.read_bytes()
    density_start = png.index(b"pHYs") + 4
    pixels_per_meter = int.from_bytes(png[density_start:density_start + 4], "big")
    assert abs(pixels_per_meter - round(300 / 0.0254)) <= 1
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_publication_series_reports_unavailable_tax_rate(tmp_path: Path) -> None:
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": metric,
            "step": step,
            "mean": 0.1,
            "standard_error": 0.01,
        }
        for regime, tag, rate in (
            ("none", "none", 0.0),
            ("transaction", "transaction_tau0.05", 0.05),
            ("wealth", "wealth_tau0.05", 0.05),
        )
        for metric in ("gini", "max_share", "volume")
        for step in (0, 20, 40)
    ]
    with pytest.raises(ValueError, match="alíquotas solicitadas indisponíveis"):
        plot_publication_series_to_2t(
            rows, tmp_path / "series_to_2t.png", tmp_path / "series_to_2t.pdf", 20, 40,
        )


def test_split_publication_series_uses_wealth_limits_and_stable_names(tmp_path: Path) -> None:
    assert _publication_y_limits(("wealth",), {}) == {
        "gini": (0.0, 0.6),
        "max_share": (0.0, 0.002),
        "volume": (0.08, 0.15),
    }
    configurations = (
        ("none", "none", 0.0),
        *( ("transaction", f"transaction_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3) ),
        *( ("wealth", f"wealth_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3) ),
    )
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": metric,
            "step": step,
            "mean": {
                "gini": 0.2,
                "max_share": 0.0004,
                "volume": 0.12,
            }[metric],
            "standard_error": 0.00001,
        }
        for regime, tag, rate in configurations
        for metric in ("gini", "max_share", "volume")
        for step in (0, 20, 40)
    ]
    paths = plot_publication_series_to_2t_split(rows, tmp_path, 20, 40)
    assert [path.name for path in paths] == [
        "series_to_2t_none_transaction.png",
        "series_to_2t_none_transaction.pdf",
        "series_to_2t_wealth.png",
        "series_to_2t_wealth.pdf",
    ]
    assert all(path.stat().st_size > 0 for path in paths)
