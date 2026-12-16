from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pytest

import visualization.pilot_plots as pilot_plots
from visualization.pilot_plots import (
    plot_cross_regime_series_to_2t,
    plot_cross_regime_stabilization_diagnostic,
    plot_final_windows_comparison,
    plot_publication_series_to_2t,
    plot_publication_series_to_2t_combined,
    plot_publication_series_to_2t_split,
    plot_section_4_1_split_temporal_evolution,
    plot_section_4_1_temporal_evolution,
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
        "series_to_2t_wealth_gini.png",
        "series_to_2t_wealth_gini.pdf",
        "series_to_2t_wealth_max_share.png",
        "series_to_2t_wealth_max_share.pdf",
        "series_to_2t_wealth_volume.png",
        "series_to_2t_wealth_volume.pdf",
        "series_to_2t_none_transaction_gini.png",
        "series_to_2t_none_transaction_gini.pdf",
        "series_to_2t_none_transaction_max_share.png",
        "series_to_2t_none_transaction_max_share.pdf",
        "series_to_2t_none_transaction_volume.png",
        "series_to_2t_none_transaction_volume.pdf",
    ]
    assert all(path.stat().st_size > 0 for path in paths)
    for path in paths:
        contents = path.read_bytes()
        if path.suffix == ".png":
            density_start = contents.index(b"pHYs") + 4
            pixels_per_meter = int.from_bytes(contents[density_start:density_start + 4], "big")
            assert abs(pixels_per_meter - round(300 / 0.0254)) <= 1
        else:
            assert contents.startswith(b"%PDF-")
            assert b"/Subtype /Image" not in contents


def test_publication_series_panel_layout_and_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configurations = (
        ("none", "none", 0.0),
        *(("transaction", f"transaction_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
        *(("wealth", f"wealth_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
    )
    metric_means = {"gini": 0.2, "max_share": 0.0005, "volume": 0.12}
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": metric,
            "step": step,
            "mean": metric_means[metric] + step * 0.00000001,
            "standard_error": 0.00001,
        }
        for regime, tag, rate in configurations
        for metric in ("gini", "max_share", "volume")
        for step in (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 500, 1000, 2000)
    ]
    captured: list[plt.Figure] = []

    def capture_figure(
        fig: plt.Figure, output_paths: tuple[Path, ...], png_dpi: int,
    ) -> tuple[Path, ...]:
        captured.append(fig)
        assert png_dpi == 300
        return output_paths

    monkeypatch.setattr(pilot_plots, "_finish_many", capture_figure)
    combined_paths = plot_publication_series_to_2t_combined(rows, tmp_path, 1000, 2000)
    split_paths = plot_publication_series_to_2t_split(rows, tmp_path, 1000, 2000)

    assert len(combined_paths) == 4
    assert len(split_paths) == 12
    assert len(captured) == 8
    assert [len(figure.axes) for figure in captured] == [3, 3, 1, 1, 1, 1, 1, 1]
    for figure in captured:
        assert figure.get_size_inches()[0] == pytest.approx(16.0 / 2.54)
        assert len(figure.legends) == 1
        assert all(not axis.get_legend() for axis in figure.axes)

    wealth_figures = (captured[0], *captured[2:5])
    none_transaction_figures = (captured[1], *captured[5:])
    for figure in wealth_figures:
        legend = figure.legends[0]
        assert legend.get_title().get_text() == "Alíquota"
        assert [text.get_text() for text in legend.get_texts()] == ["5%", "10%", "20%", "30%"]
        for axis in figure.axes:
            assert axis.get_xlim() == pytest.approx((0.0, 250.0))
            assert len(axis.collections) == 4
            assert len(axis.lines) == 4
            for line in axis.lines:
                assert np.array_equal(
                    np.asarray(line.get_xdata()),
                    (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250),
                )
        assert [tick.get_text() for tick in figure.axes[-1].get_xticklabels()] == [
            "0", "25", "50", "75", "100", "125", "150", "175", "200", "225", "250",
        ]
    for figure in none_transaction_figures:
        legend = figure.legends[0]
        assert legend.get_title().get_text() == "Regime / alíquota"
        assert [text.get_text() for text in legend.get_texts()] == [
            "Sem imposto", "Transações 5%", "Transações 10%", "Transações 20%", "Transações 30%",
        ]
        for axis in figure.axes:
            assert axis.get_xlim() == pytest.approx((0.0, 2000.0))
            assert len(axis.collections) == 5
            assert len(axis.lines) == 7
        assert [tick.get_text() for tick in figure.axes[-1].get_xticklabels()] == ["T", "2T"]
        assert figure.axes[0].get_title() == (
            "Sem imposto e imposto sobre transações — horizonte completo"
        )

    for axis, expected_limits in zip(captured[0].axes, ((0.0, 0.6), (0.0, 0.002), (0.08, 0.15))):
        assert axis.get_ylim() == pytest.approx(expected_limits)
    for figure, expected_limits in zip(captured[2:5], ((0.0, 0.6), (0.0, 0.002), (0.08, 0.15))):
        assert figure.axes[0].get_ylim() == pytest.approx(expected_limits)
    assert isinstance(captured[0].axes[1].yaxis.get_major_formatter(), pilot_plots.PercentFormatter)
    assert isinstance(captured[1].axes[1].yaxis.get_major_formatter(), pilot_plots.PercentFormatter)
    assert isinstance(captured[3].axes[0].yaxis.get_major_formatter(), pilot_plots.PercentFormatter)
    assert isinstance(captured[6].axes[0].yaxis.get_major_formatter(), pilot_plots.PercentFormatter)

    for figure in captured:
        plt.close(figure)


def test_section_4_1_figure_has_two_time_scales_and_shared_metric_scales(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configurations = (
        ("none", "none", 0.0),
        *(("transaction", f"transaction_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
        *(("wealth", f"wealth_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
    )
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": metric,
            "step": step,
            "mean": {
                "gini": 0.2 + rate,
                "max_share": 0.0005 + rate * 0.0001,
                "volume": 0.10 + rate * 0.01,
            }[metric],
            "standard_error": 0.00001,
        }
        for regime, tag, rate in configurations
        for metric in ("gini", "max_share", "volume")
        for step in (1, 50, 100, 150, 200, 250, 500, 1000, 1500, 2000)
    ]
    captured: list[plt.Figure] = []

    def capture_figure(
        fig: plt.Figure, output_paths: tuple[Path, ...], png_dpi: int,
    ) -> tuple[Path, ...]:
        captured.append(fig)
        assert png_dpi == 300
        return output_paths

    monkeypatch.setattr(pilot_plots, "_finish_many", capture_figure)
    paths = plot_section_4_1_temporal_evolution(rows, tmp_path, 1000, 2000)

    assert [path.name for path in paths] == [
        "section_4_1_temporal_evolution.png",
        "section_4_1_temporal_evolution.pdf",
    ]
    assert len(captured) == 1
    figure = captured[0]
    try:
        assert figure.get_size_inches()[0] == pytest.approx(16.0 / 2.54)
        assert len(figure.axes) == 6
        assert len(figure.legends) == 2
        for row in range(3):
            assert figure.axes[2 * row].get_xlim() == pytest.approx((0.0, 250.0))
            assert figure.axes[2 * row + 1].get_xlim() == pytest.approx((0.0, 2000.0))
            assert figure.axes[2 * row].get_ylim() == pytest.approx(
                figure.axes[2 * row + 1].get_ylim()
            )
            assert len(figure.axes[2 * row].collections) == 4
            assert len(figure.axes[2 * row + 1].collections) == 5
        assert figure.axes[2].get_yscale() == "log"
        assert figure.axes[3].get_yscale() == "log"
        assert isinstance(
            figure.axes[2].yaxis.get_major_formatter(), pilot_plots.PercentFormatter
        )
        assert [text.get_text() for text in figure.legends[0].get_texts()] == [
            "5%", "10%", "20%", "30%",
        ]
        assert [text.get_text() for text in figure.legends[1].get_texts()] == [
            "Sem imposto", "Transações 5%", "Transações 10%",
            "Transações 20%", "Transações 30%",
        ]
    finally:
        plt.close(figure)


def test_publication_tax_rate_lines_use_solid_distinct_matching_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = np.arange(1, 2001)
    expected_colors = {
        "transaction": {
            0.05: "#f28e2b",
            0.10: "#e66b00",
            0.20: "#b84700",
            0.30: "#7f2704",
        },
        "wealth": {
            0.05: "#6baed6",
            0.10: "#3182bd",
            0.20: "#08519c",
            0.30: "#08306b",
        },
    }
    configurations = (
        ("none", "none", 0.0),
        *(("transaction", f"transaction_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
        *(("wealth", f"wealth_tau{rate}", rate) for rate in (0.05, 0.1, 0.2, 0.3)),
    )
    rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": rate,
            "metric": "gini",
            "step": int(step),
            "mean": (
                0.4 + float(step) / 100_000.0
                if regime == "none"
                else rate + (0.2 if regime == "wealth" else 0.0) + float(step) / 100_000.0
            ),
            "standard_error": 0.00001,
        }
        for regime, tag, rate in configurations
        for step in steps
    ]
    captured: list[plt.Figure] = []

    def capture_figure(
        fig: plt.Figure, output_paths: tuple[Path, ...], png_dpi: int,
    ) -> tuple[Path, ...]:
        captured.append(fig)
        assert png_dpi == 300
        return output_paths

    monkeypatch.setattr(pilot_plots, "_finish_many", capture_figure)
    for group, regimes in (
        ("wealth", ("wealth",)),
        ("none_transaction", ("none", "transaction")),
    ):
        pilot_plots._plot_publication_panel(
            rows,
            tmp_path / f"series_to_2t_{group}.png",
            tmp_path / f"series_to_2t_{group}.pdf",
            1000,
            2000,
            regimes,
            ("gini",),
        )

    assert pilot_plots._PUBLICATION_COLORS == {
        "none": {0.0: "#000000"},
        **expected_colors,
    }
    for regime_colors in expected_colors.values():
        assert len(set(regime_colors.values())) == 4

    try:
        wealth_figure, none_transaction_figure = captured
        wealth_legend = wealth_figure.legends[0]
        assert wealth_legend.get_title().get_text() == "Alíquota"
        assert [text.get_text() for text in wealth_legend.get_texts()] == ["5%", "10%", "20%", "30%"]
        assert len(wealth_legend.legend_handles) == 4

        none_transaction_legend = none_transaction_figure.legends[0]
        assert none_transaction_legend.get_title().get_text() == "Regime / alíquota"
        assert [text.get_text() for text in none_transaction_legend.get_texts()] == [
            "Sem imposto", "Transações 5%", "Transações 10%", "Transações 20%", "Transações 30%",
        ]
        assert len(none_transaction_legend.legend_handles) == 5

        none_transaction_axis = none_transaction_figure.axes[0]
        no_tax_curve = none_transaction_axis.lines[0]
        no_tax_handle = none_transaction_legend.legend_handles[0]
        no_tax_band = none_transaction_axis.collections[0]
        assert np.array_equal(np.asarray(no_tax_curve.get_xdata()), steps)
        assert np.array_equal(
            np.asarray(no_tax_curve.get_ydata()), 0.4 + steps.astype(float) / 100_000.0,
        )
        assert np.asarray(no_tax_curve.get_ydata()).shape == (2000,)
        assert np.all(np.isfinite(np.asarray(no_tax_curve.get_ydata())))
        assert no_tax_curve.get_color() == "#000000"
        assert no_tax_curve.get_linestyle() == "-"
        assert no_tax_curve.get_marker() in (None, "None", "")
        assert no_tax_handle.get_color() == no_tax_curve.get_color()
        assert no_tax_handle.get_linestyle() == no_tax_curve.get_linestyle()
        assert no_tax_handle.get_marker() in (None, "None", "")
        assert np.allclose(no_tax_band.get_facecolor()[0, :3], to_rgb("#000000"))
        assert no_tax_band.get_alpha() == pytest.approx(0.10)

        for figure, regime, curves, handles, bands in (
            (
                wealth_figure,
                "wealth",
                wealth_figure.axes[0].lines[:4],
                wealth_legend.legend_handles,
                wealth_figure.axes[0].collections[:4],
            ),
            (
                none_transaction_figure,
                "transaction",
                none_transaction_axis.lines[1:5],
                none_transaction_legend.legend_handles[1:5],
                none_transaction_axis.collections[1:5],
            ),
        ):
            for rate, curve, handle, band in zip(
                (0.05, 0.1, 0.2, 0.3), curves, handles, bands,
            ):
                expected_color = expected_colors[regime][rate]
                plotted_steps = np.asarray(curve.get_xdata())
                plotted_means = np.asarray(curve.get_ydata())
                expected_steps = steps[steps <= 250] if regime == "wealth" else steps
                expected_means = (
                    rate + (0.2 if regime == "wealth" else 0.0)
                    + expected_steps.astype(float) / 100_000.0
                )
                assert np.array_equal(plotted_steps, expected_steps)
                assert plotted_means.shape == expected_steps.shape
                assert np.all(np.isfinite(plotted_means))
                assert np.array_equal(plotted_means, expected_means)
                assert curve.get_linestyle() == "-"
                assert curve.get_marker() in (None, "None", "")
                assert curve.get_color() == expected_color
                assert curve.get_linewidth() == pytest.approx(pilot_plots._PUBLICATION_LINEWIDTH)
                assert handle.get_linestyle() == "-"
                assert handle.get_marker() in (None, "None", "")
                assert handle.get_color() == curve.get_color()
                assert handle.get_linewidth() == curve.get_linewidth()
                assert np.allclose(band.get_facecolor()[0, :3], to_rgb(expected_color))
                assert band.get_alpha() == pytest.approx(0.10)
    finally:
        for figure in captured:
            plt.close(figure)
