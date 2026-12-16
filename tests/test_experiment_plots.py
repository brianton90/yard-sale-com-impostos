import numpy as np

from visualization.experiment_plots import (
    METRICS,
    plot_activity_revenue_publication,
    plot_inequality_concentration_publication,
    plot_lorenz,
    plot_lorenz_selected_publication,
    plot_mean_series,
    plot_metrics_vs_tau,
    plot_mobility,
    plot_mobility_selected_publication,
    plot_regime_synthesis_publication,
)


def test_experiment_plot_functions_create_png_files(tmp_path) -> None:
    series_rows = [
        {
            "configuration_tag": "none",
            "metric": metric,
            "step": step,
            "mean": 0.1 * step,
            "standard_error": 0.01,
        }
        for metric in METRICS
        for step in (1, 2)
    ]
    summary_rows = [
        {
            "configuration_tag": tag,
            "regime": regime,
            "tax_rate": tax_rate,
            "metric": metric,
            "mean": mean,
            "standard_error": 0.01,
        }
        for metric in METRICS
        for tag, regime, tax_rate, mean in (
            ("none", "none", 0.0, 0.2),
            ("wealth_tau0.05", "wealth", 0.05, 0.15),
            ("transaction_tau0.05", "transaction", 0.05, 0.18),
        )
    ]
    lorenz_rows = [
        {
            "configuration_tag": "none",
            "population_share": share,
            "mean": share,
            "standard_error": 0.0,
        }
        for share in (0.0, 0.5, 1.0)
    ]

    paths = (
        plot_mean_series(series_rows, tmp_path / "series.png", "series"),
        plot_metrics_vs_tau(summary_rows, tmp_path / "metrics.png", "metrics"),
        plot_lorenz(lorenz_rows, tmp_path / "lorenz.png", "lorenz"),
        plot_mobility(np.eye(5), tmp_path / "mobility.png", "mobility"),
    )
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)


def test_publication_result_figures_export_png_and_vector_pdf(tmp_path) -> None:
    rates = (0.05, 0.10, 0.20, 0.30)
    configurations = [
        ("none", "none", 0.0),
        *((f"wealth_tau{rate:g}", "wealth", rate) for rate in rates),
        *((f"transaction_tau{rate:g}", "transaction", rate) for rate in rates),
    ]
    summary_rows = []
    for tag, regime, rate in configurations:
        volume = 0.002 if regime == "none" else (
            0.09 + 0.15 * rate if regime == "wealth" else 0.01 + 0.08 * rate
        )
        values = {
            "gini": 0.97 if regime == "none" else (
                0.50 - rate if regime == "wealth" else 0.98 - 0.7 * rate
            ),
            "max_share": 0.05 if regime == "none" else (
                0.001 / (1.0 + rate) if regime == "wealth" else 0.04 / (1.0 + rate)
            ),
            "volume": volume,
            "revenue": 0.0 if regime == "none" else (
                rate if regime == "wealth" else rate * volume
            ),
        }
        summary_rows.extend(
            {
                "configuration_tag": tag,
                "regime": regime,
                "tax_rate": rate,
                "metric": metric,
                "mean": mean,
                "standard_error": 1e-4 if mean else 0.0,
            }
            for metric, mean in values.items()
        )

    shares = np.linspace(0.0, 1.0, 101)
    exponents = {
        "none": 5.0,
        "wealth_tau0.05": 1.5,
        "transaction_tau0.05": 4.0,
        "wealth_tau0.3": 1.2,
        "transaction_tau0.3": 2.5,
    }
    lorenz_rows = [
        {
            "configuration_tag": tag,
            "population_share": share,
            "mean": share ** exponent,
            "standard_error": 0.001,
        }
        for tag, exponent in exponents.items()
        for share in shares
    ]

    mobility_rows = []
    for tag, diagonal in (
        ("none", 0.8),
        ("wealth_tau0.05", 0.3),
        ("transaction_tau0.05", 0.6),
    ):
        matrix = np.full((5, 5), (1.0 - diagonal) / 4.0)
        np.fill_diagonal(matrix, diagonal)
        mobility_rows.extend(
            {
                "configuration_tag": tag,
                "origin_quintile": origin + 1,
                "destination_quintile": destination + 1,
                "mean": matrix[origin, destination],
            }
            for origin in range(5)
            for destination in range(5)
        )

    paths = (
        *plot_inequality_concentration_publication(summary_rows, tmp_path, 10_000),
        *plot_lorenz_selected_publication(lorenz_rows, tmp_path),
        *plot_activity_revenue_publication(summary_rows, tmp_path),
        *plot_mobility_selected_publication(mobility_rows, tmp_path),
        *plot_regime_synthesis_publication(summary_rows, tmp_path),
    )
    assert len(paths) == 10
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
    assert all(path.read_bytes().startswith(b"%PDF-") for path in paths if path.suffix == ".pdf")
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths if path.suffix == ".png")
