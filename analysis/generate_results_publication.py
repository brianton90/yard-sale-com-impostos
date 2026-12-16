"""Gera as figuras finais das Seções 4.2–4.5 sem executar simulações."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from experiments.storage import atomic_write_text, read_json
from visualization.experiment_plots import (
    plot_activity_revenue_publication,
    plot_inequality_concentration_publication,
    plot_lorenz_selected_publication,
    plot_mobility_selected_publication,
    plot_regime_synthesis_publication,
)


_METRICS = ("gini", "max_share", "volume", "revenue")
_TAX_RATES = (0.05, 0.10, 0.20, 0.30)
_EXPECTED_TAGS = (
    "none",
    *(f"wealth_tau{rate:g}" for rate in _TAX_RATES),
    *(f"transaction_tau{rate:g}" for rate in _TAX_RATES),
)
_LORENZ_TAGS = (
    "none", "wealth_tau0.05", "transaction_tau0.05",
    "wealth_tau0.3", "transaction_tau0.3",
)
_MOBILITY_TAGS = ("none", "wealth_tau0.05", "transaction_tau0.05")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_protocol(protocol: Any) -> dict[str, Any]:
    if not isinstance(protocol, dict):
        raise ValueError("protocol.json deve conter um objeto")
    required = {
        "configuration_tags", "n_agents", "n_realizations", "analysis_end",
        "transient_start", "mobility_delta", "interpretation",
        "conservation_tolerance", "cash_tolerance",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise ValueError("protocolo incompleto: " + ", ".join(missing))
    if tuple(protocol["configuration_tags"]) != _EXPECTED_TAGS:
        raise ValueError("grade de configurações incompatível com a publicação")
    if int(protocol["n_realizations"]) < 2 or int(protocol["n_agents"]) <= 0:
        raise ValueError("N e R inválidos no protocolo")
    return protocol


def _validate_metric_rows(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> None:
    expected_keys = {(tag, metric) for tag in _EXPECTED_TAGS for metric in _METRICS}
    observed_keys = {(row["configuration_tag"], row["metric"]) for row in rows}
    if observed_keys != expected_keys or len(rows) != len(expected_keys):
        raise ValueError("metric_summary.csv não cobre exatamente a grade esperada")
    expected_window = (
        int(protocol["transient_start"]), int(protocol["analysis_end"]),
    )
    for row in rows:
        window = (int(row["window_start"]), int(row["window_end"]))
        if window != expected_window:
            raise ValueError("janela de metric_summary.csv diverge do protocolo")
        if int(row["n_realizations"]) != int(protocol["n_realizations"]):
            raise ValueError("R de metric_summary.csv diverge do protocolo")
        if row["interpretation"] != protocol["interpretation"]:
            raise ValueError("interpretação de metric_summary.csv diverge do protocolo")

    lookup = {
        (row["configuration_tag"], row["metric"]): float(row["mean"])
        for row in rows
    }
    tolerance = 1e-10
    if abs(lookup[("none", "revenue")]) > tolerance:
        raise ValueError("a arrecadação sem imposto não é nula")
    for rate in _TAX_RATES:
        wealth = f"wealth_tau{rate:g}"
        transaction = f"transaction_tau{rate:g}"
        if abs(lookup[(wealth, "revenue")] - rate) > tolerance:
            raise ValueError(f"identidade q=τ não conferida em {wealth}")
        transaction_error = abs(
            lookup[(transaction, "revenue")] - rate * lookup[(transaction, "volume")]
        )
        if transaction_error > tolerance:
            raise ValueError(f"identidade q=τv não conferida em {transaction}")


def _validate_lorenz_rows(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> None:
    if {row["configuration_tag"] for row in rows} != set(_LORENZ_TAGS):
        raise ValueError("lorenz_mean_se.csv não contém os cenários selecionados")
    expected_step = int(protocol["analysis_end"])
    expected_r = int(protocol["n_realizations"])
    counts: dict[str, int] = {}
    for row in rows:
        if int(row["step"]) != expected_step or int(row["n_realizations"]) != expected_r:
            raise ValueError("metadados de lorenz_mean_se.csv divergem do protocolo")
        counts[row["configuration_tag"]] = counts.get(row["configuration_tag"], 0) + 1
    if set(counts.values()) != {int(protocol["n_agents"]) + 1}:
        raise ValueError("curvas de Lorenz não possuem N+1 pontos")


def _validate_mobility_rows(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> None:
    if {row["configuration_tag"] for row in rows} != set(_MOBILITY_TAGS):
        raise ValueError("mobility_matrices.csv não contém os cenários selecionados")
    origin_step = int(protocol["transient_start"])
    destination_step = origin_step + int(protocol["mobility_delta"])
    expected_r = int(protocol["n_realizations"])
    counts: dict[str, int] = {}
    for row in rows:
        if (
            int(row["origin_step"]) != origin_step
            or int(row["destination_step"]) != destination_step
            or int(row["n_realizations"]) != expected_r
        ):
            raise ValueError("metadados de mobilidade divergem do protocolo")
        counts[row["configuration_tag"]] = counts.get(row["configuration_tag"], 0) + 1
    if set(counts.values()) != {25}:
        raise ValueError("cada matriz de mobilidade deve conter 25 células")


def _validate_diagnostics(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> None:
    expected = int(protocol["n_realizations"]) * len(_EXPECTED_TAGS)
    if len(rows) != expected:
        raise ValueError("diagnostics.csv não cobre todas as realizações e cenários")
    conservation_tolerance = float(protocol["conservation_tolerance"])
    cash_tolerance = float(protocol["cash_tolerance"])
    for row in rows:
        if row["valid"].lower() != "true":
            raise ValueError("diagnostics.csv contém cenário inválido")
        if float(row["max_conservation_error"]) > conservation_tolerance:
            raise ValueError("erro de conservação excede a tolerância")
        if abs(float(row["final_cash"])) > cash_tolerance:
            raise ValueError("caixa final excede a tolerância")


def _readme(protocol: dict[str, Any], paths: tuple[Path, ...], tied_boundaries: int) -> str:
    filenames = "\n".join(f"- `{path.name}`" for path in paths)
    start = int(protocol["transient_start"])
    end = int(protocol["analysis_end"])
    mobility_end = start + int(protocol["mobility_delta"])
    return f"""# Figuras finais das Seções 4.2–4.5

Estas figuras são reconstruídas somente das tabelas validadas do experimento concluído; nenhuma simulação é executada.

## Protocolo

- N = {int(protocol['n_agents'])}
- R = {int(protocol['n_realizations'])}
- médias temporais na janela inclusiva [{start}, {end}]
- curvas de Lorenz em t = {end}
- mobilidade entre t = {start} e t = {mobility_end}
- interpretação registrada: `{protocol['interpretation']}`
- fronteiras de quintis empatadas registradas: {tied_boundaries}

## Arquivos

{filenames}

## Regeneração

```bash
.venv/bin/python -m analysis.generate_results_publication
```

O gerador valida cobertura da grade, janela temporal, R, diagnósticos de conservação e caixa, identidades fiscais, curvas de Lorenz e matrizes de mobilidade antes de escrever as figuras.
"""


def generate_results_figures(experiment_dir: Path) -> tuple[Path, ...]:
    experiment_dir = Path(experiment_dir)
    protocol = _validate_protocol(read_json(experiment_dir / "protocol.json"))
    tables_dir = experiment_dir / "tables"
    figures_dir = experiment_dir / "figures"

    metric_rows = _read_csv(tables_dir / "metric_summary.csv")
    lorenz_rows = _read_csv(tables_dir / "lorenz_mean_se.csv")
    mobility_rows = _read_csv(tables_dir / "mobility_matrices.csv")
    diagnostic_rows = _read_csv(tables_dir / "diagnostics.csv")
    boundary_rows = _read_csv(tables_dir / "boundary_ties.csv")

    _validate_metric_rows(metric_rows, protocol)
    _validate_lorenz_rows(lorenz_rows, protocol)
    _validate_mobility_rows(mobility_rows, protocol)
    _validate_diagnostics(diagnostic_rows, protocol)

    tied_boundaries = sum(row["tied"].lower() == "true" for row in boundary_rows)
    paths = (
        *plot_inequality_concentration_publication(
            metric_rows, figures_dir, int(protocol["n_agents"]),
        ),
        *plot_lorenz_selected_publication(lorenz_rows, figures_dir),
        *plot_activity_revenue_publication(metric_rows, figures_dir),
        *plot_mobility_selected_publication(mobility_rows, figures_dir, tax_rate=0.05),
        *plot_regime_synthesis_publication(metric_rows, figures_dir),
    )
    atomic_write_text(
        figures_dir / "README-results-publication.md",
        _readme(protocol, paths, tied_boundaries),
    )
    return paths


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=project_root / "Results" / "experiments" / "main",
        help="diretório do experimento concluído",
    )
    arguments = parser.parse_args()
    for path in generate_results_figures(arguments.experiment_dir):
        print(path)


if __name__ == "__main__":
    main()
