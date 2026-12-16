"""Gera somente a figura temporal comparativa pronta para publicação, sem simular."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from analysis.statistics import series_mean_and_standard_error
from analysis.stability import STABILITY_METRICS
from experiments.pilot_configuration import (
    pilot_config_from_protocol_document,
    stability_margins_from_document,
)
from experiments.storage import atomic_write_text, read_json
from visualization.pilot_plots import (
    plot_publication_series_to_2t_combined,
    plot_publication_series_to_2t_split,
    plot_section_4_1_split_temporal_evolution,
    plot_section_4_1_temporal_evolution,
)


_REGIMES = ("none", "transaction", "wealth")
_REQUIRED_ARRAYS = ("series_steps", *STABILITY_METRICS)


def _load_rows(pilot_root: Path) -> tuple[list[dict[str, Any]], int, int, int]:
    """Lê séries do piloto conjunto ou dos três fluxos separados, sem simular."""
    combined_protocol = pilot_root / "protocol.json"
    if combined_protocol.is_file():
        sources: tuple[tuple[str | None, Path], ...] = ((None, pilot_root),)
    else:
        sources = tuple((regime, pilot_root / "regimes" / regime) for regime in _REGIMES)

    configurations: list[tuple[str | None, Any]] = []
    datasets_by_source: list[
        tuple[str | None, Any, dict[str, list[dict[str, np.ndarray]]]]
    ] = []
    for expected_regime, source_root in sources:
        protocol = read_json(source_root / "protocol.json")
        margins = stability_margins_from_document(
            read_json(source_root / "stability_margins.json")
        )
        config = pilot_config_from_protocol_document(protocol, margins)
        if config.regime != expected_regime:
            raise ValueError(f"metadado de regime incompatível em {source_root}")
        datasets: dict[str, list[dict[str, np.ndarray]]] = {
            key.tag: [] for key in config.configurations
        }
        for realization_id in range(config.n_realizations):
            raw_root = source_root / "raw" / f"realization_{realization_id:03d}"
            for key in config.configurations:
                result_path = raw_root / f"{key.tag}.npz"
                with np.load(result_path, allow_pickle=False) as archive:
                    if any(name not in archive.files for name in _REQUIRED_ARRAYS):
                        raise ValueError(f"série persistida incompleta: {result_path}")
                    datasets[key.tag].append(
                        {name: archive[name].copy() for name in _REQUIRED_ARRAYS}
                    )
        configurations.append((expected_regime, config))
        datasets_by_source.append((expected_regime, config, datasets))

    _, reference = configurations[0]
    for regime, config in configurations[1:]:
        if (
            config.n_realizations != reference.n_realizations
            or config.t_horizon != reference.t_horizon
            or config.n_steps != reference.n_steps
            or config.snapshot_interval != reference.snapshot_interval
        ):
            raise ValueError(f"metadados temporais incompatíveis para o regime {regime}")

    rows: list[dict[str, Any]] = []
    for _source_regime, config, datasets_by_tag in datasets_by_source:
        for key in config.configurations:
            datasets = datasets_by_tag[key.tag]
            steps = datasets[0]["series_steps"]
            if any(not np.array_equal(data["series_steps"], steps) for data in datasets[1:]):
                raise ValueError(f"passos registrados incompatíveis em {key.tag}")
            for metric in STABILITY_METRICS:
                mean, standard_error = series_mean_and_standard_error(
                    np.stack([data[metric] for data in datasets]),
                )
                rows.extend(
                    {
                        "configuration_tag": key.tag,
                        "regime": key.regime,
                        "tax_rate": key.tax_rate,
                        "metric": metric,
                        "step": int(step),
                        "mean": float(point_mean),
                        "standard_error": float(point_standard_error),
                    }
                    for step, point_mean, point_standard_error in zip(
                        steps, mean, standard_error
                    )
                )
    return rows, reference.t_horizon, reference.n_steps, reference.n_realizations


def _wealth_volume_band_bounds(rows: list[dict[str, Any]]) -> tuple[float, float]:
    values = [
        (float(row["mean"]) - float(row["standard_error"]),
         float(row["mean"]) + float(row["standard_error"]))
        for row in rows
        if row["regime"] == "wealth" and row["metric"] == "volume"
    ]
    if not values:
        raise ValueError("série de volume ausente para o regime de riqueza")
    return min(value[0] for value in values), max(value[1] for value in values)


def _readme(
    pilot_root: Path,
    t_horizon: int,
    n_steps: int,
    n_realizations: int,
    wealth_volume_band_bounds: tuple[float, float],
) -> str:
    lower, upper = wealth_volume_band_bounds
    clipping_note = (
        f"A faixa média ± EP do volume patrimonial persistido alcança "
        f"[{lower:.6f}, {upper:.6f}], portanto ultrapassa o ymax fixo de 0.15 "
        "no bordo superior; a exportação mantém o limite solicitado e torna "
        "esse corte explícito."
        if upper > 0.15 or lower < 0.08
        else "A faixa média ± EP do volume patrimonial cabe nos limites fixos [0.08, 0.15]."
    )
    return f"""# Regeneração das figuras temporais do piloto principal
Esta pasta contém duas figuras recomendadas para a Seção 4.1, a composição histórica 3×2, seis figuras separadas por indicador e duas versões combinadas. Para regenerar **somente estas onze figuras** nos formatos PNG e PDF, sem executar simulação, rode uma vez na raiz do projeto:
```bash
.venv/bin/python -m analysis.generate_series_to_2t_publication
```
O comando lê exclusivamente os metadados e os arrays persistidos do piloto em
`{pilot_root}`. Ele aceita tanto a rodada conjunta na própria raiz quanto os fluxos separados em
`{pilot_root}/regimes/{{none,transaction,wealth}}`. São lidos somente `series_steps`, `gini`,
`max_share` e `volume`; nenhuma trajetória é simulada novamente.
A rodada confirmada tem `R = {n_realizations}`, `T = {t_horizon}` e `2T = {n_steps}`. O trecho até T é o prefixo das mesmas realizações continuadas até 2T, e somente os passos efetivamente registrados são desenhados.

## Arquivos
As figuras recomendadas para a Seção 4.1 são:

- `section_4_1a_wealth_temporal.png` e `.pdf`: três painéis verticais para o transiente patrimonial até 250 passos.
- `section_4_1b_none_transaction_temporal.png` e `.pdf`: três painéis verticais para o cenário sem imposto e o imposto sobre transações até 2T.

A composição histórica, mantida para comparação, é:

- `section_4_1_temporal_evolution.png` e `.pdf`: painel 3×2 com escalas verticais comuns por indicador.

As figuras separadas por indicador são:

### Imposto sobre a riqueza
- `series_to_2t_wealth_gini.png` e `.pdf`.
- `series_to_2t_wealth_max_share.png` e `.pdf`.
- `series_to_2t_wealth_volume.png` e `.pdf`.

### Sem imposto e imposto sobre transações
- `series_to_2t_none_transaction_gini.png` e `.pdf`.
- `series_to_2t_none_transaction_max_share.png` e `.pdf`.
- `series_to_2t_none_transaction_volume.png` e `.pdf`.

As versões combinadas com os três indicadores, `series_to_2t_wealth.png`/`.pdf` e `series_to_2t_none_transaction.png`/`.pdf`, são regeneradas com a mesma codificação visual.

As curvas são médias não suavizadas entre as {n_realizations} realizações em cada passo persistido exibido. As faixas são média ± 1 erro-padrão por passo, na mesma cor da curva e com baixa opacidade, reconstruídas dos arrays individuais persistidos. A agregação não converte `max_share`: ele permanece em fração e só a formatação percentual multiplica visualmente por 100. `volume` já é `V(t)/W₀` no array persistido, sem conversão adicional. Todas as alíquotas usam linhas contínuas, sem marcadores: 5%, 10%, 20% e 30% são distinguidas por quatro tons azuis no imposto sobre a riqueza e por quatro tons laranja no imposto sobre transações. As amostras da legenda usam exatamente as cores das curvas correspondentes. Nas figuras sem imposto + imposto sobre transações, a referência sem imposto aparece em preto no mesmo eixo das quatro curvas tributadas e integra explicitamente a legenda horizontal “Regime / alíquota”. Essas figuras continuam exibindo todos os passos persistidos até 2T = {n_steps}, com as referências T e 2T. As figuras `series_to_2t_wealth*` exibem somente os dados persistidos com `t ≤ 250`, em eixo de 0 a 250 e ticks a cada 25 passos; elas não exibem a linha de T fora dessa janela. Em ambos os grupos, as curvas conectam todos os passos persistidos da janela exibida, sem máscaras, suavização ou reamostragem. Os metadados permanecem `T = {t_horizon}` e `2T = {n_steps}`. Cada figura patrimonial usa exatamente Gini [0, 0.6], participação máxima [0, 0.002] com dados em fração e `PercentFormatter(xmax=1)`, ou volume [0.08, 0.15].

## Verificação do limite patrimonial
{clipping_note}
Os arquivos brutos e os artefatos de cada regime são preservados. O comando atualiza os 22 arquivos de figura acima e este README.
"""


def generate_publication_figures(pilot_root: Path, output_dir: Path) -> tuple[Path, ...]:
    """Gera os oito pares PNG/PDF a partir do piloto persistido."""
    pilot_root = Path(pilot_root)
    output_dir = Path(output_dir)
    rows, t_horizon, n_steps, n_realizations = _load_rows(pilot_root)
    paths = (
        *plot_section_4_1_split_temporal_evolution(
            rows, output_dir, t_horizon, n_steps,
        ),
        *plot_section_4_1_temporal_evolution(
            rows, output_dir, t_horizon, n_steps,
        ),
        *plot_publication_series_to_2t_combined(rows, output_dir, t_horizon, n_steps),
        *plot_publication_series_to_2t_split(rows, output_dir, t_horizon, n_steps),
    )
    atomic_write_text(
        output_dir / "README-series_to_2t.md",
        _readme(
            pilot_root,
            t_horizon,
            n_steps,
            n_realizations,
            _wealth_volume_band_bounds(rows),
        ),
    )
    return paths


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-root", type=Path, default=project_root / "Results" / "pilots" / "main",
        help="raiz do piloto persistido (padrão: Results/pilots/main)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=project_root / "Results" / "pilots" / "main" / "figures",
        help="diretório dos formatos publicados",
    )
    arguments = parser.parse_args()
    for path in generate_publication_figures(arguments.pilot_root, arguments.output_dir):
        print(path)


if __name__ == "__main__":
    main()
