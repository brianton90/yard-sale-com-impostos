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
)


_REGIMES = ("none", "transaction", "wealth")
_REQUIRED_ARRAYS = ("series_steps", *STABILITY_METRICS)


def _load_rows(pilot_root: Path) -> tuple[list[dict[str, Any]], int, int, int]:
    """Lê as séries brutas necessárias e calcula média e EP por realização/passos."""
    configurations: list[tuple[str, Any]] = []
    datasets_by_regime: list[tuple[str, Any, dict[str, list[dict[str, np.ndarray]]]]] = []
    for regime in _REGIMES:
        regime_root = pilot_root / "regimes" / regime
        protocol = read_json(regime_root / "protocol.json")
        margins = stability_margins_from_document(read_json(regime_root / "stability_margins.json"))
        config = pilot_config_from_protocol_document(protocol, margins)
        if config.regime != regime:
            raise ValueError(f"metadado de regime incompatível em {regime_root}")
        datasets: dict[str, list[dict[str, np.ndarray]]] = {key.tag: [] for key in config.configurations}
        for realization_id in range(config.n_realizations):
            raw_root = regime_root / "raw" / f"realization_{realization_id:03d}"
            for key in config.configurations:
                with np.load(raw_root / f"{key.tag}.npz", allow_pickle=False) as archive:
                    if any(name not in archive.files for name in _REQUIRED_ARRAYS):
                        raise ValueError(f"série persistida incompleta: {raw_root / f'{key.tag}.npz'}")
                    datasets[key.tag].append({name: archive[name].copy() for name in _REQUIRED_ARRAYS})
        configurations.append((regime, config))
        datasets_by_regime.append((regime, config, datasets))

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
    for regime, config, datasets_by_tag in datasets_by_regime:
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
                        "regime": regime,
                        "tax_rate": key.tax_rate,
                        "metric": metric,
                        "step": int(step),
                        "mean": float(point_mean),
                        "standard_error": float(point_standard_error),
                    }
                    for step, point_mean, point_standard_error in zip(steps, mean, standard_error)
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
Esta pasta contém seis figuras separadas por indicador e duas versões combinadas. Para regenerar **somente estas oito figuras** nos formatos PNG e PDF, sem executar simulação, rode uma vez na raiz do projeto:
```bash
.venv/bin/python -m analysis.generate_series_to_2t_publication
```
O comando lê exclusivamente os metadados
`{pilot_root}/regimes/{{none,transaction,wealth}}/{{protocol.json,stability_margins.json}}`
e os arrays `series_steps`, `gini`, `max_share` e `volume` de
`{pilot_root}/regimes/{{none,transaction,wealth}}/raw/realization_*/{{configuration_tag}}.npz`.
A rodada confirmada tem `R = {n_realizations}`, `T = {t_horizon}` e `2T = {n_steps}`. O trecho até T é o prefixo das mesmas realizações continuadas até 2T, e somente os passos efetivamente registrados são desenhados.

## Arquivos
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
Os arquivos brutos e os artefatos de cada regime são preservados. O comando atualiza os 16 arquivos de figura acima e este README.
"""


def generate_publication_figures(pilot_root: Path, output_dir: Path) -> tuple[Path, ...]:
    """Gera os oito pares PNG/PDF a partir do piloto persistido."""
    pilot_root = Path(pilot_root)
    output_dir = Path(output_dir)
    rows, t_horizon, n_steps, n_realizations = _load_rows(pilot_root)
    paths = (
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
