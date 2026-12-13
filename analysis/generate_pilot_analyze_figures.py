"""Gera as duas figuras comparativas a partir do piloto persistido, sem simular."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from analysis.statistics import series_mean_and_standard_error
from analysis.stability import STABILITY_METRICS, final_tail_windows
from experiments.pilot_configuration import (
    pilot_config_from_protocol_document,
    stability_margins_from_document,
)
from experiments.storage import atomic_write_text, read_json
from visualization.pilot_plots import (
    plot_cross_regime_series_to_2t,
    plot_cross_regime_stabilization_diagnostic,
)


_REGIMES = ("none", "transaction", "wealth")
_FIGURE_NAMES = (
    "series_temporal_regimes_2T.png",
    "diagnostico_estabilizacao_regimes.png",
)


def _load_series_rows(pilot_root: Path) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Carrega e agrega as séries persistidas dos três fluxos de regime."""
    loaded = []
    for regime in _REGIMES:
        pilot_dir = pilot_root / "regimes" / regime
        protocol = read_json(pilot_dir / "protocol.json")
        margins_document = read_json(pilot_dir / "stability_margins.json")
        config = pilot_config_from_protocol_document(
            protocol, stability_margins_from_document(margins_document),
        )
        margins = stability_margins_from_document(margins_document)
        datasets: dict[str, list[dict[str, np.ndarray]]] = {key.tag: [] for key in config.configurations}
        for realization_id in range(config.n_realizations):
            raw_dir = pilot_dir / "raw" / f"realization_{realization_id:03d}"
            for key in config.configurations:
                with np.load(raw_dir / f"{key.tag}.npz", allow_pickle=False) as archive:
                    datasets[key.tag].append({
                        name: archive[name].copy() for name in ("series_steps", *STABILITY_METRICS)
                    })
        loaded.append((regime, config, margins, datasets))

    _, reference_config, reference_margins, _ = loaded[0]
    for regime, config, margins, _ in loaded[1:]:
        if (
            config.t_horizon != reference_config.t_horizon
            or config.n_steps != reference_config.n_steps
            or config.n_realizations != reference_config.n_realizations
            or config.snapshot_interval != reference_config.snapshot_interval
            or margins != reference_margins
        ):
            raise ValueError(f"piloto do regime {regime} não é comparável ao piloto base")

    rows: list[dict[str, Any]] = []
    for regime, config, _, by_tag in loaded:
        for key in config.configurations:
            datasets = by_tag[key.tag]
            steps = datasets[0]["series_steps"]
            if any(not np.array_equal(data["series_steps"], steps) for data in datasets[1:]):
                raise ValueError(f"passos incompatíveis em {key.tag}")
            for metric in STABILITY_METRICS:
                mean, standard_error = series_mean_and_standard_error(
                    np.stack([data[metric] for data in datasets])
                )
                rows.extend({
                    "configuration_tag": key.tag,
                    "regime": regime,
                    "tax_rate": key.tax_rate,
                    "metric": metric,
                    "step": int(step),
                    "mean": float(point_mean),
                    "standard_error": float(point_standard_error),
                } for step, point_mean, point_standard_error in zip(steps, mean, standard_error))

    last_window = final_tail_windows(reference_config.n_steps, reference_margins)[-1]
    window_width = last_window.end - last_window.start + 1
    return rows, reference_config.t_horizon, reference_config.n_steps, window_width, reference_config.n_realizations


def _readme(
    pilot_root: Path,
    t_horizon: int,
    n_steps: int,
    window_width: int,
    n_realizations: int,
) -> str:
    configuration_lines = "\n".join((
        "- `none` (sem imposto, τ = 0)",
        "- `transaction_tau0.05`, `transaction_tau0.1`, `transaction_tau0.2`, `transaction_tau0.3`",
        "- `wealth_tau0.05`, `wealth_tau0.1`, `wealth_tau0.2`, `wealth_tau0.3`",
    ))
    return f"""# Figuras comparativas de estabilização do piloto

## Fonte e configurações

As figuras usam exclusivamente os artefatos persistidos do piloto principal em
`{pilot_root}`. Os dados numéricos são os arrays `series_steps`, `gini`,
`max_share` e `volume` dos arquivos
`{pilot_root}/regimes/{{none,transaction,wealth}}/raw/realization_*/{{configuration_tag}}.npz`.
Os metadados e a regra de estabilização foram lidos de
`{pilot_root}/regimes/{{none,transaction,wealth}}/protocol.json` e
`{pilot_root}/regimes/{{none,transaction,wealth}}/stability_margins.json`.
Nenhuma simulação foi executada e nenhum artefato do piloto foi alterado.

Configurações exibidas:
{configuration_lines}

Todas têm `R = {n_realizations}`, `T = {t_horizon}` e `2T = {n_steps}` passos.
`T` é o prefixo da mesma trajetória cujo horizonte total é `2T`.

## Arquivos

- `series_temporal_regimes_2T.png`: médias das três séries até 2T, em uma grade
  de indicadores (linhas) por regimes (colunas). As taxas τ aparecem na legenda
  de cada regime tributado.
- `diagnostico_estabilizacao_regimes.png`: para cada indicador e regime, a linha
  superior mostra a média móvel e a linha tracejada colorida mostra a referência;
  a linha inferior mostra o erro-padrão (EP) da média por passo.

## Referência de estabilização e incerteza

A referência reproduz exatamente a usada por
`visualization.pilot_plots.plot_stabilization_process`: para cada configuração e
indicador, ela é `smooth[-1]`, onde `smooth = _trailing_mean(steps, mean, {window_width})`.
Portanto, é a **última média móvel de {window_width} passos em 2T**, calculada na
série de médias entre realizações. A série temporal persiste todos os passos, de modo
a referência final usa os passos 1751, 1752, …, 2000 (250 observações). A largura
{window_width} vem da última janela final de 2T da regra do piloto: cauda
`floor(2000 × 0.5) = 1000`, dividida em `K = 4` janelas inclusivas de 250 passos;
a última é 1751–2000.

A incerteza temporal está disponível e é derivável dos dados brutos persistidos.
Em cada passo e configuração, o gráfico usa `EP = desvio-padrão amostral entre as
{n_realizations} realizações / sqrt({n_realizations})`, isto é, o EP da média da
série naquele passo. Esse EP não é uma banda de confiança temporal nem o
`standard_error` das comparações pareadas de estabilidade; estas últimas estão nas
tabelas `stability_comparisons.csv` por janela, e não formam uma série temporal.

## Limitações

O diagnóstico mostra a referência operacional do código atual e a precisão da
média entre realizações. Ele não demonstra equilíbrio matemático. A média móvel
é calculada sobre médias por passo, enquanto a decisão de estabilização também
compara médias temporais por realização em janelas finais com IC bilateral
de Student-t e margens configuradas.
"""


def generate_figures(pilot_root: Path, output_dir: Path) -> tuple[Path, Path]:
    """Gera o conjunto de duas figuras em um diretório publicado atomicamente."""
    pilot_root = Path(pilot_root)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"destino já existe: {output_dir}")

    rows, t_horizon, n_steps, window_width, n_realizations = _load_series_rows(pilot_root)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".analyze-", dir=output_dir.parent))
    try:
        series_path = plot_cross_regime_series_to_2t(rows, staging_dir / _FIGURE_NAMES[0], t_horizon)
        diagnostic_path = plot_cross_regime_stabilization_diagnostic(
            rows, staging_dir / _FIGURE_NAMES[1], t_horizon, window_width,
        )
        atomic_write_text(
            staging_dir / "README.md",
            _readme(pilot_root, t_horizon, n_steps, window_width, n_realizations),
        )
        pngs = sorted(path.name for path in staging_dir.glob("*.png"))
        if pngs != sorted(_FIGURE_NAMES):
            raise RuntimeError("a geração não produziu exatamente as duas figuras esperadas")
        os.replace(staging_dir, output_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return output_dir / series_path.name, output_dir / diagnostic_path.name


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    figures = generate_figures(
        project_root / "Results" / "pilots" / "main",
        project_root / "Results" / "pilots" / "analyze",
    )
    for figure in figures:
        print(figure)


if __name__ == "__main__":
    main()
