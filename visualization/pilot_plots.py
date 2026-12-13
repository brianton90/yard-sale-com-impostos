import os
from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from analysis.stability import STABILITY_METRICS


_LABELS = {
    "gini": "Gini",
    "max_share": "Participação máxima",
    "volume": "Volume bruto / W₀",
}


def _finish(fig: plt.Figure, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.", suffix=output_path.suffix, dir=output_path.parent,
    )
    os.close(descriptor)
    try:
        fig.tight_layout()
        fig.savefig(temporary_name, dpi=150)
        os.replace(temporary_name, output_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    finally:
        plt.close(fig)
    return output_path


def _finish_many(fig: plt.Figure, output_paths: tuple[Path, ...], png_dpi: int) -> tuple[Path, ...]:
    """Salva uma figura em vários formatos com substituição atômica por arquivo."""
    temporary_paths: list[tuple[Path, Path]] = []
    try:
        for output_path in output_paths:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{output_path.stem}.", suffix=output_path.suffix, dir=output_path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            save_kwargs: dict[str, Any] = {"format": output_path.suffix.lstrip(".")}
            if output_path.suffix.lower() == ".png":
                save_kwargs["dpi"] = png_dpi
            fig.savefig(temporary_path, **save_kwargs)
            temporary_paths.append((temporary_path, output_path))
        for temporary_path, output_path in temporary_paths:
            os.replace(temporary_path, output_path)
    except BaseException:
        for temporary_path, _ in temporary_paths:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        plt.close(fig)
    return output_paths


_REGIME_ORDER = ("none", "wealth", "transaction")
_LINE_STYLES = ("-", "--", "-.", ":")
_MAX_TAGS_WITH_BAND = 4


def _series_by_metric_and_tag(
    rows: list[dict[str, Any]], all_tags: list[str],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for metric in STABILITY_METRICS:
        for tag in all_tags:
            values = [row for row in rows if row["metric"] == metric and row["configuration_tag"] == tag]
            series[(metric, tag)] = (
                np.asarray([int(row["step"]) for row in values]),
                np.asarray([float(row["mean"]) for row in values]),
                np.asarray([float(row["standard_error"]) for row in values]),
            )
    return series


def _regimes_for_tags(all_tags: list[str]) -> list[str]:
    present = {tag.split("_")[0] for tag in all_tags}
    return [regime for regime in _REGIME_ORDER if regime in present] + sorted(present - set(_REGIME_ORDER))


def plot_series_to_2t(
    rows: list[dict[str, Any]],
    output_path: Path,
    t_horizon: int,
    window_limits: tuple[int, ...],
) -> Path:
    all_tags = list(dict.fromkeys(str(row["configuration_tag"]) for row in rows))
    colors = _regime_colors(all_tags)
    regimes = _regimes_for_tags(all_tags)
    n_columns = max(len(regimes), 1)
    fig, axes = plt.subplots(
        3, n_columns, figsize=(5.5 * n_columns + 1.5, 10), sharex=True, sharey="row", squeeze=False,
    )
    series = _series_by_metric_and_tag(rows, all_tags)
    all_steps = np.concatenate([steps for steps, _, _ in series.values() if len(steps)])
    x_min, x_max = float(all_steps.min()), float(all_steps.max())
    x_ticks = [tick for tick in (t_horizon, 2 * t_horizon) if x_min <= tick <= x_max]
    x_tick_labels = [f"T\n{t_horizon}" if tick == t_horizon else f"2T\n{2 * t_horizon}" for tick in x_ticks]
    for column, regime in enumerate(regimes):
        tags = [tag for tag in all_tags if tag.split("_")[0] == regime]
        draw_band = len(tags) <= _MAX_TAGS_WITH_BAND
        reference_tags = [tag for tag in all_tags if tag.split("_")[0] == "none"] if regime != "none" else []
        for row_index, metric in enumerate(STABILITY_METRICS):
            axis = axes[row_index, column]
            for tag in reference_tags:
                steps, mean, _ = series[(metric, tag)]
                axis.plot(steps, mean, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, zorder=1,
                          label="none (referência)" if row_index == 0 else None)
            for position, tag in enumerate(tags):
                steps, mean, standard_error = series[(metric, tag)]
                axis.plot(steps, mean, color=colors[tag], linestyle=_LINE_STYLES[position % len(_LINE_STYLES)],
                          linewidth=1.4, zorder=3, label=tag if row_index == 0 else None)
                if draw_band:
                    axis.fill_between(steps, mean - standard_error, mean + standard_error,
                                      color=colors[tag], alpha=0.08, linewidth=0, zorder=2)
            for limit in window_limits:
                axis.axvline(limit, color="gray", linestyle=":", linewidth=0.7, alpha=0.8, zorder=0,
                             label="limites de janela" if row_index == 0 and limit == window_limits[0] else None)
            axis.axvline(t_horizon, color="black", linestyle="--", linewidth=1.0, zorder=1)
            axis.axvline(2 * t_horizon, color="black", linestyle="-", linewidth=1.0, zorder=1)
            axis.set_xscale("linear")
            axis.set_xlim(x_min, x_max)
            axis.set_xticks(x_ticks, x_tick_labels)
            axis.minorticks_off()
            axis.grid(True, linestyle="--", alpha=0.35)
            if column == 0:
                axis.set_ylabel(_LABELS[metric])
            if row_index == 0:
                handles, labels = axis.get_legend_handles_labels()
                axis.legend(handles, labels, title=regime, fontsize=8, title_fontsize=9, ncol=2,
                            loc="lower center", bbox_to_anchor=(0.5, 1.08), frameon=False)
        axes[-1, column].set_xlabel("Passo de Monte Carlo")
    fig.suptitle(
        f"Séries médias até 2T = {2 * t_horizon} passos (horizonte total);\n"
        f"T = {t_horizon} é o prefixo; janelas finais de T e de 2T"
    )
    return _finish(fig, output_path)


def plot_series_to_2t_loglog(
    rows: list[dict[str, Any]],
    output_path: Path,
    t_horizon: int,
    window_limits: tuple[int, ...],
) -> Path:
    all_tags = list(dict.fromkeys(str(row["configuration_tag"]) for row in rows))
    colors = _regime_colors(all_tags)
    regimes = _regimes_for_tags(all_tags)
    n_columns = max(len(regimes), 1)
    fig, axes = plt.subplots(
        3, n_columns, figsize=(5.5 * n_columns + 1.5, 10), sharex=True, sharey="row", squeeze=False,
    )
    series = _series_by_metric_and_tag(rows, all_tags)
    positive_steps = [steps[steps > 0] for steps, _, _ in series.values() if np.any(steps > 0)]
    x_min = min(float(steps.min()) for steps in positive_steps)
    x_max = max(float(steps.max()) for steps in positive_steps)
    for column, regime in enumerate(regimes):
        tags = [tag for tag in all_tags if tag.split("_")[0] == regime]
        draw_band = len(tags) <= _MAX_TAGS_WITH_BAND
        reference_tags = [tag for tag in all_tags if tag.split("_")[0] == "none"] if regime != "none" else []
        for row_index, metric in enumerate(STABILITY_METRICS):
            axis = axes[row_index, column]
            for tag in reference_tags:
                steps, mean, _ = series[(metric, tag)]
                valid = (steps > 0) & (mean > 0)
                axis.plot(steps[valid], mean[valid], color="gray", linestyle="--", linewidth=0.8, alpha=0.6,
                          zorder=1, label="none (referência)" if row_index == 0 else None)
            for position, tag in enumerate(tags):
                steps, mean, standard_error = series[(metric, tag)]
                valid = (steps > 0) & (mean > 0)
                axis.plot(steps[valid], mean[valid], color=colors[tag],
                          linestyle=_LINE_STYLES[position % len(_LINE_STYLES)], linewidth=1.4, zorder=3,
                          label=tag if row_index == 0 else None)
                positive_band = valid & (mean - standard_error > 0)
                if draw_band and np.any(positive_band):
                    axis.fill_between(steps[positive_band], (mean - standard_error)[positive_band],
                                      (mean + standard_error)[positive_band], color=colors[tag], alpha=0.08,
                                      linewidth=0, zorder=2)
            for limit in window_limits:
                if x_min <= limit <= x_max:
                    axis.axvline(limit, color="gray", linestyle=":", linewidth=0.7, alpha=0.8, zorder=0,
                                 label="limites de janela" if row_index == 0 and limit == window_limits[0] else None)
            if x_min <= t_horizon <= x_max:
                axis.axvline(t_horizon, color="black", linestyle="--", linewidth=1.0, zorder=1)
            if x_min <= 2 * t_horizon <= x_max:
                axis.axvline(2 * t_horizon, color="black", linestyle="-", linewidth=1.0, zorder=1)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(x_min, x_max)
            axis.grid(True, which="both", linestyle="--", alpha=0.35)
            if column == 0:
                axis.set_ylabel(f"{_LABELS[metric]} (log)")
            if row_index == 0:
                handles, labels = axis.get_legend_handles_labels()
                axis.legend(handles, labels, title=regime, fontsize=8, title_fontsize=9, ncol=2,
                            loc="lower center", bbox_to_anchor=(0.5, 1.08), frameon=False)
        axes[-1, column].set_xlabel("Passo de Monte Carlo (log; diagnóstico exploratório)")
    fig.suptitle(
        f"Diagnóstico exploratório log-log das séries até 2T = {2 * t_horizon};\n"
        f"T = {t_horizon} é o prefixo; observações x/y não positivas são omitidas"
    )
    return _finish(fig, output_path)


def plot_final_windows_comparison(rows: list[dict[str, Any]], output_path: Path) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=False)
    horizons = sorted({int(row["horizon"]) for row in rows})
    group_names = {horizon: ("janelas de T" if position == 0 else "janelas de 2T")
                   for position, horizon in enumerate(horizons)}
    for axis, metric in zip(axes, STABILITY_METRICS):
        selected = [row for row in rows if row["metric"] == metric]
        tags = list(dict.fromkeys(str(row["configuration_tag"]) for row in selected))
        for position, tag in enumerate(tags):
            values = [row for row in selected if row["configuration_tag"] == tag]
            values.sort(key=lambda row: (int(row["horizon"]), int(row["window_index"])))
            x = np.arange(len(values), dtype=float) + position * 0.05
            mean = np.asarray([float(row["mean"]) for row in values])
            standard_error = np.asarray([float(row["standard_error"]) for row in values])
            if position == 0:
                for horizon in horizons:
                    indexes = [i for i, row in enumerate(values) if int(row["horizon"]) == horizon]
                    if indexes:
                        start, stop = indexes[0] - 0.5, indexes[-1] + 0.5
                        axis.axvspan(start, stop, color="gray", alpha=0.08 if horizon == horizons[0] else 0.16, zorder=0)
                        axis.text((start + stop) / 2, 1.01, f"{group_names[horizon]} (passo {horizon})",
                                  transform=axis.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
            axis.errorbar(x, mean, yerr=standard_error, marker="o", capsize=2, linewidth=0.9, label=tag)
        axis.set_ylabel(_LABELS[metric])
        axis.set_xlabel("Janelas finais ordenadas: janelas de T (prefixo), depois janelas de 2T (horizonte total)")
        axis.margins(x=0.01)
        axis.grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.suptitle("Médias temporais das janelas finais ± EP (T = prefixo; 2T = horizonte total)", y=0.995)
    return _finish(fig, output_path)


def _trailing_mean(steps: np.ndarray, values: np.ndarray, width: int) -> np.ndarray:
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    first = np.searchsorted(steps, steps - width, side="right")
    count = np.arange(1, len(values) + 1) - first
    return (cumulative[1:] - cumulative[first]) / count


def _regime_colors(tags: list[str]) -> dict[str, Any]:
    groups: dict[str, list[str]] = {}
    for tag in tags:
        groups.setdefault(tag.split("_")[0], []).append(tag)
    palettes = {"none": "Greys", "wealth": "Blues", "transaction": "Oranges"}
    colors: dict[str, Any] = {}
    for regime, members in groups.items():
        cmap = plt.get_cmap(palettes.get(regime, "Greens"))
        for position, tag in enumerate(members):
            colors[tag] = cmap(0.95 if len(members) == 1 else 0.4 + 0.55 * position / (len(members) - 1))
    return colors


def plot_stabilization_process(
    rows: list[dict[str, Any]],
    output_path: Path,
    t_horizon: int,
    window_width: int,
    margins: dict[str, tuple[float, float]],
    statuses: dict[str, str],
) -> Path:
    """Distância da média móvel de cada cenário ao valor da janela final de 2T, em unidades da margem.

    ``margins[metric]`` = (margem absoluta, margem relativa); a curva cruza a linha 1
    quando a média móvel entra na margem de estabilidade. ``statuses`` mapeia
    configuração -> status conjunto, exibido na legenda.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    floor_value = 1e-2
    plotted_steps: list[np.ndarray] = []
    all_tags = list(dict.fromkeys(str(row["configuration_tag"]) for row in rows))
    colors = _regime_colors(all_tags)
    for axis, metric in zip(axes, STABILITY_METRICS):
        selected = [row for row in rows if row["metric"] == metric]
        absolute, relative = margins[metric]
        for tag in all_tags:
            values = sorted((row for row in selected if row["configuration_tag"] == tag), key=lambda row: int(row["step"]))
            if not values:
                continue
            steps = np.asarray([int(row["step"]) for row in values])
            mean = np.asarray([float(row["mean"]) for row in values])
            smooth = _trailing_mean(steps, mean, window_width)
            reference = float(smooth[-1])
            width_offset = window_width - 1
            margin = max(absolute, relative * abs(reference))
            distance = np.maximum(np.abs(smooth - reference) / margin, floor_value)
            full = steps >= steps[0] + width_offset
            plotted_steps.append(steps[full])
            axis.plot(
                steps[full], distance[full], linewidth=1.4, color=colors[tag],
                label=f"{tag} [{statuses.get(tag, 'not_assessed')}]",
            )
        axis.axhline(1.0, color="red", linestyle="-", linewidth=1.0, label="margem de estabilidade" if metric == "gini" else None)
        axis.axvline(t_horizon, color="black", linestyle="--", linewidth=1.0, label="T" if metric == "gini" else None)
        axis.set_yscale("log")
        axis.set_ylim(bottom=floor_value * 0.8)
        axis.set_ylabel(f"{_LABELS[metric]}\n|média móvel − valor final| / margem")
        axis.grid(True, which="both", linestyle="--", alpha=0.3)
    if plotted_steps:
        axes[-1].set_xlim(min(float(item.min()) for item in plotted_steps if len(item)),
                          max(float(item.max()) for item in plotted_steps if len(item)))
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="cenário [status conjunto]", title_fontsize=8)
    axes[-1].set_xlabel("Passo de Monte Carlo")
    fig.suptitle(
        f"Processo de estabilização: distância ao valor da janela final de 2T (média móvel de {window_width} passos, só janelas completas); "
        "abaixo de 1 = dentro da margem"
    )
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    return _finish(fig, output_path)


def _analysis_regime_label(regime: str) -> str:
    return {
        "none": "Sem imposto",
        "transaction": "Imposto sobre transação",
        "wealth": "Imposto sobre riqueza",
    }.get(regime, regime)


def _analysis_tag_label(tag: str) -> str:
    if tag == "none":
        return "sem imposto (τ = 0)"
    return f"τ = {tag.rsplit('tau', maxsplit=1)[-1]}"


def plot_cross_regime_series_to_2t(
    rows: list[dict[str, Any]], output_path: Path, t_horizon: int,
) -> Path:
    """Plota as médias temporais de todos os regimes em painéis comparáveis."""
    regimes = ("none", "transaction", "wealth")
    tags_by_regime = {
        regime: list(dict.fromkeys(
            str(row["configuration_tag"]) for row in rows if row["regime"] == regime
        ))
        for regime in regimes
    }
    fig, axes = plt.subplots(
        len(STABILITY_METRICS), len(regimes), figsize=(17, 10.5), sharex=True, sharey="row", squeeze=False,
    )
    x_max = max(int(row["step"]) for row in rows)
    for column, regime in enumerate(regimes):
        tags = tags_by_regime[regime]
        colors = _regime_colors(tags)
        for row_index, metric in enumerate(STABILITY_METRICS):
            axis = axes[row_index, column]
            for position, tag in enumerate(tags):
                values = [
                    row for row in rows
                    if row["configuration_tag"] == tag and row["metric"] == metric
                ]
                values.sort(key=lambda row: int(row["step"]))
                axis.plot(
                    [int(row["step"]) for row in values], [float(row["mean"]) for row in values],
                    color=colors[tag], linestyle=_LINE_STYLES[position % len(_LINE_STYLES)], linewidth=1.6,
                    label=_analysis_tag_label(tag),
                )
            axis.axvline(t_horizon, color="black", linestyle="--", linewidth=0.9)
            axis.axvline(2 * t_horizon, color="black", linestyle="-", linewidth=0.9)
            axis.set_xlim(0, x_max)
            axis.set_xticks((t_horizon, 2 * t_horizon), (f"T\n{t_horizon}", f"2T\n{2 * t_horizon}"))
            axis.grid(True, linestyle="--", alpha=0.35)
            if column == 0:
                axis.set_ylabel(_LABELS[metric])
            if row_index == 0:
                axis.set_title(_analysis_regime_label(regime), fontweight="bold")
                axis.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)
        axes[-1, column].set_xlabel("Passo de Monte Carlo")
    fig.suptitle(
        f"Séries temporais por regime até 2T = {2 * t_horizon} passos (horizonte total)\n"
        f"T = {t_horizon} passos é o prefixo da mesma trajetória",
        fontsize=14,
    )
    return _finish(fig, output_path)


def plot_cross_regime_stabilization_diagnostic(
    rows: list[dict[str, Any]], output_path: Path, t_horizon: int, window_width: int,
) -> Path:
    """Mostra médias móveis, sua referência final e EP por passo para cada regime."""
    regimes = ("none", "transaction", "wealth")
    tags_by_regime = {
        regime: list(dict.fromkeys(
            str(row["configuration_tag"]) for row in rows if row["regime"] == regime
        ))
        for regime in regimes
    }
    fig, axes = plt.subplots(
        2 * len(STABILITY_METRICS), len(regimes), figsize=(17, 17), sharex="col", squeeze=False,
    )
    x_max = max(int(row["step"]) for row in rows)
    for metric_index, metric in enumerate(STABILITY_METRICS):
        mean_row = 2 * metric_index
        uncertainty_row = mean_row + 1
        for column, regime in enumerate(regimes):
            mean_axis = axes[mean_row, column]
            uncertainty_axis = axes[uncertainty_row, column]
            tags = tags_by_regime[regime]
            colors = _regime_colors(tags)
            for position, tag in enumerate(tags):
                values = [
                    row for row in rows
                    if row["configuration_tag"] == tag and row["metric"] == metric
                ]
                values.sort(key=lambda row: int(row["step"]))
                steps = np.asarray([int(row["step"]) for row in values])
                mean = np.asarray([float(row["mean"]) for row in values])
                standard_error = np.asarray([float(row["standard_error"]) for row in values])
                smooth = _trailing_mean(steps, mean, window_width)
                label = _analysis_tag_label(tag)
                mean_axis.plot(
                    steps, smooth, color=colors[tag], linestyle=_LINE_STYLES[position % len(_LINE_STYLES)],
                    linewidth=1.4, label=label,
                )
                mean_axis.axhline(smooth[-1], color=colors[tag], linestyle=":", linewidth=1.1)
                uncertainty_axis.plot(
                    steps, standard_error, color=colors[tag],
                    linestyle=_LINE_STYLES[position % len(_LINE_STYLES)], linewidth=1.35, label=label,
                )
            for axis in (mean_axis, uncertainty_axis):
                axis.axvline(t_horizon, color="black", linestyle="--", linewidth=0.8)
                axis.axvline(2 * t_horizon, color="black", linestyle="-", linewidth=0.8)
                axis.set_xlim(0, x_max)
                axis.set_xticks((t_horizon, 2 * t_horizon), (f"T\n{t_horizon}", f"2T\n{2 * t_horizon}"))
                axis.grid(True, linestyle="--", alpha=0.35)
            if column == 0:
                mean_axis.set_ylabel(f"{_LABELS[metric]}\nmédia móvel")
                uncertainty_axis.set_ylabel(f"{_LABELS[metric]}\nEP da média")
            if metric_index == 0:
                mean_axis.set_title(_analysis_regime_label(regime), fontweight="bold")
                mean_axis.legend(
                    fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False,
                )
            if metric_index == 0 and column == 0:
                mean_axis.text(
                    0.01, 0.03, "linha pontilhada = referência final",
                    transform=mean_axis.transAxes, fontsize=8, va="bottom",
                )
        axes[uncertainty_row, -1].set_xlabel("Passo de Monte Carlo")
    fig.suptitle(
        f"Diagnóstico de estabilização: média móvel de {window_width} passos e referência final\n"
        f"Referência = última média móvel em 2T = {2 * t_horizon}; EP entre realizações por passo",
        fontsize=14,
    )
    return _finish(fig, output_path)


_PUBLICATION_REGIMES = ("none", "transaction", "wealth")
_PUBLICATION_TAX_RATES = (0.05, 0.10, 0.20, 0.30)
_PUBLICATION_LINEWIDTH = 1.2
_WEALTH_DISPLAY_MAX_STEP = 250
_WEALTH_X_TICKS = tuple(range(0, _WEALTH_DISPLAY_MAX_STEP + 1, 25))
_PUBLICATION_COLORS = {
    "none": {0.0: "#000000"},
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
_PUBLICATION_TITLES = {
    "none": "Sem imposto",
    "transaction": "Imposto sobre transações",
    "wealth": "Imposto sobre a riqueza",
}
_PUBLICATION_ROW_LABELS = {
    "gini": "Coeficiente de Gini",
    "max_share": "Participação do agente\nmais rico (%)",
    "volume": "Volume bruto transacionado\n/ W₀",
}
_PUBLICATION_ROW_ORDER = ("gini", "max_share", "volume")
_WEALTH_Y_LIMITS = {
    "gini": (0.0, 0.6),
    "max_share": (0.0, 0.002),
    "volume": (0.08, 0.15),
}


def _publication_series(
    rows: list[dict[str, Any]], tag: str, metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = sorted(
        (row for row in rows if str(row["configuration_tag"]) == tag and row["metric"] == metric),
        key=lambda row: int(row["step"]),
    )
    if not values:
        raise ValueError(f"série ausente para {tag}/{metric}")
    return (
        np.asarray([int(row["step"]) for row in values]),
        np.asarray([float(row["mean"]) for row in values]),
        np.asarray([float(row["standard_error"]) for row in values]),
    )


def _publication_tags(rows: list[dict[str, Any]]) -> dict[str, dict[float, str]]:
    tags: dict[str, dict[float, str]] = {regime: {} for regime in _PUBLICATION_REGIMES}
    available_regimes = {str(row["regime"]) for row in rows}
    missing_regimes = [regime for regime in _PUBLICATION_REGIMES if regime not in available_regimes]
    if missing_regimes:
        raise ValueError(f"regimes ausentes para a figura comparativa: {', '.join(missing_regimes)}")
    none_tags = {str(row["configuration_tag"]) for row in rows if row["regime"] == "none"}
    if none_tags != {"none"}:
        raise ValueError("o painel sem imposto exige exatamente a configuração 'none'")
    tags["none"][0.0] = "none"
    for regime in ("transaction", "wealth"):
        for row in rows:
            if row["regime"] != regime:
                continue
            rate = float(row["tax_rate"])
            if rate not in _PUBLICATION_TAX_RATES:
                raise ValueError(f"alíquota não suportada em {regime}: {rate:g}")
            previous = tags[regime].setdefault(rate, str(row["configuration_tag"]))
            if previous != str(row["configuration_tag"]):
                raise ValueError(f"alíquota duplicada em {regime}: {rate:g}")
        missing_rates = [rate for rate in _PUBLICATION_TAX_RATES if rate not in tags[regime]]
        if missing_rates:
            displayed = ", ".join(f"{rate:.0%}" for rate in missing_rates)
            raise ValueError(f"alíquotas solicitadas indisponíveis em {regime}: {displayed}")
    return tags


def _publication_y_limits(
    regimes: tuple[str, ...],
    series_by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
    metrics: tuple[str, ...] = _PUBLICATION_ROW_ORDER,
) -> dict[str, tuple[float, float]]:
    """Retorna limites sem cortar bandas, exceto pelos limites fixos solicitados."""
    if regimes == ("wealth",):
        return {metric: _WEALTH_Y_LIMITS[metric] for metric in metrics}
    limits: dict[str, tuple[float, float]] = {}
    tick_steps = {"gini": 0.1, "max_share": 0.02, "volume": 0.02}
    for metric in metrics:
        values = [
            np.concatenate((mean - standard_error, mean + standard_error))
            for (tag, current_metric), (_, mean, standard_error) in series_by_key.items()
            if current_metric == metric
        ]
        observed = np.concatenate(values)
        lower = min(0.0, float(observed.min()))
        step = tick_steps[metric]
        upper = max(step, float(np.ceil(observed.max() / step) * step))
        limits[metric] = (lower, upper)
    return limits


def _publication_out_of_bounds(
    regimes: tuple[str, ...],
    limits: dict[str, tuple[float, float]],
    series_by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[str, float, float]]:
    conflicts: list[tuple[str, float, float]] = []
    if regimes != ("wealth",):
        return conflicts
    for metric in limits:
        values = [
            np.concatenate((mean - standard_error, mean + standard_error))
            for (tag, current_metric), (_, mean, standard_error) in series_by_key.items()
            if current_metric == metric
        ]
        observed = np.concatenate(values)
        lower, upper = limits[metric]
        if observed.min() < lower or observed.max() > upper:
            conflicts.append((metric, float(observed.min()), float(observed.max())))
    return conflicts


def _plot_publication_panel(
    rows: list[dict[str, Any]],
    png_output_path: Path,
    pdf_output_path: Path,
    t_horizon: int,
    n_steps: int,
    regimes: tuple[str, ...],
    metrics: tuple[str, ...] = _PUBLICATION_ROW_ORDER,
) -> tuple[Path, Path]:
    tags_by_regime = _publication_tags(rows)
    all_steps = np.asarray([int(row["step"]) for row in rows])
    recorded_x_min, recorded_x_max = int(all_steps.min()), int(all_steps.max())
    if n_steps != 2 * t_horizon:
        raise ValueError("o horizonte total deve ser exatamente 2T")
    if recorded_x_max != n_steps:
        raise ValueError(f"o último passo registrado ({recorded_x_max}) difere de 2T ({n_steps})")
    if recorded_x_min > t_horizon or t_horizon > recorded_x_max:
        raise ValueError("T não está no intervalo dos passos registrados")
    series_by_key = {
        (tag, metric): _publication_series(rows, tag, metric)
        for regime in regimes for tag in tags_by_regime[regime].values()
        for metric in metrics
    }
    for steps, _, _ in series_by_key.values():
        if t_horizon not in steps or n_steps not in steps:
            raise ValueError("as séries precisam registrar T e 2T")
    y_limits = _publication_y_limits(regimes, series_by_key, metrics)
    conflicts = _publication_out_of_bounds(regimes, y_limits, series_by_key)
    if conflicts:
        import warnings
        details = ", ".join(f"{metric}: [{minimum:.6g}, {maximum:.6g}]" for metric, minimum, maximum in conflicts)
        warnings.warn(
            f"dados da figura de riqueza excedem os limites fixos e serão cortados: {details}",
            RuntimeWarning,
            stacklevel=2,
        )

    wealth_only = regimes == ("wealth",)
    overlay_none_transaction = regimes == ("none", "transaction")
    regime_groups = (regimes,) if overlay_none_transaction else tuple((regime,) for regime in regimes)
    display_x_limits = (
        (0, _WEALTH_DISPLAY_MAX_STEP)
        if wealth_only else (recorded_x_min, recorded_x_max)
    )
    figure_width = 16.0 / 2.54
    figure_height = (8.0 if len(metrics) == 1 else 15.0) / 2.54
    fig, axes = plt.subplots(
        len(metrics), len(regime_groups),
        figsize=(figure_width, figure_height),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for column, panel_regimes in enumerate(regime_groups):
        for row_index, metric in enumerate(metrics):
            axis = axes[row_index, column]
            for regime in panel_regimes:
                rates = (0.0,) if regime == "none" else _PUBLICATION_TAX_RATES
                for rate in rates:
                    tag = tags_by_regime[regime][rate]
                    steps, mean, standard_error = series_by_key[(tag, metric)]
                    if wealth_only:
                        display_stop = int(np.searchsorted(steps, _WEALTH_DISPLAY_MAX_STEP, side="right"))
                        steps = steps[:display_stop]
                        mean = mean[:display_stop]
                        standard_error = standard_error[:display_stop]
                    curve_color = _PUBLICATION_COLORS[regime][rate]
                    axis.fill_between(
                        steps,
                        mean - standard_error,
                        mean + standard_error,
                        color=curve_color,
                        alpha=0.10,
                        linewidth=0,
                        edgecolor="none",
                        zorder=1,
                    )
                    axis.plot(
                        steps,
                        mean,
                        color=curve_color,
                        linestyle="-",
                        linewidth=_PUBLICATION_LINEWIDTH,
                        marker=None,
                        solid_capstyle="butt",
                        zorder=4,
                    )
            if not wealth_only:
                axis.axvline(t_horizon, color="#808080", linestyle="--", linewidth=0.65, zorder=1)
                axis.axvline(n_steps, color="#808080", linestyle=":", linewidth=0.65, zorder=1)
            axis.set_xlim(*display_x_limits)
            axis.set_ylim(*y_limits[metric])
            axis.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.35)
            axis.tick_params(labelsize=8, width=0.6, length=3)
            if column == 0:
                axis.set_ylabel(_PUBLICATION_ROW_LABELS[metric], fontsize=8.5)
            if row_index == 0:
                title = (
                    "Sem imposto e imposto sobre transações"
                    if overlay_none_transaction else _PUBLICATION_TITLES[panel_regimes[0]]
                )
                axis.set_title(title, fontsize=9, pad=5)
            if metric == "max_share":
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in axes[-1, :]:
        if wealth_only:
            axis.set_xticks(_WEALTH_X_TICKS)
        else:
            axis.set_xticks((t_horizon, n_steps))
            axis.set_xticklabels(("T", "2T"), fontsize=8)
    fig.supxlabel(
        "Tempo t (passos de Monte Carlo)",
        fontsize=8.5,
        y=0.16 if len(metrics) == 1 else 0.085,
    )
    if overlay_none_transaction:
        legend_specs = (
            ("none", 0.0, "Sem imposto"),
            *(("transaction", rate, f"Transações {rate:.0%}") for rate in _PUBLICATION_TAX_RATES),
        )
        legend_title = "Regime / alíquota"
        legend_columns = 5
        legend_fontsize = 7.2
        legend_handlelength = 1.8
        legend_columnspacing = 0.75
    else:
        taxed_regimes = tuple(regime for regime in regimes if regime != "none")
        legend_specs = tuple(
            (
                regime,
                rate,
                f"{_PUBLICATION_TITLES[regime]}: {rate:.0%}"
                if len(taxed_regimes) > 1 else f"{rate:.0%}",
            )
            for regime in taxed_regimes
            for rate in _PUBLICATION_TAX_RATES
        )
        legend_title = "Alíquota"
        legend_columns = 4
        legend_fontsize = 8.0
        legend_handlelength = 2.5
        legend_columnspacing = 1.1
    legend_handles = [
        Line2D(
            [], [],
            color=_PUBLICATION_COLORS[regime][rate],
            linestyle="-",
            linewidth=_PUBLICATION_LINEWIDTH,
            marker=None,
            solid_capstyle="butt",
            label=label,
        )
        for regime, rate, label in legend_specs
    ]
    fig.legend(
        handles=legend_handles,
        title=legend_title,
        ncol=legend_columns,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
        fontsize=legend_fontsize,
        title_fontsize=8.5,
        handlelength=legend_handlelength,
        columnspacing=legend_columnspacing,
    )
    if len(metrics) == 1:
        fig.subplots_adjust(left=0.16, right=0.99, bottom=0.31, top=0.87, wspace=0.10)
    else:
        fig.subplots_adjust(left=0.125, right=0.99, bottom=0.19, top=0.91, hspace=0.16, wspace=0.10)
    return _finish_many(fig, (Path(png_output_path), Path(pdf_output_path)), png_dpi=300)


def plot_publication_series_to_2t(
    rows: list[dict[str, Any]],
    png_output_path: Path,
    pdf_output_path: Path,
    t_horizon: int,
    n_steps: int,
) -> tuple[Path, Path]:
    """Gera a figura histórica de três colunas para compatibilidade."""
    return _plot_publication_panel(
        rows, png_output_path, pdf_output_path, t_horizon, n_steps, _PUBLICATION_REGIMES,
    )


def plot_publication_series_to_2t_combined(
    rows: list[dict[str, Any]],
    output_dir: Path,
    t_horizon: int,
    n_steps: int,
) -> tuple[Path, ...]:
    """Gera as figuras combinadas por política com os três indicadores."""
    output_dir = Path(output_dir)
    outputs: list[Path] = []
    figure_groups = (
        ("wealth", ("wealth",)),
        ("none_transaction", ("none", "transaction")),
    )
    for group_name, regimes in figure_groups:
        stem = f"series_to_2t_{group_name}"
        outputs.extend(_plot_publication_panel(
            rows,
            output_dir / f"{stem}.png",
            output_dir / f"{stem}.pdf",
            t_horizon,
            n_steps,
            regimes,
        ))
    return tuple(outputs)


def plot_publication_series_to_2t_split(
    rows: list[dict[str, Any]],
    output_dir: Path,
    t_horizon: int,
    n_steps: int,
) -> tuple[Path, ...]:
    """Gera uma figura por indicador e divisão de políticas solicitada."""
    output_dir = Path(output_dir)
    outputs: list[Path] = []
    figure_groups = (
        ("wealth", ("wealth",)),
        ("none_transaction", ("none", "transaction")),
    )
    for group_name, regimes in figure_groups:
        for metric in _PUBLICATION_ROW_ORDER:
            stem = f"series_to_2t_{group_name}_{metric}"
            outputs.extend(_plot_publication_panel(
                rows,
                output_dir / f"{stem}.png",
                output_dir / f"{stem}.pdf",
                t_horizon,
                n_steps,
                regimes,
                (metric,),
            ))
    return tuple(outputs)
