import os
from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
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
