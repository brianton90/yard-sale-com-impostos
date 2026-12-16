import os
from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


METRICS = ("gini", "max_share", "volume", "revenue")
_PUBLICATION_TAX_RATES = (0.05, 0.10, 0.20, 0.30)
METRIC_LABELS = {
    "gini": "Gini",
    "max_share": "Participação máxima",
    "volume": "Volume bruto / W₀",
    "revenue": "Arrecadação / W₀",
}


_PUBLICATION_RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "mathtext.fontset": "cm",
}


_CONTROL = "#262626"
_TRANSACTION = "#B64A00"
_WEALTH = "#0072B2"
_SERIES_RATE_COLORS = {
    0.05: "#56B4E9",
    0.10: "#009E73",
    0.20: "#E69F00",
    0.30: "#CC79A7",
}
_SERIES_REGIME_STYLES = {
    "wealth": "-",
    "transaction": (0, (5, 2)),
}


def _finish(fig: plt.Figure, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _series_regime(row: dict[str, Any]) -> str:
    """Return the regime, including compatibility with older report rows."""
    if "regime" in row:
        return str(row["regime"])
    tag = str(row["configuration_tag"])
    if tag == "none":
        return "none"
    return tag.split("_tau", maxsplit=1)[0]


def _series_tax_rate(row: dict[str, Any]) -> float:
    """Return the tax rate, including compatibility with older report rows."""
    if "tax_rate" in row:
        return float(row["tax_rate"])
    tag = str(row["configuration_tag"])
    if "_tau" not in tag:
        return 0.0
    return float(tag.rsplit("_tau", maxsplit=1)[1])


def _series_metadata(rows: list[dict[str, Any]]) -> str:
    realizations = sorted({int(row["n_realizations"]) for row in rows if "n_realizations" in row})
    sample_text = (
        f"média de {realizations[0]} realizações"
        if len(realizations) == 1
        else "média entre realizações"
    )
    return f"Curvas: {sample_text}; faixas sombreadas: ±1 erro-padrão. Resultados em tempo finito."


def _percent_log_formatter(value: float, _position: float) -> str:
    if value >= 1.0:
        return f"{value:.0f}%"
    if value >= 0.1:
        return f"{value:.1f}%".replace(".", ",")
    return f"{value:.2f}%".replace(".", ",")


def plot_mean_series(rows: list[dict[str, Any]], output_path: Path, title: str) -> Path:
    """Plot a publication-ready overview of all temporal indicators."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    panel_labels = ("(a)", "(b)", "(c)", "(d)")

    for panel, (ax, metric) in enumerate(zip(axes.ravel(), METRICS)):
        metric_rows = [row for row in rows if row["metric"] == metric]
        tags = list(dict.fromkeys(str(row["configuration_tag"]) for row in metric_rows))
        tags.sort(
            key=lambda tag: (
                0 if tag == "none" else 1,
                _series_tax_rate(next(row for row in metric_rows if row["configuration_tag"] == tag)),
                tag,
            )
        )
        for tag in tags:
            selected = sorted(
                (row for row in metric_rows if str(row["configuration_tag"]) == tag),
                key=lambda row: int(row["step"]),
            )
            reference = selected[0]
            regime = _series_regime(reference)
            tax_rate = _series_tax_rate(reference)
            steps = np.asarray([int(row["step"]) for row in selected])
            mean = np.asarray([float(row["mean"]) for row in selected])
            error = np.asarray([float(row["standard_error"]) for row in selected])
            scale = 100.0 if metric == "max_share" else 1.0
            mean = scale * mean
            error = scale * error

            if metric == "revenue" and regime == "none":
                continue
            color = _CONTROL if regime == "none" else _SERIES_RATE_COLORS.get(
                tax_rate, plt.get_cmap("viridis")(tax_rate)
            )
            linestyle = "-" if regime == "none" else _SERIES_REGIME_STYLES.get(regime, "-")
            ax.plot(
                steps,
                mean,
                color=color,
                linestyle=linestyle,
                linewidth=1.35,
                zorder=3,
            )
            lower = mean - error
            if metric in ("max_share", "revenue"):
                lower = np.maximum(lower, np.finfo(float).tiny)
            ax.fill_between(
                steps,
                lower,
                mean + error,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=2,
            )

        ax.text(
            0.02,
            0.96,
            panel_labels[panel],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", linewidth=0.75, alpha=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)

        if metric == "gini":
            ax.set_ylabel("Coeficiente de Gini")
            ax.set_ylim(0.0, 1.02)
        elif metric == "max_share":
            ax.set_ylabel("Participação do agente mais rico (%)")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(_percent_log_formatter))
        elif metric == "volume":
            ax.set_ylabel("Volume bruto transacionado / W₀")
            ax.set_ylim(bottom=0.0)
        else:
            ax.set_ylabel("Arrecadação / W₀")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            ax.text(
                0.02,
                0.08,
                "Sem imposto: arrecadação = 0",
                transform=ax.transAxes,
                fontsize=8.5,
                color=_CONTROL,
                ha="left",
            )

    for ax in axes[-1]:
        ax.set_xlabel("Passo de Monte Carlo")

    regime_handles = [
        Line2D([], [], color=_CONTROL, linewidth=1.35, label="Sem imposto"),
        Line2D([], [], color="#555555", linestyle="-", linewidth=1.35,
               label="Imposto patrimonial"),
        Line2D([], [], color="#555555", linestyle=(0, (5, 2)), linewidth=1.35,
               label="Imposto sobre transações"),
    ]
    rate_handles = [
        Line2D([], [], color=color, linewidth=2.0, label=f"{rate:.0%}")
        for rate, color in _SERIES_RATE_COLORS.items()
    ]
    fig.legend(
        handles=regime_handles,
        loc="lower center",
        bbox_to_anchor=(0.28, 0.035),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        title="Regime",
        title_fontsize=9,
    )
    fig.legend(
        handles=rate_handles,
        loc="lower center",
        bbox_to_anchor=(0.76, 0.035),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        title="Alíquota τ",
        title_fontsize=9,
    )
    fig.suptitle(title, fontsize=15, y=0.985)
    fig.text(0.5, 0.008, _series_metadata(rows), ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(0.02, 0.12, 0.99, 0.95))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_metrics_vs_tau(rows: list[dict[str, Any]], output_path: Path, title: str) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        metric_rows = [row for row in rows if row["metric"] == metric]
        none = next((row for row in metric_rows if row["regime"] == "none"), None)
        if none is not None:  # fluxo por regime não tem a linha de base
            baseline = float(none["mean"])
            baseline_se = float(none["standard_error"])
            ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label="none")
            ax.axhspan(baseline - baseline_se, baseline + baseline_se, color="black", alpha=0.08)
        for regime in ("wealth", "transaction"):
            selected = sorted(
                (row for row in metric_rows if row["regime"] == regime),
                key=lambda row: float(row["tax_rate"]),
            )
            if not selected:
                continue
            tau = [float(row["tax_rate"]) for row in selected]
            mean = [float(row["mean"]) for row in selected]
            se = [float(row["standard_error"]) for row in selected]
            ax.errorbar(tau, mean, yerr=se, marker="o", capsize=3, label=regime)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(True, linestyle="--", alpha=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("Alíquota τ")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    return _finish(fig, output_path)


def _comma_decimal_formatter(value: float, _position: float) -> str:
    """Format publication tick labels with the thesis decimal convention."""
    return f"{value:g}".replace(".", ",")


def _publication_rows(rows: Any, metric: str, regime: str | None = None) -> list[dict[str, Any]]:
    selected = [row for row in rows if row["metric"] == metric]
    if regime is not None:
        selected = [row for row in selected if row["regime"] == regime]
    return sorted(selected, key=lambda row: float(row["tax_rate"]))


def plot_metrics_vs_tau_publication(
    rows: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    output_dir: Path,
    window_start: int,
    window_end: int,
    n_realizations: int,
    interpretation: str = "tempo finito",
) -> tuple[Path, Path]:
    """Write the publication PDF and PNG for an already validated summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "metrics_vs_tau.png"
    pdf_path = output_dir / "metrics_vs_tau.pdf"
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6), sharex=True)
        for ax, metric in zip(axes.ravel(), METRICS):
            none = next(row for row in _publication_rows(rows, metric) if row["regime"] == "none")
            baseline = float(none["mean"])
            baseline_visual = 100.0 * baseline if metric == "max_share" else baseline
            ax.axhline(
                baseline_visual,
                color=_CONTROL,
                linestyle=(0, (5, 2)),
                linewidth=1.1,
                zorder=1,
            )
            for regime, color, marker in (
                ("transaction", _TRANSACTION, "o"),
                ("wealth", _WEALTH, "s"),
            ):
                selected = _publication_rows(rows, metric, regime)
                tau = np.asarray([float(row["tax_rate"]) for row in selected])
                mean = np.asarray([float(row["mean"]) for row in selected])
                standard_error = np.asarray(
                    [float(row["standard_error"]) for row in selected]
                )
                if metric == "max_share":
                    mean = 100.0 * mean
                    standard_error = 100.0 * standard_error
                ax.errorbar(
                    tau,
                    mean,
                    yerr=standard_error,
                    color=color,
                    marker=marker,
                    linestyle="-",
                    linewidth=1.0,
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgewidth=1.0,
                    capsize=2.5,
                    label=regime,
                    zorder=3,
                )
            if metric == "max_share":
                ax.set_ylabel("Participação máxima (%)")
            else:
                ax.set_ylabel(METRIC_LABELS[metric])
            ax.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            ax.set_xlim(0.0, 0.32)
            ax.set_xticks((0.05, 0.10, 0.20, 0.30))
            ax.set_xticklabels(("5%", "10%", "20%", "30%"))
            ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
            ax.set_axisbelow(True)

        revenue_ax = axes[1, 1]
        revenue_ax.axhline(0.0, color=_CONTROL, linewidth=0.9, zorder=2)
        revenue_ax.set_ylim(bottom=0.0)
        transaction_rows = _publication_rows(rows, "revenue", "transaction")
        if transaction_rows:
            inset = revenue_ax.inset_axes((0.52, 0.48, 0.44, 0.43))
            tau = np.asarray([float(row["tax_rate"]) for row in transaction_rows])
            mean = np.asarray([float(row["mean"]) for row in transaction_rows])
            error = np.asarray([float(row["standard_error"]) for row in transaction_rows])
            inset.errorbar(
                tau,
                mean,
                yerr=error,
                color=_TRANSACTION,
                marker="o",
                linestyle="-",
                markersize=3.2,
                capsize=2,
            )
            low = max(0.0, float(np.min(mean - error)) * 0.85)
            high = float(np.max(mean + error)) * 1.15
            if high <= low:
                high = low + 1e-6
            inset.set_ylim(low, high)
            inset.set_xlim(0.0, 0.32)
            inset.set_xticks((0.10, 0.20, 0.30))
            inset.set_xticklabels(("10%", "20%", "30%"), fontsize=6)
            inset.tick_params(axis="y", labelsize=6)
            inset.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            inset.set_title("Detalhe: q das transações (A/W₀)", fontsize=7)
            inset.set_ylabel("q", fontsize=7)
            inset.grid(True, linestyle=":", linewidth=0.5)

        for ax in axes[-1]:
            ax.set_xlabel("Alíquota τ")
        handles = [
            Line2D([0], [0], color=_CONTROL, linestyle=(0, (5, 2)), linewidth=1.1,
                   label="Sem imposto (τ=0)"),
            Line2D([0], [0], color=_TRANSACTION, marker="o", linestyle="-", linewidth=1.0,
                   markerfacecolor="white", label="Transações"),
            Line2D([0], [0], color=_WEALTH, marker="s", linestyle="-", linewidth=1.0,
                   markerfacecolor="white", label="Patrimônio"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=8,
            title=(
                f"Janela inclusiva [{window_start}–{window_end}] | R efetivo={n_realizations} | "
                f"pontos tributados: média ± 1 EP | comparação em {interpretation}"
            ),
            title_fontsize=7,
            bbox_to_anchor=(0.5, 0.055),
        )
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.97, wspace=0.28, hspace=0.28)
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
    return pdf_path, png_path


def plot_lorenz(rows: list[dict[str, Any]], output_path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="Igualdade")
    tags = list(dict.fromkeys(row["configuration_tag"] for row in rows))
    for tag in tags:
        selected = [row for row in rows if row["configuration_tag"] == tag]
        x = np.array([float(row["population_share"]) for row in selected])
        mean = np.array([float(row["mean"]) for row in selected])
        se = np.array([float(row["standard_error"]) for row in selected])
        ax.plot(x, mean, label=tag)
        ax.fill_between(x, np.maximum(0.0, mean - se), np.minimum(1.0, mean + se), alpha=0.12)
    ax.set_xlabel("Fração acumulada da população")
    ax.set_ylabel("Fração acumulada da riqueza")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    ax.set_title(title)
    return _finish(fig, output_path)


def plot_mobility(matrix: np.ndarray, output_path: Path, title: str) -> Path:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (5, 5):
        raise ValueError("matrix deve ter shape (5, 5)")
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues")
    for row in range(5):
        for column in range(5):
            ax.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center")
    ax.set_xticks(range(5), range(1, 6))
    ax.set_yticks(range(5), range(1, 6))
    ax.set_xlabel("Quintil de destino")
    ax.set_ylabel("Quintil de origem")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Probabilidade")
    return _finish(fig, output_path)


def _finish_publication(
    fig: plt.Figure, output_dir: Path, stem: str,
) -> tuple[Path, Path]:
    """Salva PNG a 300 dpi e PDF vetorial com substituição atômica."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = (output_dir / f"{stem}.pdf", output_dir / f"{stem}.png")
    temporary_paths: list[tuple[Path, Path]] = []
    try:
        for output_path in output_paths:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{output_path.stem}.",
                suffix=output_path.suffix,
                dir=output_dir,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            kwargs: dict[str, Any] = {"format": output_path.suffix.lstrip(".")}
            if output_path.suffix == ".png":
                kwargs["dpi"] = 300
            fig.savefig(temporary_path, **kwargs)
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


def _tax_axis(axis: plt.Axes) -> None:
    axis.set_xlim(0.03, 0.32)
    axis.set_xticks(_PUBLICATION_TAX_RATES)
    axis.set_xticklabels(("5%", "10%", "20%", "30%"))
    axis.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=8.5, width=0.65, length=3.2)


def _level_legend_handles() -> list[Line2D]:
    return [
        Line2D([], [], color=_CONTROL, linestyle=(0, (5, 2)), linewidth=1.0,
               label="Sem imposto"),
        Line2D([], [], color=_WEALTH, marker="s", markerfacecolor="white",
               linestyle="-", linewidth=1.0, label="Riqueza acumulada"),
        Line2D([], [], color=_TRANSACTION, marker="o", markerfacecolor="white",
               linestyle="-", linewidth=1.0, label="Transações"),
    ]


def plot_inequality_concentration_publication(
    rows: list[dict[str, Any]], output_dir: Path, n_agents: int,
) -> tuple[Path, Path]:
    """Figura da Seção 4.2.1: Gini e participação máxima por alíquota."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 2, figsize=(16.0 / 2.54, 8.0 / 2.54))
        for panel, (axis, metric) in enumerate(zip(axes, ("gini", "max_share"))):
            metric_rows = _publication_rows(rows, metric)
            none = next(row for row in metric_rows if row["regime"] == "none")
            scale = 100.0 if metric == "max_share" else 1.0
            baseline = scale * float(none["mean"])
            baseline_error = scale * float(none["standard_error"])
            axis.axhspan(
                max(0.0, baseline - baseline_error), baseline + baseline_error,
                color=_CONTROL, alpha=0.08, linewidth=0, zorder=1,
            )
            axis.axhline(
                baseline, color=_CONTROL, linestyle=(0, (5, 2)),
                linewidth=1.0, zorder=2,
            )
            for regime, color, marker in (
                ("wealth", _WEALTH, "s"),
                ("transaction", _TRANSACTION, "o"),
            ):
                selected = _publication_rows(rows, metric, regime)
                tau = np.asarray([float(row["tax_rate"]) for row in selected])
                mean = scale * np.asarray([float(row["mean"]) for row in selected])
                error = scale * np.asarray(
                    [float(row["standard_error"]) for row in selected]
                )
                axis.errorbar(
                    tau, mean, yerr=error, color=color, marker=marker,
                    markerfacecolor="white", markersize=5.0, markeredgewidth=1.0,
                    linestyle="-", linewidth=1.15, capsize=3.0, zorder=3,
                )
            _tax_axis(axis)
            axis.text(
                0.02, 0.96, f"({chr(ord('a') + panel)})",
                transform=axis.transAxes, ha="left", va="top",
                fontsize=9.5, fontweight="bold",
            )
            if metric == "gini":
                axis.set_ylabel("Coeficiente de Gini", fontsize=9.2)
                axis.set_ylim(0.0, 1.0)
            else:
                axis.set_ylabel("Participação do agente mais rico (%)", fontsize=9.2)
                axis.set_yscale("log")
                axis.set_ylim(0.008, 10.0)
                equality = 100.0 / n_agents
                axis.axhline(
                    equality, color="#777777", linestyle=":",
                    linewidth=0.7, zorder=2,
                )
                axis.text(
                    0.31, equality * 1.15, "1/N", color="#666666",
                    fontsize=7.5, ha="right", va="bottom",
                )
            axis.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.set_xlabel("Alíquota τ", fontsize=9.2)
        fig.legend(
            handles=_level_legend_handles(), loc="lower center", ncol=3,
            frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.005),
        )
        fig.subplots_adjust(
            left=0.105, right=0.99, bottom=0.22, top=0.98,
            wspace=0.32,
        )
        return _finish_publication(fig, output_dir, "section_4_2_inequality_concentration")


def plot_activity_revenue_publication(
    rows: list[dict[str, Any]], output_dir: Path,
) -> tuple[Path, Path]:
    """Figura da Seção 4.3: volume bruto e arrecadação por alíquota."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 2, figsize=(16.0 / 2.54, 8.0 / 2.54))
        for panel, (axis, metric) in enumerate(zip(axes, ("volume", "revenue"))):
            metric_rows = _publication_rows(rows, metric)
            none = next(row for row in metric_rows if row["regime"] == "none")
            if metric == "volume":
                baseline = float(none["mean"])
                baseline_error = float(none["standard_error"])
                axis.axhspan(
                    max(0.0, baseline - baseline_error), baseline + baseline_error,
                    color=_CONTROL, alpha=0.08, linewidth=0, zorder=1,
                )
                axis.axhline(
                    baseline, color=_CONTROL, linestyle=(0, (5, 2)),
                    linewidth=1.0, zorder=2,
                )
            else:
                reference_tau = np.asarray(_PUBLICATION_TAX_RATES)
                axis.plot(
                    reference_tau, reference_tau, color="#888888",
                    linestyle=":", linewidth=0.8, zorder=1,
                )
                axis.text(
                    0.045, 1.5e-4, "Sem imposto: q=0",
                    fontsize=7.3, color=_CONTROL, ha="left", va="bottom",
                )
            for regime, color, marker in (
                ("wealth", _WEALTH, "s"),
                ("transaction", _TRANSACTION, "o"),
            ):
                selected = _publication_rows(rows, metric, regime)
                tau = np.asarray([float(row["tax_rate"]) for row in selected])
                mean = np.asarray([float(row["mean"]) for row in selected])
                error = np.asarray([float(row["standard_error"]) for row in selected])
                axis.errorbar(
                    tau, mean, yerr=error, color=color, marker=marker,
                    markerfacecolor="white", markersize=5.0, markeredgewidth=1.0,
                    linestyle="-", linewidth=1.15, capsize=3.0, zorder=3,
                )
            _tax_axis(axis)
            axis.text(
                0.02, 0.96, f"({chr(ord('a') + panel)})",
                transform=axis.transAxes, ha="left", va="top",
                fontsize=9.5, fontweight="bold",
            )
            if metric == "volume":
                axis.set_ylabel("Volume bruto / W₀", fontsize=9.2)
                axis.set_ylim(0.0, 0.16)
            else:
                axis.set_ylabel("Arrecadação q = A/W₀", fontsize=9.2)
                axis.set_yscale("log")
                axis.set_ylim(1e-4, 0.5)
                axis.text(
                    0.29, 0.31, "q = τ", fontsize=7.5,
                    color="#777777", ha="right", va="bottom",
                )
            axis.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.set_xlabel("Alíquota τ", fontsize=9.2)
        fig.legend(
            handles=_level_legend_handles(), loc="lower center", ncol=3,
            frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.005),
        )
        fig.subplots_adjust(
            left=0.105, right=0.99, bottom=0.22, top=0.98,
            wspace=0.32,
        )
        return _finish_publication(fig, output_dir, "section_4_3_activity_revenue")


def _selected_curve(
    rows: list[dict[str, Any]], tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = sorted(
        (row for row in rows if str(row["configuration_tag"]) == tag),
        key=lambda row: float(row["population_share"]),
    )
    if not selected:
        raise ValueError(f"curva de Lorenz ausente: {tag}")
    population = np.asarray([float(row["population_share"]) for row in selected])
    mean = np.asarray([float(row["mean"]) for row in selected])
    error = np.asarray([float(row["standard_error"]) for row in selected])
    indexes = np.unique(np.append(np.arange(0, len(population), 20), len(population) - 1))
    return population[indexes], mean[indexes], error[indexes]


def plot_lorenz_selected_publication(
    rows: list[dict[str, Any]], output_dir: Path,
) -> tuple[Path, Path]:
    """Figura da Seção 4.2.2 com os extremos de alíquota em dois painéis."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(
            1, 2, figsize=(16.0 / 2.54, 8.0 / 2.54), sharex=True, sharey=True,
        )
        for panel, (axis, rate) in enumerate(zip(axes, (0.05, 0.30))):
            axis.plot(
                (0.0, 1.0), (0.0, 1.0), color="#777777",
                linestyle=":", linewidth=0.8, label="Igualdade", zorder=1,
            )
            for tag, color, label in (
                ("none", _CONTROL, "Sem imposto"),
                (f"wealth_tau{rate:g}", _WEALTH, "Riqueza acumulada"),
                (f"transaction_tau{rate:g}", _TRANSACTION, "Transações"),
            ):
                population, mean, _error = _selected_curve(rows, tag)
                axis.plot(
                    population, mean, color=color, linewidth=1.1,
                    label=label, zorder=3,
                )
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(True, linestyle=":", linewidth=0.55, alpha=0.6)
            axis.set_title(f"τ = {rate:.0%}", fontsize=9.3, pad=5)
            axis.set_xlabel("Fração acumulada da população", fontsize=9.0)
            axis.tick_params(labelsize=8.2, width=0.65, length=3.2)
            axis.xaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.text(
                0.03, 0.96, f"({chr(ord('a') + panel)})",
                transform=axis.transAxes, ha="left", va="top",
                fontsize=9.5, fontweight="bold",
            )
        axes[0].set_ylabel("Fração acumulada da riqueza", fontsize=9.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles=handles, labels=labels, loc="lower center", ncol=4,
            frameon=False, fontsize=8.1, bbox_to_anchor=(0.5, 0.005),
        )
        fig.subplots_adjust(
            left=0.10, right=0.99, bottom=0.20, top=0.92, wspace=0.18,
        )
        return _finish_publication(fig, output_dir, "section_4_2_lorenz")


def _mobility_matrix(rows: list[dict[str, Any]], tag: str) -> np.ndarray:
    selected = [row for row in rows if str(row["configuration_tag"]) == tag]
    if len(selected) != 25:
        raise ValueError(f"matriz de mobilidade incompleta: {tag}")
    matrix = np.zeros((5, 5), dtype=float)
    for row in selected:
        origin = int(row["origin_quintile"]) - 1
        destination = int(row["destination_quintile"]) - 1
        matrix[origin, destination] = float(row["mean"])
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError(f"linhas da matriz de mobilidade não somam 1: {tag}")
    return matrix


def plot_mobility_selected_publication(
    rows: list[dict[str, Any]], output_dir: Path, tax_rate: float = 0.05,
) -> tuple[Path, Path]:
    """Figura da Seção 4.4 em três painéis verticais legíveis."""
    tags = (
        ("none", "Sem imposto"),
        (f"wealth_tau{tax_rate:g}", f"Riqueza acumulada, τ={tax_rate:.0%}"),
        (f"transaction_tau{tax_rate:g}", f"Transações, τ={tax_rate:.0%}"),
    )
    matrices = [_mobility_matrix(rows, tag) for tag, _ in tags]
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(3, 1, figsize=(15.0 / 2.54, 20.5 / 2.54))
        image = None
        for panel, (axis, ((_, title), matrix)) in enumerate(zip(axes, zip(tags, matrices))):
            image = axis.pcolormesh(
                np.arange(6), np.arange(6), matrix,
                cmap="Blues", vmin=0.0, vmax=1.0,
                edgecolors="white", linewidth=0.55, shading="flat",
            )
            for origin in range(5):
                for destination in range(5):
                    value = matrix[origin, destination]
                    axis.text(
                        destination + 0.5, origin + 0.5,
                        f"{value:.2f}".replace(".", ","),
                        ha="center", va="center", fontsize=8.2,
                        color="white" if value > 0.55 else "#202020",
                    )
            axis.set_xlim(0.0, 5.0)
            axis.set_ylim(0.0, 5.0)
            axis.set_aspect("equal")
            axis.set_xticks(np.arange(5) + 0.5, [f"Q{i}" for i in range(1, 6)])
            axis.set_yticks(np.arange(5) + 0.5, [f"Q{i}" for i in range(1, 6)])
            axis.set_xlabel("Quintil de destino", fontsize=9.2)
            axis.set_ylabel("Quintil de origem", fontsize=9.2)
            axis.set_title(title, fontsize=9.5, pad=5)
            axis.tick_params(labelsize=8.5, width=0.65, length=3)
            axis.text(
                -0.07, 1.02, f"({chr(ord('a') + panel)})",
                transform=axis.transAxes, ha="left", va="top",
                fontsize=9.5, fontweight="bold", clip_on=False,
            )
        assert image is not None
        fig.subplots_adjust(left=0.16, right=0.82, bottom=0.06, top=0.97, hspace=0.44)
        colorbar_axis = fig.add_axes((0.86, 0.17, 0.025, 0.66))
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("Probabilidade de transição", fontsize=9.0)
        colorbar.ax.tick_params(labelsize=8.2, width=0.6, length=3)
        colorbar.ax.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
        return _finish_publication(fig, output_dir, "section_4_4_mobility")


def _summary_value(
    rows: list[dict[str, Any]], tag: str, metric: str,
) -> tuple[float, float]:
    selected = [
        row for row in rows
        if str(row["configuration_tag"]) == tag and row["metric"] == metric
    ]
    if len(selected) != 1:
        raise ValueError(f"resumo ausente ou duplicado: {tag}/{metric}")
    return float(selected[0]["mean"]), float(selected[0]["standard_error"])


def plot_regime_synthesis_publication(
    rows: list[dict[str, Any]], output_dir: Path,
) -> tuple[Path, Path]:
    """Figura opcional da Seção 4.5: Gini versus atividade e fluxo fiscal."""
    with plt.rc_context(_PUBLICATION_RC):
        fig, axes = plt.subplots(1, 2, figsize=(16.0 / 2.54, 8.0 / 2.54))
        baseline_gini, baseline_gini_error = _summary_value(rows, "none", "gini")
        baseline_volume, baseline_volume_error = _summary_value(rows, "none", "volume")
        axes[0].errorbar(
            baseline_volume, baseline_gini,
            xerr=baseline_volume_error, yerr=baseline_gini_error,
            color=_CONTROL, marker="o", markersize=5.0, capsize=3,
            linestyle="none", label="Sem imposto", zorder=4,
        )
        for regime, color, marker, label in (
            ("wealth", _WEALTH, "s", "Riqueza acumulada"),
            ("transaction", _TRANSACTION, "o", "Transações"),
        ):
            values: list[tuple[float, float, float, float, float, float, float]] = []
            for rate in _PUBLICATION_TAX_RATES:
                tag = f"{regime}_tau{rate:g}"
                gini, gini_error = _summary_value(rows, tag, "gini")
                volume, volume_error = _summary_value(rows, tag, "volume")
                revenue, revenue_error = _summary_value(rows, tag, "revenue")
                values.append(
                    (rate, gini, gini_error, volume, volume_error, revenue, revenue_error)
                )
            volume = np.asarray([value[3] for value in values])
            gini = np.asarray([value[1] for value in values])
            axes[0].plot(
                volume, gini, color=color, linewidth=1.0,
                linestyle="--", alpha=0.85, zorder=2,
            )
            axes[0].errorbar(
                volume, gini,
                xerr=[value[4] for value in values],
                yerr=[value[2] for value in values],
                color=color, marker=marker, markerfacecolor="white",
                markersize=5.0, linestyle="none", capsize=3,
                label=label, zorder=3,
            )
            revenue = np.asarray([value[5] for value in values])
            axes[1].plot(
                revenue, gini, color=color, linewidth=1.0,
                linestyle="--", alpha=0.85, zorder=2,
            )
            axes[1].errorbar(
                revenue, gini,
                xerr=[value[6] for value in values],
                yerr=[value[2] for value in values],
                color=color, marker=marker, markerfacecolor="white",
                markersize=5.0, linestyle="none", capsize=3,
                label=label, zorder=3,
            )
            for index, (rate, x_volume, y_gini, x_revenue) in enumerate(zip(
                _PUBLICATION_TAX_RATES, volume, gini, revenue,
            )):
                transaction_offset = ((5, -11), (8, -3), (5, 5), (5, 5))[index]
                offset = transaction_offset if regime == "transaction" else (5, 5)
                axes[0].annotate(
                    f"{rate:.0%}", (x_volume, y_gini), xytext=offset,
                    textcoords="offset points", fontsize=7.2, color=color,
                )
                axes[1].annotate(
                    f"{rate:.0%}", (x_revenue, y_gini), xytext=offset,
                    textcoords="offset points", fontsize=7.2, color=color,
                )
        axes[0].set_xlabel("Volume bruto / W₀", fontsize=9.2)
        axes[0].set_ylabel("Coeficiente de Gini", fontsize=9.2)
        axes[0].set_xlim(0.0, 0.155)
        axes[0].set_ylim(0.0, 1.0)
        axes[1].set_xlabel("Arrecadação q = A/W₀", fontsize=9.2)
        axes[1].set_ylabel("Coeficiente de Gini", fontsize=9.2)
        axes[1].set_xscale("log")
        axes[1].set_xlim(1e-4, 0.5)
        axes[1].set_ylim(0.0, 1.0)
        axes[1].text(
            0.02, 0.05, f"Sem imposto: q=0, G={baseline_gini:.3f}".replace(".", ","),
            transform=axes[1].transAxes, ha="left", va="bottom",
            fontsize=7.3, color=_CONTROL,
        )
        for panel, axis in enumerate(axes):
            axis.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
            axis.tick_params(labelsize=8.3, width=0.65, length=3.2)
            axis.xaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.yaxis.set_major_formatter(FuncFormatter(_comma_decimal_formatter))
            axis.text(
                0.97, 0.96,
                f"({chr(ord('a') + panel)})", transform=axis.transAxes,
                ha="right", va="top", fontsize=9.5, fontweight="bold",
            )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles=handles, labels=labels, loc="lower center", ncol=3,
            frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.005),
        )
        fig.subplots_adjust(
            left=0.105, right=0.99, bottom=0.22, top=0.98, wspace=0.30,
        )
        return _finish_publication(fig, output_dir, "section_4_5_synthesis")
