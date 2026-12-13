from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


METRICS = ("gini", "max_share", "volume", "revenue")
METRIC_LABELS = {
    "gini": "Gini",
    "max_share": "Participação máxima",
    "volume": "Volume bruto / W₀",
    "revenue": "Arrecadação / W₀",
}


_CONTROL = "#262626"
_TRANSACTION = "#B64A00"
_WEALTH = "#0072B2"


def _finish(fig: plt.Figure, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_mean_series(rows: list[dict[str, Any]], output_path: Path, title: str) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        metric_rows = [row for row in rows if row["metric"] == metric]
        tags = list(dict.fromkeys(row["configuration_tag"] for row in metric_rows))
        for tag in tags:
            selected = [row for row in metric_rows if row["configuration_tag"] == tag]
            steps = np.array([int(row["step"]) for row in selected])
            mean = np.array([float(row["mean"]) for row in selected])
            se = np.array([float(row["standard_error"]) for row in selected])
            ax.plot(steps, mean, linewidth=1.1, label=tag)
            ax.fill_between(steps, mean - se, mean + se, alpha=0.12)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(True, linestyle="--", alpha=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("Passo de Monte Carlo")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    return _finish(fig, output_path)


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
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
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
