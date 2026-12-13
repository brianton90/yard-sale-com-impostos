"""Aggregation and validation for the publication ``metrics_vs_tau`` figure.

This module reads a complete experiment and never writes tables or raw data.  The
publication window is checked before any plotting output is requested.
"""

from dataclasses import dataclass
import csv
from pathlib import Path
from typing import Any

import numpy as np

from analysis.reporting import _load_complete_experiment
from analysis.statistics import temporal_then_realization_summary, window_mean


METRICS = ("gini", "max_share", "volume", "revenue")
EXPECTED_TAX_RATES = (0.05, 0.10, 0.20, 0.30)


class WindowCoverageError(ValueError):
    """Requested inclusive window is not present in one or more scenarios."""

    def __init__(
        self,
        start: int,
        end: int,
        available: dict[str, tuple[int, int]],
        missing: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        self.start = start
        self.end = end
        self.available = available
        self.missing = missing or {}
        details = "; ".join(
            f"{tag}: passos {first}–{last}"
            for tag, (first, last) in sorted(available.items())
        )
        missing_details = "; ".join(
            f"{tag}: {', '.join(str(step) for step in steps)}"
            for tag, steps in sorted(self.missing.items())
            if steps
        )
        suffix = f"; passos ausentes: {missing_details}" if missing_details else ""
        super().__init__(
            f"janela inclusiva [{start}, {end}] ausente; cobertura efetiva por cenário: {details}"
            f"{suffix}"
        )


@dataclass(frozen=True)
class MetricsVsTauResult:
    """Numerical summaries and audit information used by the figure."""

    experiment_dir: Path
    window_start: int
    window_end: int
    n_realizations: int
    rows: tuple[dict[str, Any], ...]
    paired_differences: tuple[dict[str, Any], ...]
    fiscal_errors: dict[str, float]
    available_steps: dict[str, tuple[int, int]]
    paired_source: str
    interpretation: str


def _check_requested_window(
    outputs: dict[int, dict[str, dict[str, np.ndarray]]],
    tags: tuple[str, ...],
    start: int,
    end: int,
) -> dict[str, tuple[int, int]]:
    available: dict[str, tuple[int, int]] = {}
    missing_by_tag: dict[str, tuple[int, ...]] = {}
    expected = np.arange(start, end + 1, dtype=np.int64)
    for tag in tags:
        steps_by_realization = [outputs[r][tag]["series_steps"] for r in outputs]
        reference = np.asarray(steps_by_realization[0])
        if reference.ndim != 1 or reference.size == 0:
            raise ValueError(f"series_steps inválido em {tag}")
        if any(not np.array_equal(reference, steps) for steps in steps_by_realization[1:]):
            raise ValueError(f"passos incompatíveis entre realizações em {tag}")
        available[tag] = (int(reference[0]), int(reference[-1]))
        observed = reference[(reference >= start) & (reference <= end)]
        missing = tuple(int(step) for step in expected if step not in observed)
        if missing:
            missing_by_tag[tag] = missing
    if missing_by_tag:
        raise WindowCoverageError(start, end, available, missing_by_tag)
    return available


def _fiscal_errors(
    outputs: dict[int, dict[str, dict[str, np.ndarray]]],
    tags: tuple[str, ...],
    start: int,
    end: int,
) -> dict[str, float]:
    """Check the persisted dimensionless flow units without rescaling them.

    Under the protocol, ``revenue`` is q=A/W₀ and ``volume`` is v=V/W₀.
    The wealth identity q=τ checks q's normalization; q=τv then checks that
    both transaction arrays use the same normalization. No W₀ is applied here.
    """
    errors = {"none_q": 0.0, "wealth_q_minus_tau": 0.0, "transaction_q_minus_tau_v": 0.0}
    for tag in tags:
        regime = str(outputs[0][tag]["regime"].item())
        tax_rate = float(outputs[0][tag]["tax_rate"].item())
        for realization_id in outputs:
            data = outputs[realization_id][tag]
            selected = (data["series_steps"] >= start) & (data["series_steps"] <= end)
            revenue = np.asarray(data["revenue"])[selected]
            volume = np.asarray(data["volume"])[selected]
            if regime == "none":
                errors["none_q"] = max(errors["none_q"], float(np.max(np.abs(revenue))))
            elif regime == "wealth":
                errors["wealth_q_minus_tau"] = max(
                    errors["wealth_q_minus_tau"],
                    float(np.max(np.abs(revenue - tax_rate))),
                )
            elif regime == "transaction":
                errors["transaction_q_minus_tau_v"] = max(
                    errors["transaction_q_minus_tau_v"],
                    float(np.max(np.abs(revenue - tax_rate * volume))),
                )
    tolerance = 1e-10
    failures = {name: error for name, error in errors.items() if error > tolerance}
    if failures:
        text = ", ".join(f"{name}={error:.3e}" for name, error in failures.items())
        raise ValueError(f"identidade fiscal não conferida: {text}")
    return errors


def _raw_paired_rows(
    outputs: dict[int, dict[str, dict[str, np.ndarray]]],
    tax_rates: tuple[float, ...],
    start: int,
    end: int,
    protocol_hash: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tax_rate in tax_rates:
        wealth_tag = f"wealth_tau{tax_rate:g}"
        transaction_tag = f"transaction_tau{tax_rate:g}"
        for metric in METRICS:
            differences: list[float] = []
            for realization_id in sorted(outputs):
                wealth = outputs[realization_id][wealth_tag]
                transaction = outputs[realization_id][transaction_tag]
                wealth_value = window_mean(wealth["series_steps"], wealth[metric], start, end)
                transaction_value = window_mean(
                    transaction["series_steps"], transaction[metric], start, end
                )
                differences.append(wealth_value - transaction_value)
            values = np.asarray(differences, dtype=float)
            rows.append({
                "tax_rate": tax_rate,
                "metric": metric,
                "comparison": "wealth - transaction",
                "mean": float(np.mean(values)),
                "standard_error": float(np.std(values, ddof=1) / np.sqrt(len(values))),
                "n_realizations": len(values),
                "window_start": start,
                "window_end": end,
                "unit": "fração",
                "protocol_sha256": protocol_hash,
                "differences": tuple(float(value) for value in values),
            })
    return rows


def _confirm_existing_paired_table(
    experiment_dir: Path,
    paired_rows: list[dict[str, Any]],
    start: int,
    end: int,
    protocol_hash: str,
) -> str:
    """Cross-check a persisted paired table without using it as source data.

    The realization-level differences are always recomputed from the validated
    NPZ files. A table is auditable only when it identifies the same protocol,
    comparison, window, and units; older report tables are therefore ignored
    rather than silently reused.
    """
    path = Path(experiment_dir) / "tables" / "paired_differences.csv"
    if not path.is_file():
        return "pares brutos (paired_differences.csv ausente)"
    with path.open(encoding="utf-8", newline="") as handle:
        stored = list(csv.DictReader(handle))
    if not stored:
        return "pares brutos (paired_differences.csv vazio)"
    required_audit_fields = {"protocol_sha256", "unit"}
    if not required_audit_fields.issubset(stored[0]):
        return "pares brutos (paired_differences.csv sem protocolo/unidade auditáveis)"
    for row in stored:
        if row.get("protocol_sha256") != protocol_hash:
            return "pares brutos (paired_differences.csv ignorado: protocolo incompatível)"
        if row.get("unit") != "fração":
            return "pares brutos (paired_differences.csv ignorado: unidade incompatível)"
        try:
            compatible = (
                int(row["window_start"]) == start
                and int(row["window_end"]) == end
                and row.get("comparison") == "wealth - transaction"
            )
        except (KeyError, TypeError, ValueError):
            compatible = False
        if not compatible:
            return "pares brutos (paired_differences.csv ignorado: janela/chave incompatível)"
    by_key = {(float(row["tax_rate"]), row["metric"]): row for row in stored}
    for row in paired_rows:
        stored_row = by_key.get((float(row["tax_rate"]), row["metric"]))
        if stored_row is None:
            raise ValueError("paired_differences.csv não cobre todos os pares da grade")
        if not np.isclose(float(stored_row["mean"]), row["mean"], rtol=1e-9, atol=1e-12):
            raise ValueError("paired_differences.csv diverge dos pares brutos")
        if not np.isclose(
            float(stored_row["standard_error"]), row["standard_error"], rtol=1e-9, atol=1e-12
        ):
            raise ValueError("EP de paired_differences.csv diverge dos pares brutos")
    return "pares brutos + conferência de paired_differences.csv"


def aggregate_metrics_vs_tau(
    experiment_dir: Path,
    window_start: int = 1751,
    window_end: int = 2000,
) -> MetricsVsTauResult:
    """Aggregate the nine scenarios in the requested inclusive window."""
    if window_start > window_end:
        raise ValueError("window_start deve ser menor ou igual a window_end")
    experiment_dir = Path(experiment_dir)
    config, protocol, _manifest, outputs, _tiebreaks = _load_complete_experiment(experiment_dir)
    if config.regime is not None:
        raise ValueError("metrics_vs_tau exige a rodada conjunta dos nove cenários")
    tags = tuple(key.tag for key in config.configurations)
    expected_tags = {"none", *(f"wealth_tau{rate:g}" for rate in EXPECTED_TAX_RATES), *(f"transaction_tau{rate:g}" for rate in EXPECTED_TAX_RATES)}
    if set(tags) != expected_tags:
        raise ValueError(f"grade incompleta para metrics_vs_tau: esperados {sorted(expected_tags)}")
    available = _check_requested_window(outputs, tags, window_start, window_end)

    rows: list[dict[str, Any]] = []
    for key in config.configurations:
        datasets = [outputs[r][key.tag] for r in sorted(outputs)]
        steps = datasets[0]["series_steps"]
        for metric in METRICS:
            per_realization, mean, standard_error = temporal_then_realization_summary(
                steps,
                np.stack([data[metric] for data in datasets]),
                window_start,
                window_end,
            )
            rows.append({
                "configuration_tag": key.tag,
                "regime": key.regime,
                "tax_rate": key.tax_rate,
                "metric": metric,
                "mean": mean,
                "standard_error": standard_error,
                "n_realizations": len(per_realization),
                "window_start": window_start,
                "window_end": window_end,
                "unit": "fração" if metric != "max_share" else "fração (visual: porcentagem)",
                "interpretation": "tempo finito",
                "per_realization": tuple(float(value) for value in per_realization),
            })

    fiscal_errors = _fiscal_errors(outputs, tags, window_start, window_end)
    paired_rows = _raw_paired_rows(
        outputs,
        EXPECTED_TAX_RATES,
        window_start,
        window_end,
        str(protocol["protocol_sha256"]),
    )
    paired_source = _confirm_existing_paired_table(
        experiment_dir,
        paired_rows,
        window_start,
        window_end,
        str(protocol["protocol_sha256"]),
    )
    return MetricsVsTauResult(
        experiment_dir=experiment_dir,
        window_start=window_start,
        window_end=window_end,
        n_realizations=config.n_realizations,
        rows=tuple(rows),
        paired_differences=tuple(paired_rows),
        fiscal_errors=fiscal_errors,
        available_steps=available,
        paired_source=paired_source,
        interpretation="tempo finito",
    )
