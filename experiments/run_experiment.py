import argparse
from pathlib import Path
import sys
import time
from typing import Any

from config import REGIMES
from experiments.configuration import ExecutionConfig, ExperimentConfig, validate_experiment_id
from experiments.regime_flow import (
    exit_code_for_failed,
    format_run_summary,
    regime_flow_directory,
    timing_fields,
)


def _add_location_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--experiment-id", default="main", help="identificador do experimento")
    parser.add_argument(
        "--results-root",
        default="Results/experiments",
        help="diretório que contém os experiment_id",
    )
    parser.add_argument(
        "--regime",
        choices=REGIMES,
        default=None,
        help="executa/analisa somente este regime, em regimes/<regime>/ (padrão: todos)",
    )


def _add_simulation_arguments(parser: argparse.ArgumentParser) -> None:
    _add_location_arguments(parser)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="número máximo de cenários executados simultaneamente",
    )
    parser.add_argument("--n-realizations", type=int, default=10)
    parser.add_argument("--n-agents", type=int, default=10000)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--initial-wealth", type=float, default=1.0)
    parser.add_argument("--transient-start", type=int, default=1000)
    parser.add_argument("--analysis-end", type=int, default=2000)
    parser.add_argument("--mobility-delta", type=int, default=500)
    parser.add_argument("--snapshot-interval", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=2025)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Executa e analisa o experimento Yard-Sale com nove configurações."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    simulate = subparsers.add_parser("simulate", help="simula ou retoma os resultados brutos")
    _add_simulation_arguments(simulate)
    analyze = subparsers.add_parser("analyze", help="recria tabelas e figuras somente do disco")
    _add_location_arguments(analyze)
    metrics_vs_tau = subparsers.add_parser(
        "metrics-vs-tau",
        help="gera a figura central a partir de uma janela inclusiva já persistida",
    )
    _add_location_arguments(metrics_vs_tau)
    metrics_vs_tau.add_argument("--window-start", type=int, default=1751)
    metrics_vs_tau.add_argument("--window-end", type=int, default=2000)
    all_parser = subparsers.add_parser("all", help="simula/retoma e depois analisa")
    _add_simulation_arguments(all_parser)
    return parser


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    values: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "results_root": args.results_root,
        "n_realizations": args.n_realizations,
        "n_agents": args.n_agents,
        "n_steps": args.n_steps,
        "initial_wealth": args.initial_wealth,
        "transient_start": args.transient_start,
        "analysis_end": args.analysis_end,
        "mobility_delta": args.mobility_delta,
        "snapshot_interval": args.snapshot_interval,
        "base_seed": args.base_seed,
        "regime": args.regime,
    }
    return ExperimentConfig(**values)


def _numba_thread_capacity() -> int:
    """Return the configured physical Numba thread capacity for CLI diagnostics."""
    try:
        from experiments.numba_kernel import get_num_threads, numba

        if numba is None:
            return 1
        return int(getattr(numba.config, "NUMBA_NUM_THREADS", get_num_threads()))
    except Exception:
        # Diagnostics must not turn a completed experiment into a failed CLI
        # call when the optional runtime fallback is active.
        return 1


def _validate_analysis_inputs(experiment_dir: Path) -> None:
    """Validate every manifest/common/result artifact without writing reports."""
    from analysis.reporting import _load_complete_experiment

    _load_complete_experiment(experiment_dir)


def _record_timing(experiment_dir: Path, regime: str | None, **seconds: float) -> None:
    """Grava/atualiza ``timing.json`` do fluxo por regime, preservando chaves anteriores."""
    from experiments.storage import atomic_write_json, read_json

    path = experiment_dir / "timing.json"
    prior = read_json(path) if path.exists() else {}
    document = dict(prior) if isinstance(prior, dict) else {}
    document.update(timing_fields(regime, **seconds))
    experiment_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, document)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    experiment_id = validate_experiment_id(args.experiment_id)
    experiment_dir = regime_flow_directory(Path(args.results_root) / experiment_id, args.regime)

    if args.command == "metrics-vs-tau":
        from analysis.metrics_vs_tau import WindowCoverageError, aggregate_metrics_vs_tau
        from visualization.experiment_plots import plot_metrics_vs_tau_publication

        try:
            summary = aggregate_metrics_vs_tau(
                experiment_dir,
                window_start=args.window_start,
                window_end=args.window_end,
            )
        except WindowCoverageError as error:
            print(f"metrics_vs_tau: lacuna de dados: {error}", file=sys.stderr)
            return 1
        except FileNotFoundError as error:
            print(f"metrics_vs_tau: lacuna de dados: artefato ausente: {error.filename}", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"metrics_vs_tau: entrada inválida: {error}", file=sys.stderr)
            return 1
        pdf_path, png_path = plot_metrics_vs_tau_publication(
            summary.rows,
            experiment_dir / "figures",
            summary.window_start,
            summary.window_end,
            summary.n_realizations,
            summary.interpretation,
        )
        print(
            f"metrics_vs_tau: R={summary.n_realizations}, "
            f"janela=[{summary.window_start}, {summary.window_end}], "
            f"PDF={pdf_path}, PNG={png_path}"
        )
        return 0

    if args.command == "analyze" and args.regime is not None:
        # Somente leitura: sem resultados simulados do regime, nada é criado.
        if not (
            (experiment_dir / "protocol.json").is_file()
            and (experiment_dir / "manifest.json").is_file()
        ):
            print(
                f"análise: não há resultados simulados para o regime {args.regime} "
                f"e o experimento {experiment_id} em {experiment_dir}",
                file=sys.stderr,
            )
            return 1
        try:
            _validate_analysis_inputs(experiment_dir)
        except Exception as error:
            print(
                f"análise: resultados do regime {args.regime} ausentes ou inválidos: {error}",
                file=sys.stderr,
            )
            return 1

    if args.command in ("simulate", "all"):
        # Construct this before run_experiment so invalid operational input is
        # rejected before the runner can acquire a lease or touch artifacts.
        execution = ExecutionConfig(max_workers=args.max_workers)

        from experiments.runner import run_experiment

        simulation_started = time.perf_counter()
        summary = run_experiment(_config_from_args(args), execution=execution)
        simulation_seconds = time.perf_counter() - simulation_started
        print(
            "simulação: "
            + format_run_summary(
                args.regime,
                summary.total,
                summary.completed,
                summary.skipped,
                summary.failed,
                summary.experiment_dir,
            )
            + f", slots={execution.max_workers}, threads_numba={_numba_thread_capacity()}"
        )
        if args.regime is not None:
            _record_timing(
                Path(summary.experiment_dir), args.regime, simulation_seconds=simulation_seconds
            )

        if args.command == "simulate":
            return exit_code_for_failed(summary.failed)

        if summary.failed:
            print(
                "análise: ignorada porque a execução contém cenários failed",
                file=sys.stderr,
            )
            return 1

        try:
            # Keep this validation separate from generate_report: the all
            # command must not begin analysis until the complete disk state has
            # passed the same checks used by the report generator.
            _validate_analysis_inputs(experiment_dir)
        except Exception as error:
            print(f"análise: ignorada; artefatos inválidos: {error}", file=sys.stderr)
            return 1

    if args.command in ("analyze", "all"):
        from analysis.reporting import generate_report

        analysis_started = time.perf_counter()
        report = generate_report(experiment_dir)
        if args.regime is not None:
            _record_timing(
                experiment_dir, args.regime,
                analysis_seconds=time.perf_counter() - analysis_started,
            )
        print(
            f"análise: tables={len(report.tables)}, figures={len(report.figures)}, "
            f"diretório={report.experiment_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
