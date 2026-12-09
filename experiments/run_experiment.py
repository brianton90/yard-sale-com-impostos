import argparse
from pathlib import Path
import sys
from typing import Any

from experiments.configuration import ExecutionConfig, ExperimentConfig, validate_experiment_id


def _add_location_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--experiment-id", default="main", help="identificador do experimento")
    parser.add_argument(
        "--results-root",
        default="Results/experiments",
        help="diretório que contém os experiment_id",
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
    parser.add_argument("--n-steps", type=int, default=300)
    parser.add_argument("--initial-wealth", type=float, default=1.0)
    parser.add_argument("--transient-start", type=int, default=150)
    parser.add_argument("--analysis-end", type=int, default=300)
    parser.add_argument("--mobility-delta", type=int, default=50)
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    experiment_id = validate_experiment_id(args.experiment_id)
    experiment_dir = Path(args.results_root) / experiment_id

    if args.command in ("simulate", "all"):
        # Construct this before run_experiment so invalid operational input is
        # rejected before the runner can acquire a lease or touch artifacts.
        execution = ExecutionConfig(max_workers=args.max_workers)

        from experiments.runner import run_experiment

        summary = run_experiment(_config_from_args(args), execution=execution)
        print(
            f"simulação: total={summary.total}, completed={summary.completed}, "
            f"skipped={summary.skipped}, failed={summary.failed}, "
            f"diretório={summary.experiment_dir}, slots={execution.max_workers}, "
            f"threads_numba={_numba_thread_capacity()}"
        )

        if args.command == "simulate":
            return 1 if summary.failed else 0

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

        report = generate_report(experiment_dir)
        print(
            f"análise: tables={len(report.tables)}, figures={len(report.figures)}, "
            f"diretório={report.experiment_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
