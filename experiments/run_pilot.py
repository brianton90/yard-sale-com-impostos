import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any

from experiments.configuration import ExecutionConfig
from experiments.pilot_configuration import (
    PilotConfig,
    load_stability_margins,
    validate_pilot_directory,
    validate_pilot_id,
    validate_pilot_results_root,
)
from config import REGIMES
from experiments.regime_flow import (
    exit_code_for_failed,
    format_run_summary,
    regime_flow_directory,
    timing_fields,
)
from experiments.storage import atomic_write_json, read_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _add_location_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pilot-id", default="main", help="identificador seguro do piloto")
    parser.add_argument("--results-root", default="Results/pilots", help="diretório que contém os pilotos")
    parser.add_argument(
        "--regime", choices=REGIMES, default=None,
        help="restringe o fluxo a um regime (padrão: todos os regimes)",
    )


def _add_simulation_arguments(parser: argparse.ArgumentParser) -> None:
    _add_location_arguments(parser)
    parser.add_argument(
        "--stability-config", default="config/stability_margins.example.json",
        help="arquivo JSON com as margens de estabilidade",
    )
    parser.add_argument(
        "--max-workers", type=int, default=1,
        help="número máximo de cenários executados simultaneamente",
    )
    parser.add_argument("--n-realizations", type=int, default=10)
    parser.add_argument("--n-agents", type=int, default=10000)
    parser.add_argument("--t-horizon", type=int, default=300)
    parser.add_argument("--base-seed", type=int, default=2025)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Executa e analisa o piloto 2T de estabilidade Yard-Sale.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    simulate = subparsers.add_parser("simulate", help="simula ou retoma os resultados brutos 2T")
    _add_simulation_arguments(simulate)
    analyze = subparsers.add_parser("analyze", help="recria tabelas e figuras apenas dos dados brutos")
    _add_location_arguments(analyze)
    all_parser = subparsers.add_parser("all", help="simula/retoma e depois analisa")
    _add_simulation_arguments(all_parser)
    return parser


def _config_from_args(args: argparse.Namespace) -> PilotConfig:
    values: dict[str, Any] = {
        "pilot_id": args.pilot_id, "results_root": args.results_root,
        "n_realizations": args.n_realizations, "n_agents": args.n_agents,
        "t_horizon": args.t_horizon, "base_seed": args.base_seed,
    }
    return PilotConfig(regime=args.regime, **values)


def _has_simulated_results(pilot_dir: Path) -> bool:
    """Indica se o diretório do fluxo contém protocolo, manifesto e resultados brutos."""
    raw = pilot_dir / "raw"
    return (
        (pilot_dir / "protocol.json").is_file()
        and (pilot_dir / "manifest.json").is_file()
        and raw.is_dir()
        and any(path.name != "common_inputs.npz" for path in raw.rglob("*.npz"))
    )


def _mib(value: int | None) -> str:
    return "indisponível" if value is None else f"{value / (1 << 20):.1f}"


def _record_simulation_timing(
    pilot_dir: Path, summary: Any, started_at: str, seconds: float, max_workers: int = 1,
    regime: str | None = None,
) -> dict[str, Any]:
    path = pilot_dir / "timing.json"
    prior = read_json(path) if path.exists() else {}
    document = dict(prior) if isinstance(prior, dict) else {}
    document["simulation"] = {
        "started_at_utc": started_at,
        "finished_at_utc": _utc_now(),
        "wall_seconds": seconds,
        "reported_2t_compute_seconds": summary.simulation_seconds,
        "completed": summary.completed,
        "skipped": summary.skipped,
        "failed": summary.failed,
        "max_workers": max_workers,
        "total": summary.total,
    }
    document.update(timing_fields(regime, simulation_seconds=seconds))
    document["timing_note"] = "T é prefixo da trajetória 2T; não há duração separada inventada para T."
    atomic_write_json(path, document)
    return document["simulation"]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pilot_id = validate_pilot_id(args.pilot_id)
    results_root = validate_pilot_results_root(args.results_root)
    regime = args.regime
    pilot_dir = validate_pilot_directory(
        regime_flow_directory(Path(results_root) / pilot_id, regime)
    )
    all_started = time.perf_counter()
    simulation_summary: dict[str, Any] | None = None

    if args.command in ("simulate", "all"):
        # Validar antes de ler --stability-config ou tocar em artefatos.
        execution = ExecutionConfig(max_workers=args.max_workers)
        margins = load_stability_margins(args.stability_config)
        from experiments.pilot_runner import run_pilot

        started_at = _utc_now()
        phase_started = time.perf_counter()
        summary = run_pilot(_config_from_args(args), margins, execution=execution)
        simulation_summary = _record_simulation_timing(
            summary.pilot_dir, summary, started_at, time.perf_counter() - phase_started,
            execution.max_workers, regime,
        )
        print(
            "simulação 2T: "
            + format_run_summary(
                regime, summary.total, summary.completed, summary.skipped,
                summary.failed, summary.pilot_dir,
            )
            + f", simulation_seconds={summary.simulation_seconds:.6f}, "
            f"slots={summary.slots}, threads_numba={summary.threads_numba}"
        )
        print(
            f"memória: estimativa_MiB={_mib(summary.memory_estimate_bytes)}, "
            f"orçamento_MiB={_mib(summary.memory_budget_bytes if summary.memory_available_bytes is not None else None)}, "
            f"disponível_MiB={_mib(summary.memory_available_bytes)}"
        )
        if args.command == "simulate":
            return exit_code_for_failed(summary.failed)
        if summary.failed:
            print("análise: ignorada porque a execução contém cenários failed", file=sys.stderr)
            return 1
        try:
            from analysis.pilot_reporting import load_complete_pilot

            load_complete_pilot(summary.pilot_dir)
        except Exception as error:
            print(f"análise: ignorada; artefatos inválidos: {error}", file=sys.stderr)
            return 1

    if args.command == "analyze" and not _has_simulated_results(pilot_dir):
        print(
            f"análise: sem resultados simulados para regime={regime or 'all'} em {pilot_dir}; "
            "execute 'simulate' antes de 'analyze'",
            file=sys.stderr,
        )
        return 1

    if args.command in ("analyze", "all"):
        from analysis.pilot_reporting import generate_pilot_report

        report = generate_pilot_report(pilot_dir, simulation_summary=simulation_summary)
        if args.command == "all":
            timing = read_json(report.timing)
            if not isinstance(timing, dict):
                raise ValueError("timing.json inválido")
            timing["all_command_seconds"] = time.perf_counter() - all_started
            atomic_write_json(report.timing, timing)
        print(f"análise: tables={len(report.tables)}, figures={len(report.figures)}, diretório={report.pilot_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
