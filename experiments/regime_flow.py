"""Funções puras compartilhadas pelos fluxos de execução separados por regime.

Este módulo não importa ``PilotConfig`` nem ``ExperimentConfig`` para evitar
import circular: ambos os módulos de configuração importam daqui.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from config import REGIMES

REGIMES_SUBDIRECTORY = "regimes"


class InvalidRegimeSelectorError(ValueError):
    """Valor de ``--regime`` fora de ``REGIMES``."""


def validate_regime_selector(value: str | None) -> str | None:
    """Valida o seletor de regime sem nenhum efeito em disco.

    Devolve ``value`` inalterado quando é ``None`` ou um elemento de ``REGIMES``.
    Caso contrário, levanta ``InvalidRegimeSelectorError`` citando o valor
    recusado e listando ``REGIMES``.
    """
    if value is None:
        return None
    if not isinstance(value, str) or value not in REGIMES:
        raise InvalidRegimeSelectorError(
            f"regime inválido: {value!r}; valores válidos: {REGIMES}"
        )
    return value


def regime_flow_directory(base_dir: Path, regime: str | None) -> Path:
    """Devolve ``base_dir / 'regimes' / regime``, ou ``base_dir`` se ``regime`` é ``None``."""
    validated = validate_regime_selector(regime)
    base = Path(base_dir)
    if validated is None:
        return base
    return base / REGIMES_SUBDIRECTORY / validated


def _regime_label(document: object) -> str:
    if isinstance(document, Mapping):
        value = document.get("regime")
        return "all" if value is None else str(value)
    return "desconhecido"


def protocol_mismatch_message(
    directory: Path,
    persisted: object,
    expected: Mapping[str, Any],
    id_option: str,
) -> str:
    """Mensagem de protocolo incompatível: regime persistido, solicitado e parâmetros divergentes.

    Função pura, sem efeito em disco. ``id_option`` é o nome da opção de
    identificador sugerida ao operador (``pilot_id`` ou ``experiment_id``).
    """
    if isinstance(persisted, Mapping):
        keys = sorted(set(persisted) | set(expected))
        differing = [
            key for key in keys
            if key != "protocol_sha256" and persisted.get(key) != expected.get(key)
        ]
        if "regime" in differing:
            differing.remove("regime")
        parameters = ", ".join(differing) if differing else "nenhum campo individual (hash do protocolo)"
    else:
        parameters = "protocolo persistido ilegível ou malformado"
    return (
        f"protocolo incompatível em {directory}: o identificador já existe com outro protocolo; "
        f"regime persistido={_regime_label(persisted)}, regime solicitado={_regime_label(expected)}; "
        f"parâmetros incompatíveis: {parameters}; use outro {id_option}"
    )


def is_legacy_directory(path: Path) -> bool:
    """Indica se ``path`` contém ``protocol.json`` e ``manifest.json`` diretamente.

    Uso restrito a diagnóstico; o runner nunca usa isto para decidir onde ler ou gravar.
    """
    directory = Path(path)
    return (directory / "protocol.json").is_file() and (directory / "manifest.json").is_file()


ALL_REGIMES_LABEL = "all"


def regime_label(regime: str | None) -> str:
    """Nome do regime para resumo e ``timing.json``: ``all`` quando ``regime`` é ``None``."""
    validated = validate_regime_selector(regime)
    return ALL_REGIMES_LABEL if validated is None else validated


def format_run_summary(
    regime: str | None,
    total: int,
    completed: int,
    skipped: int,
    failed: int,
    directory: Path,
) -> str:
    """Linha de resumo com regime, total, completed, skipped, failed e diretório."""
    return (
        f"regime={regime_label(regime)}, total={total}, completed={completed}, "
        f"skipped={skipped}, failed={failed}, diretório={directory}"
    )


def exit_code_for_failed(failed: int) -> int:
    """Código de saída: diferente de zero se, e somente se, ``failed > 0``."""
    return 1 if failed > 0 else 0


def timing_fields(
    regime: str | None,
    simulation_seconds: float | None = None,
    analysis_seconds: float | None = None,
) -> dict[str, Any]:
    """Campos de ``timing.json`` do fluxo; etapas não concluídas (``None``) são omitidas."""
    fields: dict[str, Any] = {"regime": regime_label(regime)}
    if simulation_seconds is not None:
        fields["simulation_seconds"] = float(simulation_seconds)
    if analysis_seconds is not None:
        fields["analysis_seconds"] = float(analysis_seconds)
    return fields
