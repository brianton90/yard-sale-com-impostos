"""Leitura da memória disponível (host e cgroups v1/v2), sem depender do piloto.

Disponível = min(MemAvailable do host, restante de cada nível de cgroup), com
restante = max(0, limite - (uso - recuperável)). O cache de páginas inativo
(``inactive_file``) é recuperável pelo kernel e por isso não conta como uso.
Os caminhos são constantes do módulo para permitir monkeypatch nos testes.
"""
from pathlib import Path
import warnings

_MEMINFO_PATH = Path("/proc/meminfo")
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")

# RSS medida (/proc/self/status, VmRSS) de um processo que importa numpy, numba,
# matplotlib, experiments.* e simulation.engine: ~100 MiB. Arredondada para 128 MiB.
_INTERPRETER_BASE_BYTES = 128 << 20

# Valores a partir deste limiar (v1 usa ~2**63 para "sem limite") são ilimitados.
_UNLIMITED_THRESHOLD = 1 << 62


def parse_meminfo_available(text: str) -> int | None:
    """Devolve MemAvailable em bytes, ou None se ausente ou mal formado."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                return None
            try:
                value = int(fields[1]) * 1024
            except ValueError:
                return None
            return value if value >= 0 else None
    return None


def parse_cgroup_limit(text: str) -> int | None:
    """Devolve o limite em bytes, ou None quando ilimitado (`max` ou >= 2**62)."""
    value = text.strip()
    if value == "max":
        return None
    parsed = int(value)
    if parsed < 0:
        raise ValueError("limite negativo")
    if parsed >= _UNLIMITED_THRESHOLD:
        return None
    return parsed


def parse_memory_stat(text: str, key: str) -> int:
    """Valor da chave em memory.stat; 0 quando a chave não existe."""
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == key:
            return int(fields[1])
    return 0


def _remaining(limit: int, usage: int, reclaimable: int) -> int:
    return max(0, limit - max(0, usage - reclaimable))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="ascii")


def _remaining_from_files(
    limits: tuple[Path, ...],
    usage_path: Path,
    stat_path: Path,
    stat_key: str,
) -> int | None:
    """Restante de um nível de cgroup, ou None se o nível não tem limite.

    Arquivo de limite ausente = nível sem limite (normal na raiz). Falha ao ler
    uso ou estatística degrada para só o limite, com aviso.
    """
    limit: int | None = None
    for path in limits:
        if not path.exists():
            continue
        try:
            value = parse_cgroup_limit(_read_text(path))
        except (OSError, ValueError) as error:
            warnings.warn(
                f"não foi possível interpretar {path} ({error}); nível de cgroup ignorado.",
                UserWarning,
                stacklevel=3,
            )
            continue
        if value is not None and (limit is None or value < limit):
            limit = value
    if limit is None:
        return None
    try:
        usage = int(_read_text(usage_path).strip())
    except (OSError, ValueError) as error:
        warnings.warn(
            f"não foi possível ler o uso de memória em {usage_path} ({error}); "
            "usando apenas o limite do cgroup, sem descontar o consumo atual.",
            UserWarning,
            stacklevel=3,
        )
        return limit
    reclaimable = 0
    if stat_path.exists():
        try:
            reclaimable = parse_memory_stat(_read_text(stat_path), stat_key)
        except (OSError, ValueError) as error:
            warnings.warn(
                f"não foi possível ler {stat_path} ({error}); "
                "memória recuperável considerada nula.",
                UserWarning,
                stacklevel=3,
            )
    return _remaining(limit, usage, reclaimable)


def read_cgroup_v2_remaining(directory: Path) -> int | None:
    """Restante de um diretório cgroup v2: limite = min(memory.max, memory.high)."""
    return _remaining_from_files(
        (directory / "memory.max", directory / "memory.high"),
        directory / "memory.current",
        directory / "memory.stat",
        "inactive_file",
    )


def read_cgroup_v1_remaining(directory: Path) -> int | None:
    """Restante de um diretório cgroup v1 (controlador memory)."""
    return _remaining_from_files(
        (directory / "memory.limit_in_bytes",),
        directory / "memory.usage_in_bytes",
        directory / "memory.stat",
        "total_inactive_file",
    )


def _hierarchy(base: Path, relative: str) -> list[Path] | None:
    """Diretório ``base/relative`` e ancestrais até (excluindo) ``base``.

    Devolve None se o caminho tenta sair da raiz (`..`).
    """
    parts = [part for part in relative.split("/") if part]
    if ".." in parts:
        return None
    return [base.joinpath(*parts[:depth]) for depth in range(len(parts), 0, -1)]


def resolve_process_cgroup_dirs(
    proc_cgroup_text: str, root: Path
) -> list[tuple[str, Path]]:
    """Diretórios de cgroup do processo e de seus ancestrais, sob ``root``.

    Devolve pares ``("v2" | "v1", diretório)``. A própria raiz não é incluída
    (é tratada à parte). Caminhos com `..` são descartados.
    """
    result: list[tuple[str, Path]] = []
    for line in proc_cgroup_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, relative = fields
        if controllers == "":
            version, base = "v2", root
        elif "memory" in controllers.split(","):
            version, base = "v1", root / "memory"
        else:
            continue
        directories = _hierarchy(base, relative.strip())
        if directories is None:
            continue
        result.extend((version, directory) for directory in directories)
    return result


def read_available_memory_bytes() -> int | None:
    """MemAvailable limitado pelo restante de cada cgroup; None se o host não puder ser lido."""
    try:
        available = parse_meminfo_available(_read_text(_MEMINFO_PATH))
    except OSError:
        available = None
    if available is None:
        warnings.warn(
            f"não foi possível ler MemAvailable em {_MEMINFO_PATH}.",
            UserWarning,
            stacklevel=2,
        )
        return None
    levels: list[tuple[str, Path]] = [
        ("v2", _CGROUP_ROOT),
        ("v1", _CGROUP_ROOT / "memory"),
    ]
    try:
        levels.extend(
            resolve_process_cgroup_dirs(_read_text(_PROC_SELF_CGROUP), _CGROUP_ROOT)
        )
    except OSError as error:
        if _PROC_SELF_CGROUP.exists():
            warnings.warn(
                f"não foi possível ler {_PROC_SELF_CGROUP} ({error}); "
                "ancestrais de cgroup ignorados.",
                UserWarning,
                stacklevel=2,
            )
    seen: set[Path] = set()
    for version, directory in levels:
        if directory in seen:
            continue
        seen.add(directory)
        try:
            remaining = (
                read_cgroup_v2_remaining(directory)
                if version == "v2"
                else read_cgroup_v1_remaining(directory)
            )
        except OSError as error:
            warnings.warn(
                f"falha ao ler cgroup em {directory} ({error}); nível ignorado.",
                UserWarning,
                stacklevel=2,
            )
            continue
        if remaining is not None and remaining < available:
            available = remaining
    return available
