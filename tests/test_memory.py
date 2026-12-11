"""Testes de experiments/memory.py: memória disponível com cgroups v1/v2."""
from pathlib import Path
import warnings

import pytest

from experiments import memory
from experiments import pilot_memory

GB = 10**9
HOST_BYTES = 64 * GB


def _meminfo(tmp_path: Path, available: int = HOST_BYTES) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(f"MemTotal: 1 kB\nMemAvailable: {available // 1024} kB\n")
    return path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _v2(
    directory: Path,
    limit: str,
    current: int | None,
    inactive: int | None = None,
    high: str | None = None,
) -> None:
    _write(directory / "memory.max", limit)
    if high is not None:
        _write(directory / "memory.high", high)
    if current is not None:
        _write(directory / "memory.current", str(current))
    if inactive is not None:
        _write(directory / "memory.stat", f"anon 1\ninactive_file {inactive}\n")


def _v1(
    directory: Path, limit: str, usage: int | None, inactive: int | None = None
) -> None:
    _write(directory / "memory.limit_in_bytes", limit)
    if usage is not None:
        _write(directory / "memory.usage_in_bytes", str(usage))
    if inactive is not None:
        _write(directory / "memory.stat", f"cache 1\ntotal_inactive_file {inactive}\n")


@pytest.fixture
def sistema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Árvore falsa de /proc e /sys/fs/cgroup; devolve a raiz do cgroup."""
    root = tmp_path / "cgroup"
    root.mkdir()
    monkeypatch.setattr(memory, "_MEMINFO_PATH", _meminfo(tmp_path))
    monkeypatch.setattr(memory, "_CGROUP_ROOT", root)
    monkeypatch.setattr(memory, "_PROC_SELF_CGROUP", tmp_path / "proc_cgroup")
    return root


def _proc(tmp_path: Path, text: str) -> None:
    (tmp_path / "proc_cgroup").write_text(text)


def test_exemplo_do_usuario_v2_limite_2gb_uso_1_5gb(sistema: Path) -> None:
    _v2(sistema, str(2 * GB), 1_500_000_000)
    assert memory.read_available_memory_bytes() == 500_000_000


def test_exemplo_do_usuario_v1(sistema: Path) -> None:
    _v1(sistema / "memory", str(2 * GB), 1_500_000_000)
    assert memory.read_available_memory_bytes() == 500_000_000


def test_inactive_file_v2_e_recuperavel(sistema: Path) -> None:
    _v2(sistema, str(2 * GB), 1_500_000_000, inactive=400_000_000)
    assert memory.read_available_memory_bytes() == 900_000_000


def test_total_inactive_file_v1_e_recuperavel(sistema: Path) -> None:
    _v1(sistema / "memory", str(2 * GB), 1_500_000_000, inactive=400_000_000)
    assert memory.read_available_memory_bytes() == 900_000_000


def test_recuperavel_maior_que_uso_nao_excede_o_limite(sistema: Path) -> None:
    _v2(sistema, str(2 * GB), 100, inactive=10 * GB)
    assert memory.read_available_memory_bytes() == 2 * GB


def test_uso_acima_do_limite_da_zero(sistema: Path) -> None:
    _v2(sistema, str(GB), 2 * GB)
    assert memory.read_available_memory_bytes() == 0


def test_max_e_ilimitado_v2(sistema: Path) -> None:
    _v2(sistema, "max\n", 5 * GB)
    assert memory.read_available_memory_bytes() == HOST_BYTES


def test_limite_v1_gigante_e_ilimitado(sistema: Path) -> None:
    _v1(sistema / "memory", "9223372036854771712\n", 5 * GB)
    assert memory.read_available_memory_bytes() == HOST_BYTES


def test_memory_high_menor_que_max_prevalece(sistema: Path) -> None:
    _v2(sistema, str(4 * GB), 1 * GB, high=str(2 * GB))
    assert memory.read_available_memory_bytes() == GB


def test_memavailable_menor_que_cgroup_prevalece(sistema: Path) -> None:
    _v2(sistema, str(100 * GB), 0)
    assert memory.read_available_memory_bytes() == HOST_BYTES


def test_arquivo_de_uso_ausente_avisa_e_usa_so_o_limite(sistema: Path) -> None:
    _v2(sistema, str(2 * GB), None)
    with pytest.warns(UserWarning, match="memory.current"):
        assert memory.read_available_memory_bytes() == 2 * GB


def test_arquivo_de_uso_ilegivel_avisa(sistema: Path) -> None:
    _v2(sistema, str(2 * GB), None)
    _write(sistema / "memory.current", "lixo")
    with pytest.warns(UserWarning):
        assert memory.read_available_memory_bytes() == 2 * GB


def test_raiz_sem_arquivos_nao_avisa(sistema: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert memory.read_available_memory_bytes() == HOST_BYTES


def test_ancestral_mais_restritivo_v2(sistema: Path, tmp_path: Path) -> None:
    _proc(tmp_path, "0::/a/b/c\n")
    _v2(sistema / "a", str(2 * GB), 1_500_000_000)
    _v2(sistema / "a" / "b", "max", 1_000_000_000)
    _v2(sistema / "a" / "b" / "c", "max", 100)
    assert memory.read_available_memory_bytes() == 500_000_000


def test_ancestral_mais_restritivo_v1(sistema: Path, tmp_path: Path) -> None:
    _proc(tmp_path, "4:cpu:/x\n3:memory:/a/b/c\n")
    memory_root = sistema / "memory"
    _v1(memory_root / "a", str(2 * GB), 1_500_000_000)
    _v1(memory_root / "a" / "b" / "c", str(10**12), 100)
    assert memory.read_available_memory_bytes() == 500_000_000


def test_caminho_com_ponto_ponto_nao_sai_da_raiz(tmp_path: Path) -> None:
    root = tmp_path / "cgroup"
    assert memory.resolve_process_cgroup_dirs("0::/a/../../etc\n", root) == []
    assert memory.resolve_process_cgroup_dirs("2:memory:/..\n", root) == []


def test_resolve_dirs_inclui_ancestrais_sem_a_raiz(tmp_path: Path) -> None:
    root = tmp_path / "cgroup"
    assert memory.resolve_process_cgroup_dirs("0::/a/b\n", root) == [
        ("v2", root / "a" / "b"),
        ("v2", root / "a"),
    ]
    assert memory.resolve_process_cgroup_dirs("0::/\n", root) == []


def test_memavailable_ausente_devolve_none_com_aviso(
    sistema: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meminfo = tmp_path / "meminfo_ruim"
    meminfo.write_text("MemTotal: 1 kB\n")
    monkeypatch.setattr(memory, "_MEMINFO_PATH", meminfo)
    with pytest.warns(UserWarning):
        assert memory.read_available_memory_bytes() is None


def test_meminfo_mal_formado_devolve_none() -> None:
    assert memory.parse_meminfo_available("MemAvailable: abc kB\n") is None
    assert memory.parse_meminfo_available("MemAvailable: 1 MB\n") is None
    assert memory.parse_meminfo_available("MemAvailable: 2 kB\n") == 2048


def test_parse_limite_negativo_levanta() -> None:
    with pytest.raises(ValueError):
        memory.parse_cgroup_limit("-1")


def test_parse_memory_stat_chave_ausente_e_zero() -> None:
    assert memory.parse_memory_stat("anon 5\n", "inactive_file") == 0


def test_reexport_no_pilot_memory() -> None:
    assert pilot_memory.read_available_memory_bytes is memory.read_available_memory_bytes
