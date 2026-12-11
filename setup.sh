#!/usr/bin/env bash
# Instala tudo o que é necessário para rodar a simulação Yard-Sale:
# dependências do sistema (python3, venv, make), ambiente virtual .venv e
# pacotes de requirements.txt. Pode ser executado várias vezes sem problema.
#
# Uso:
#   ./setup.sh               # instalação completa
#   ./setup.sh --no-system   # não tenta instalar pacotes do sistema
#   ./setup.sh --no-verify   # pula o teste rápido final
#   PYTHON=python3.11 ./setup.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
MIN_PY_MAJOR=3
MIN_PY_MINOR=10
INSTALL_SYSTEM=1
VERIFY=1

for arg in "$@"; do
  case "$arg" in
    --no-system) INSTALL_SYSTEM=0 ;;
    --no-verify) VERIFY=0 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Opção desconhecida: $arg" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33maviso:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merro:\033[0m %s\n' "$*" >&2; exit 1; }

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

python_ok() {
  command -v "$PYTHON" >/dev/null 2>&1 &&
    "$PYTHON" -c "import sys; sys.exit(0 if sys.version_info >= ($MIN_PY_MAJOR, $MIN_PY_MINOR) else 1)" 2>/dev/null
}

venv_ok() {
  local tmp
  tmp="$(mktemp -d)"
  if "$PYTHON" -m venv "$tmp/v" >/dev/null 2>&1; then
    rm -rf "$tmp"; return 0
  fi
  rm -rf "$tmp"; return 1
}

install_system_packages() {
  log "Instalando dependências do sistema (python3, venv, pip, make)"
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO apt-get update
    $SUDO apt-get install -y python3 python3-venv python3-pip make
  elif command -v dnf >/dev/null 2>&1; then
    $SUDO dnf install -y python3 python3-pip make
  elif command -v pacman >/dev/null 2>&1; then
    $SUDO pacman -Sy --needed --noconfirm python python-pip make
  elif command -v brew >/dev/null 2>&1; then
    brew install python make
  else
    warn "gerenciador de pacotes não reconhecido; instale python3 (>= ${MIN_PY_MAJOR}.${MIN_PY_MINOR}), venv, pip e make manualmente."
    return 1
  fi
}

# 1. Dependências do sistema, só se algo estiver faltando.
need_system=0
python_ok || need_system=1
{ python_ok && venv_ok; } || need_system=1
command -v make >/dev/null 2>&1 || need_system=1

if [ "$need_system" -eq 1 ]; then
  if [ "$INSTALL_SYSTEM" -eq 1 ]; then
    install_system_packages || true
  else
    warn "faltam dependências do sistema e --no-system foi usado."
  fi
fi

python_ok || die "Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR} não encontrado (comando: $PYTHON)."
venv_ok   || die "o módulo venv do Python não funciona. No Debian/Ubuntu: sudo apt-get install python3-venv"
command -v make >/dev/null 2>&1 || warn "make não encontrado: os alvos 'make ...' não funcionarão, mas as CLIs sim."

log "Python: $("$PYTHON" --version 2>&1) ($(command -v "$PYTHON"))"

# 2. Ambiente virtual.
if [ ! -x "$VENV/bin/python" ]; then
  log "Criando ambiente virtual em $VENV"
  "$PYTHON" -m venv "$VENV"
else
  log "Ambiente virtual $VENV já existe"
fi

# 3. Pacotes Python.
log "Instalando dependências de requirements.txt"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r requirements.txt
# O Makefile usa este arquivo para saber que a instalação já foi feita.
touch "$VENV/.installed"

# 4. Diretórios de saída.
mkdir -p Results/pilots Results/experiments

# 5. Verificação rápida.
log "Conferindo as bibliotecas"
"$VENV/bin/python" - <<'PY'
import numpy, matplotlib, pytest
print(f"numpy {numpy.__version__}, matplotlib {matplotlib.__version__}, pytest {pytest.__version__}")
try:
    import numba
    print(f"numba {numba.__version__}")
except Exception as error:  # a simulação cai para o modo sem Numba
    print(f"aviso: numba indisponível ({error}); a simulação ficará mais lenta")
PY

if [ "$VERIFY" -eq 1 ]; then
  log "Rodando um teste rápido da simulação (R=2, N=20, T=8)"
  MPLBACKEND=Agg "$VENV/bin/python" -m experiments.run_pilot all \
    --pilot-id setup-check --results-root "$(mktemp -d)" \
    --stability-config config/stability_margins.example.json \
    --n-realizations 2 --n-agents 20 --t-horizon 8 --max-workers 1
fi

cat <<MSG

Instalação concluída.

Próximos passos:
  make run                  # simulação simples (gráficos em Results/)
  make pilot-wealth         # piloto só do regime wealth
  make experiment-wealth    # experimento só do regime wealth
  make test                 # testes (leva alguns minutos)
  make help                 # lista todos os alvos
MSG
