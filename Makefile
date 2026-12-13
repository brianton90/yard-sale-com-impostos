PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin
EXPERIMENT_ID ?= main
RESULTS_ROOT ?= Results/experiments
EXPERIMENT_R ?= 10
EXPERIMENT_N ?= 10000
EXPERIMENT_STEPS ?= 2000
EXPERIMENT_INITIAL_WEALTH ?= 1.0
EXPERIMENT_TRANSIENT_START ?= 1000
EXPERIMENT_ANALYSIS_END ?= 2000
EXPERIMENT_MOBILITY_DELTA ?= 500
EXPERIMENT_SNAPSHOT_INTERVAL ?= 10
EXPERIMENT_SEED ?= 2025
EXPERIMENT_MAX_WORKERS ?= 1
EXPERIMENT_SMOKE_ID ?= smoke
PILOT_ID ?= main
PILOT_RESULTS_ROOT ?= Results/pilots
STABILITY_CONFIG ?= config/stability_margins.example.json
PILOT_R ?= 10
PILOT_N ?= 10000
PILOT_T ?= 300
PILOT_SEED ?= 2025
PILOT_MAX_WORKERS ?= 1
REGIME_SMOKE_ID ?= regime-smoke

# Argumentos de simulação do experimento (os padrões reproduzem os da CLI).
EXPERIMENT_SIM_ARGS = --n-realizations "$(EXPERIMENT_R)" --n-agents "$(EXPERIMENT_N)" --n-steps "$(EXPERIMENT_STEPS)" --initial-wealth "$(EXPERIMENT_INITIAL_WEALTH)" --transient-start "$(EXPERIMENT_TRANSIENT_START)" --analysis-end "$(EXPERIMENT_ANALYSIS_END)" --mobility-delta "$(EXPERIMENT_MOBILITY_DELTA)" --snapshot-interval "$(EXPERIMENT_SNAPSHOT_INTERVAL)" --base-seed "$(EXPERIMENT_SEED)" --max-workers "$(EXPERIMENT_MAX_WORKERS)"

.DEFAULT_GOAL := help
.PHONY: help install run test experiment analyze-experiment experiment-smoke pilot analyze-pilot pilot-smoke clean \
	pilot-none pilot-transaction pilot-wealth experiment-none experiment-transaction experiment-wealth analyze-pilot-none analyze-pilot-transaction analyze-pilot-wealth analyze-experiment-none analyze-experiment-transaction analyze-experiment-wealth regime-flows-smoke

help: ## Lista os alvos disponíveis
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-20s %s\n", $$1, $$2}'

STAMP := $(VENV)/.installed

$(STAMP): requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -r requirements.txt
	@touch $(STAMP)

install: $(STAMP) ## Cria o venv e instala as dependências

run: install ## Executa a simulação (gera gráficos em Results/)
	MPLBACKEND=Agg $(BIN)/python main.py

test: install ## Roda os testes com pytest
	$(BIN)/python -m pytest tests -q

experiment: install ## Executa ou retoma o experimento científico completo
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment all --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)" $(EXPERIMENT_SIM_ARGS)

analyze-experiment: install ## Recria tabelas e figuras dos dados brutos
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment analyze --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)"

experiment-smoke: install ## Executa uma integração experimental pequena
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment all --experiment-id "$(EXPERIMENT_SMOKE_ID)" --results-root "$(RESULTS_ROOT)" --n-realizations 2 --n-agents 20 --n-steps 8 --transient-start 3 --analysis-end 8 --mobility-delta 2 --snapshot-interval 4 --base-seed "$(EXPERIMENT_SEED)" --max-workers "$(EXPERIMENT_MAX_WORKERS)"

pilot: install ## Executa ou retoma o piloto provisório 2T e o analisa
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations "$(PILOT_R)" --n-agents "$(PILOT_N)" --t-horizon "$(PILOT_T)" --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)"

analyze-pilot: install ## Recria a análise do piloto somente dos dados brutos
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot analyze --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)"

pilot-smoke: install ## Executa os nove cenários do piloto com R=2, N=20, T=8
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations 2 --n-agents 20 --t-horizon 8 --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)"

pilot-none: install ## Executa ou retoma o piloto somente do regime none
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --regime none --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations "$(PILOT_R)" --n-agents "$(PILOT_N)" --t-horizon "$(PILOT_T)" --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)"

pilot-transaction: install ## Executa ou retoma o piloto somente do regime transaction
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --regime transaction --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations "$(PILOT_R)" --n-agents "$(PILOT_N)" --t-horizon "$(PILOT_T)" --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)"

pilot-wealth: install ## Executa ou retoma o piloto somente do regime wealth
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --regime wealth --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations "$(PILOT_R)" --n-agents "$(PILOT_N)" --t-horizon "$(PILOT_T)" --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)"

experiment-none: install ## Executa ou retoma o experimento somente do regime none
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment all --regime none --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)" $(EXPERIMENT_SIM_ARGS)

experiment-transaction: install ## Executa ou retoma o experimento somente do regime transaction
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment all --regime transaction --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)" $(EXPERIMENT_SIM_ARGS)

experiment-wealth: install ## Executa ou retoma o experimento somente do regime wealth
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment all --regime wealth --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)" $(EXPERIMENT_SIM_ARGS)

analyze-pilot-none: install ## Recria a análise do piloto do regime none
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot analyze --regime none --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)"

analyze-pilot-transaction: install ## Recria a análise do piloto do regime transaction
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot analyze --regime transaction --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)"

analyze-pilot-wealth: install ## Recria a análise do piloto do regime wealth
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot analyze --regime wealth --pilot-id "$(PILOT_ID)" --results-root "$(PILOT_RESULTS_ROOT)"

analyze-experiment-none: install ## Recria a análise do experimento do regime none
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment analyze --regime none --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)"

analyze-experiment-transaction: install ## Recria a análise do experimento do regime transaction
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment analyze --regime transaction --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)"

analyze-experiment-wealth: install ## Recria a análise do experimento do regime wealth
	MPLBACKEND=Agg $(BIN)/python -m experiments.run_experiment analyze --regime wealth --experiment-id "$(EXPERIMENT_ID)" --results-root "$(RESULTS_ROOT)"

regime-flows-smoke: install ## Executa os três pilotos por regime com R=2, N=20, T=8
	@set -e; for r in none transaction wealth; do \
		MPLBACKEND=Agg $(BIN)/python -m experiments.run_pilot all --regime $$r --pilot-id "$(REGIME_SMOKE_ID)" --results-root "$(PILOT_RESULTS_ROOT)" --stability-config "$(STABILITY_CONFIG)" --n-realizations 2 --n-agents 20 --t-horizon 8 --base-seed "$(PILOT_SEED)" --max-workers "$(PILOT_MAX_WORKERS)" || exit $$?; \
	done

clean: ## Remove venv e caches
	rm -rf $(VENV) .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
