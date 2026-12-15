# Local Object Detection Platform
#
# Everything here runs on this machine. No target contacts an external
# service except package installation.

.DEFAULT_GOAL := help
SHELL := /bin/bash

VENV        := .venv
PYTHON      := $(VENV)/bin/python
PIP         := $(VENV)/bin/pip
BACKEND     := backend
FRONTEND    := frontend
PORT        ?= 8000

.PHONY: help install install-backend install-frontend install-gpu dev dev-backend \
        dev-frontend build test test-backend test-frontend typecheck lint setup \
        clean clean-data reset demo smart-select-model

help: ## Show this help
	@echo "Local Object Detection Platform"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Backend port is $(PORT). Override with:  make dev PORT=8010"

# --- Installation -----------------------------------------------------
install: install-backend install-frontend setup ## Install everything and verify
	@echo ""
	@echo "✓ Installation complete. Start with:  ./start.sh"

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip

install-backend: $(VENV) ## Install Python dependencies (CPU PyTorch)
	@echo "Installing backend dependencies…"
	$(PIP) install --quiet torch torchvision \
	  --index-url https://download.pytorch.org/whl/cpu \
	  --extra-index-url https://pypi.org/simple
	$(PIP) install --quiet -r $(BACKEND)/requirements.txt

install-gpu: $(VENV) ## Install with CUDA PyTorch instead of the CPU build
	@echo "Installing backend dependencies with CUDA 12.4 support…"
	$(PIP) install --quiet torch torchvision \
	  --index-url https://download.pytorch.org/whl/cu124
	$(PIP) install --quiet -r $(BACKEND)/requirements.txt
	@$(PYTHON) -c "import torch; print('CUDA available:', torch.cuda.is_available())"

install-frontend: ## Install Node dependencies
	@echo "Installing frontend dependencies…"
	cd $(FRONTEND) && npm install

setup: ## Verify the environment and create data directories
	$(PYTHON) scripts/setup.py

smart-select-model: ## Download and verify the Smart Select model (then works offline)
	$(PYTHON) scripts/download_smart_select_model.py --verify

# --- Development -------------------------------------------------------
dev: ## Run backend + frontend together
	PORT=$(PORT) ./start.sh

dev-backend: ## Run the backend only (with autoreload)
	cd $(BACKEND) && PYTHONPATH=. ../$(PYTHON) -m uvicorn app.main:app \
	  --host 127.0.0.1 --port $(PORT) --reload

dev-frontend: ## Run the frontend dev server only
	cd $(FRONTEND) && VITE_API_TARGET=http://127.0.0.1:$(PORT) npm run dev

build: ## Build the frontend for production (served by the backend)
	cd $(FRONTEND) && npm run build
	@echo "✓ Built to $(FRONTEND)/dist — the backend now serves it at /"

# --- Quality ------------------------------------------------------------
test: test-backend test-frontend ## Run the full test suite

test-backend: ## Run backend tests
	cd $(BACKEND) && PYTHONPATH=. ../$(PYTHON) -m pytest

test-frontend: ## Run frontend tests
	cd $(FRONTEND) && npm run test

typecheck: ## TypeScript type check
	cd $(FRONTEND) && npx tsc --noEmit

lint: ## Lint the Python backend (requires ruff)
	$(VENV)/bin/ruff check $(BACKEND)/app $(BACKEND)/tests scripts || \
	  echo "ruff is not installed: pip install ruff"

# --- Demo ----------------------------------------------------------------
demo: ## Generate synthetic demo images to try the pipeline
	$(PYTHON) scripts/make_demo_data.py --output /tmp/od_demo_images --count 40
	@echo ""
	@echo "Now try:"
	@echo "  cd backend && PYTHONPATH=. ../$(PYTHON) -m app.cli create-project Demo -c pregnancy_test_kit"
	@echo "  cd backend && PYTHONPATH=. ../$(PYTHON) -m app.cli import-images 1 /tmp/od_demo_images"

# --- Cleaning -------------------------------------------------------------
clean: ## Remove build artefacts and caches (keeps your data)
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} + 2>/dev/null || true
	rm -rf $(BACKEND)/.pytest_cache $(FRONTEND)/dist $(FRONTEND)/.vite
	@echo "✓ Cleaned build artefacts. Your data/ directory is untouched."

clean-data: ## DELETE the database, datasets, models and predictions
	@echo "This deletes ALL projects, annotations, datasets and models."
	@echo "Your original image files are NOT affected."
	@read -p "Type 'yes' to confirm: " confirm && [ "$$confirm" = "yes" ] || exit 1
	rm -rf data/app.db data/app.db-wal data/app.db-shm \
	       data/projects data/datasets data/models data/predictions data/logs
	$(PYTHON) scripts/setup.py

reset: clean clean-data ## Clean everything and start fresh
