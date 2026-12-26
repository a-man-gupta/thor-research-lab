SHELL := /bin/bash
.DEFAULT_GOAL := help

ENV_FILE := $(if $(wildcard .env),.env,.env.example)
-include $(ENV_FILE)

THOR_DATA_DIR ?= /home/profziad-thor-128gb-devkit/thor-lab-data
ROUTER_PORT ?= 8080
WEB_PORT ?= 8090
SANDBOX_IMAGE ?= thor-lab-sandbox:cu130
TRT_MODE ?= --wheel

COMPOSE_ENV := --env-file $(ENV_FILE)
COMPOSE_INF := docker compose $(COMPOSE_ENV) -f infra/docker-compose.inference.yml
COMPOSE_KNOW := docker compose $(COMPOSE_ENV) -f infra/docker-compose.knowledge.yml
COMPOSE_OH := docker compose $(COMPOSE_ENV) -f infra/docker-compose.openhands.yml

.PHONY: help setup-host init-dirs init-secrets sync build-sandbox \
	inference-up inference-down \
	knowledge-up knowledge-down \
	openhands-up openhands-down \
	stack-up stack-down \
	router daemon web bench test security-audit \
	power-maxn power-120w trt-edgellm-build

help: ## Show available make targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup-host: ## Install Docker Engine, NVIDIA Container Toolkit, CUDA env, and data dirs
	sudo ./infra/setup_host.sh

init-dirs: ## Initialize $(THOR_DATA_DIR) directory tree and experiments Git vault
	@mkdir -p "$(THOR_DATA_DIR)"/{models,models/gguf,hf_cache,postgres,qdrant,neo4j,experiments,workspaces,artifacts,literature_cache,benchmarks}
	@if [ ! -d "$(THOR_DATA_DIR)/experiments/.git" ]; then \
		git -C "$(THOR_DATA_DIR)/experiments" init -b main; \
		git -C "$(THOR_DATA_DIR)/experiments" config user.name "Thor Research Lab"; \
		git -C "$(THOR_DATA_DIR)/experiments" config user.email "thor-lab@localhost"; \
		printf "# Thor Research Lab Experiment Vault\n" > "$(THOR_DATA_DIR)/experiments/README.md"; \
		git -C "$(THOR_DATA_DIR)/experiments" add README.md; \
		git -C "$(THOR_DATA_DIR)/experiments" commit -m "chore: initialize experiment vault"; \
	fi
	@echo "Initialized data directories under $(THOR_DATA_DIR)"

init-secrets: ## Initialize strong random secrets in .env (chmod 600, idempotent)
	./scripts/init_secrets.sh

sync: ## Sync Python dependencies via uv (dev, science, security extras)
	uv sync --extra dev --extra science --extra security

build-sandbox: ## Build ARM64 CUDA 13.0 scientific execution sandbox image
	docker build -f infra/sandbox.Dockerfile -t $(SANDBOX_IMAGE) .

inference-up: ## Start primary vLLM and embedding/reranking services
	$(COMPOSE_INF) up -d

inference-down: ## Stop inference services (including specialist profiles)
	$(COMPOSE_INF) --profile specialist-vllm --profile specialist-llamacpp down

knowledge-up: ## Start Postgres, Qdrant, Neo4j, GROBID, Prometheus, Grafana, and Thor exporter
	$(COMPOSE_KNOW) up -d

knowledge-down: ## Stop knowledge and monitoring services
	$(COMPOSE_KNOW) down

openhands-up: ## Start isolated OpenHands coding agent server
	$(COMPOSE_OH) up -d

openhands-down: ## Stop OpenHands server
	$(COMPOSE_OH) down

stack-up: init-dirs knowledge-up inference-up ## Start full knowledge + inference stack

stack-down: inference-down knowledge-down openhands-down ## Stop all Docker Compose stacks

router: ## Run the thor-research-lab OpenAI-compatible Model Router on :$(ROUTER_PORT)
	uv run thor-lab router --port $(ROUTER_PORT)

daemon: ## Run the autonomous research daemon
	uv run thor-lab daemon

web: ## Run the research lab web UI on :$(WEB_PORT)
	uv run thor-lab web --port $(WEB_PORT)

bench: ## Run inference latency, tool-calling, and domain benchmark suite
	uv run python benchmarks/run_bench.py \
		--endpoint http://127.0.0.1:$(ROUTER_PORT)/v1 \
		--model lab/principal \
		--out "$(THOR_DATA_DIR)/benchmarks/bench_$$(date +%Y%m%d_%H%M%S)"

test: ## Run pytest suite
	uv run pytest

security-audit: ## Run full supply-chain, secret-hygiene, Compose, and SBOM security audit
	./scripts/security_audit.sh

power-maxn: ## Set Jetson AGX Thor to MAXN (mode 0) and lock clocks
	sudo nvpmodel -m 0
	sudo jetson_clocks
	nvpmodel -q

power-120w: ## Set Jetson AGX Thor to 120W power mode (mode 1)
	sudo nvpmodel -m 1
	nvpmodel -q

trt-edgellm-build: ## Build/install TensorRT Edge-LLM for JP 7.1 (override TRT_MODE=--source)
	./infra/trt-edgellm/build_thor_jp71.sh $(TRT_MODE)
