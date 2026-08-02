# UV_PROJECT_ENVIRONMENT must point off the Google Drive-synced repo path
# (see CLAUDE.md "Structural issues"). Derived from %LOCALAPPDATA% rather
# than hardcoded, so it resolves under any Windows account. Uses Make's
# built-in $(subst) instead of `cygpath` — cygpath isn't guaranteed to be on
# PATH (e.g. plain GNU Make for Windows, no Git\usr\bin) — override on the
# command line if your venv lives elsewhere:
#   make sync UV_PROJECT_ENVIRONMENT=C:/path/to/venv
UV_PROJECT_ENVIRONMENT ?= $(subst \,/,$(LOCALAPPDATA))/uv-venvs/bhop-env
export UV_PROJECT_ENVIRONMENT

RUN := uv run python

.PHONY: help sync test \
        check-demo-synthetic check-env-fake \
        check-memory check-input-yaw check-input-jump check-input-strafe check-input-all \
        check-demo check-env check-offline check-live \
        log-track-points \
        bc ppo run run-loop \
        clean

help:
	@echo "bhop_env make targets"
	@echo ""
	@echo "  setup"
	@echo "    make sync                   uv sync (venv: $(UV_PROJECT_ENVIRONMENT))"
	@echo ""
	@echo "  offline validation (no game required)"
	@echo "    make test                   run tests/ (pytest — automatable checks only)"
	@echo "    make check-demo-synthetic   demo -> Trajectory pipeline (tools/, manual output)"
	@echo "    make check-env-fake         env reset/step logic against FakeReader (tools/, manual output)"
	@echo "    make check-offline          both of the above"
	@echo ""
	@echo "  live validation (game must be running + focused, fastrun map loaded)"
	@echo "    make check-memory           validate read offsets (Ctrl-C for summary)"
	@echo "    make check-input-yaw        validate yaw injection (automatic)"
	@echo "    make check-input-jump       validate jump injection (guided)"
	@echo "    make check-input-strafe     validate strafe injection (guided)"
	@echo "    make check-input-all        run all check-input subcommands"
	@echo "    make check-demo DEMO=path   validate a real demo (default: first match of"
	@echo "                                config.py's DEMO_GLOB)"
	@echo "    make check-env              end-to-end live env smoke test"
	@echo "    make check-live             check-memory + check-input-all + check-env"
	@echo "    make log-track-points       capture TRACK_START/TRACK_FINISH on keypress"
	@echo ""
	@echo "  training pipeline (bc -> ppo -> run)"
	@echo "    make bc                     behavior-clone from demos into a policy"
	@echo "    make ppo                    continue with PPO from the BC-pretrained policy"
	@echo "    make run                    run one attempt with the trained policy"
	@echo "    make run-loop               run attempts back-to-back until Ctrl-C"
	@echo ""
	@echo "  make clean                    remove __pycache__ dirs"

sync:
	uv sync

test:
	uv run pytest

# --- offline validation --------------------------------------------------

check-demo-synthetic:
	$(RUN) tools/check_demo.py --synthetic

check-env-fake:
	$(RUN) tools/check_env.py --fake

check-offline: test check-demo-synthetic check-env-fake

# --- live validation ------------------------------------------------------

check-memory:
	$(RUN) tools/check_memory.py

check-input-yaw:
	$(RUN) tools/check_input.py yaw

check-input-jump:
	$(RUN) tools/check_input.py jump

check-input-strafe:
	$(RUN) tools/check_input.py strafe

check-input-all:
	$(RUN) tools/check_input.py all

DEMO ?=
check-demo:
	@demo="$(DEMO)"; \
	if [ -z "$$demo" ]; then \
		demo=$$($(RUN) -c "import glob; from bhop_env.config import DEMO_GLOB; m = glob.glob(DEMO_GLOB); print(m[0] if m else '')"); \
	fi; \
	if [ -z "$$demo" ]; then \
		echo "No demo found matching config.py's DEMO_GLOB. Pass DEMO=path/to.dem"; \
		exit 1; \
	fi; \
	$(RUN) tools/check_demo.py "$$demo"

check-env:
	$(RUN) tools/check_env.py

check-live: check-memory check-input-all check-env

log-track-points:
	$(RUN) tools/log_track_points.py

# --- training pipeline (bhop-train console script, pyproject.toml [project.scripts]) ---

bc:
	uv run bhop-train bc

ppo:
	uv run bhop-train ppo

run:
	uv run bhop-train run

run-loop:
	uv run bhop-train run --loop

# --- misc -------------------------------------------------------------------

clean:
	find . -type d -name __pycache__ -not -path "./.git/*" -exec rm -rf {} +
