TEST_FILTER ?= .
# Make it simpler to change args during `uv run` calls.
UV_RUN ?= uv run

venv: ## Make a virtualenv
	uv venv

install: ## Install only production dependencies
	uv pip install --editable .[all]

install-dev: ## Install production with development dependencies
	uv pip install --editable .[all,dev]

docs-build: ## Build the static docs ./site directory
	$(UV_RUN) mkdocs build

docs-serve: ## Serve the documentation dev site
	$(UV_RUN) mkdocs serve

test: ## Run tests via pytest, optionally filtering (Ex.: `make test TEST_FILTER=map-xids`)
	$(UV_RUN) pytest -k '$(TEST_FILTER)'

test-nb: install ## Test all notebooks, optionally specifying file (Ex: `make test-nb NB_FILTER=map-xids`)
	$(UV_RUN) pytest -p no:cov --nbmake docs/notebooks/*$(NB_FILTER)*.ipynb

test-cov: ## Run tests via pytest (with coverage report)
	$(UV_RUN) pytest --cov=reddwarf --cov-report term-missing:skip-covered

cov-report-html: ## Build and open html coverage report
	$(UV_RUN) pytest --cov=reddwarf --cov-report html
	open htmlcov/index.html

test-debug: ## Run tests via pytest, optionally filtering (with verbose debugging)
	# Make sure stdout is rendered to screen.
	# Show full diffs on failure.
	$(UV_RUN) pytest --capture=no -vv -k '$(TEST_FILTER)'

test-record: ## Re-record HTTP cassettes for network tests from live Polis
	rm -f tests/cassettes/polis_api.yaml
	$(UV_RUN) pytest -m vcr --record-mode=new_episodes

test-live: ## Run network tests against live Polis instead of cassettes
	$(UV_RUN) pytest -m vcr --disable-recording --record-mode=all

REAL_DATA_DIR ?= .cache/real-data
REAL_DATA_SNAPSHOT := $(abspath $(REAL_DATA_DIR))/real-data-snapshot
REAL_DATA_URL ?= https://github.com/polis-community/red-dwarf/releases/download/real-data-snapshot/real-data-snapshot.tar.gz

test-real-data: ## Run checks against real Polis conversations, fetching the snapshot if missing
	@test -d $(REAL_DATA_SNAPSHOT) || $(MAKE) test-real-data-fetch
	REDDWARF_REAL_DATA_DIR=$(REAL_DATA_SNAPSHOT) $(UV_RUN) pytest -m real_data tests/real_data

test-real-data-fetch: ## Download the latest real-data snapshot of Polis conversations (see tests/real_data/)
	rm -rf $(REAL_DATA_SNAPSHOT) && mkdir -p $(REAL_DATA_DIR)
	curl -fsSL $(REAL_DATA_URL) | tar -xz -C $(REAL_DATA_DIR)

test-real-data-fixture: ## Refresh tests/fixtures/polis-clojure-cold-clustering/ from the real-data snapshot
	@test -d $(REAL_DATA_SNAPSHOT) || $(MAKE) test-real-data-fetch
	$(UV_RUN) python -m tests.real_data.snapshot fixture $(REAL_DATA_SNAPSHOT)

test-real-data-report: ## Print how closely Red-Dwarf's groups match Polis' on the real-data snapshot
	@$(UV_RUN) python -m tests.real_data.snapshot report $(REAL_DATA_SNAPSHOT)

test-real-data-save: ## Build the real-data snapshot from live Polis (needs Java and the Clojure CLI)
	rm -rf $(REAL_DATA_SNAPSHOT)
	$(UV_RUN) python -m tests.real_data.snapshot download $(REAL_DATA_SNAPSHOT)
	$(UV_RUN) python -m tests.real_data.snapshot project $(REAL_DATA_SNAPSHOT)
	cd tests/real_data/clojure && clojure -M run_polis_clusters.clj \
		$(REAL_DATA_SNAPSHOT)/projections.json $(REAL_DATA_SNAPSHOT)/clojure-output.json
	$(UV_RUN) python -m tests.real_data.snapshot manifest $(REAL_DATA_SNAPSHOT)
	tar -czf $(REAL_DATA_DIR)/real-data-snapshot.tar.gz -C $(REAL_DATA_DIR) real-data-snapshot

test-cram: ## Run cram snapshot tests
	$(UV_RUN) cram tests/cram/*.t

test-cram-update: ## Update cram snapshot tests (interactive)
	$(UV_RUN) cram -i tests/cram/*.t

lint: ## Check linting and formatting via ruff
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .

typecheck: ## Type-check the reddwarf package and tests via ty
	$(UV_RUN) ty check

format: ## Auto-fix lint issues and format code via ruff
	$(UV_RUN) ruff check --fix .
	$(UV_RUN) ruff format .

test-all: test test-nb test-cram docs-build ## Run unit, notebook, and cram tests

check: lint typecheck test test-cram ## Run lint, type checks, unit and cram tests (run before finishing work)

# Small hint to remove gitignore'd python version file, which can confuse usage of uv.
clean:
	rm .python-version

clear-test-cache: ## Cleak the SQLite database of cached HTTP requests
	rm -f test_cache.sqlite

download: install ## Download Polis data into fixtures dir (Ex: `make download CONVO_ID=7vampckwrh DIR=example`)
	$(UV_RUN) scripts/download_sample_data.py $(CONVO_ID) $(DIR)

release: ## Print no-op documentation to guide the release process
	$(UV_RUN) scripts/release.py

build: ## Build a wheel for upload to PyPI
	rm -rf dist/
	uv build

# These make tasks allow the default help text to work properly.
%:
	@true

.PHONY: help

help:
	@echo 'Usage: make <command>'
	@echo
	@echo 'where <command> is one of the following:'
	@echo
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-24s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
