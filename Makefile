.DEFAULT_GOAL := help

src_dirs := compressai tests examples docs tools

.PHONY: help
help: ## Show this message
	@echo "Usage: make COMMAND\n\nCommands:"
	@grep '\s##\s' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' | cat


# Check style and linting
.PHONY: check-ruff-format check-ruff-organize-imports check-ruff-lint static-analysis

check-ruff-format: ## Run ruff format checks
	@echo "--> Running ruff format checks"
	@ruff format --check $(src_dirs)

check-ruff-organize-imports: ## Run ruff organize imports checks
	@echo "--> Running ruff organize imports checks"
	@ruff check --ignore ALL --select I $(src_dirs)

check-ruff-lint: ## Run ruff lint checks
	@echo "--> Running ruff lint checks"
	@ruff check $(src_dirs)

static-analysis: check-ruff-format check-ruff-organize-imports check-ruff-lint ## Run all static checks


# Apply styling
.PHONY: style

style: ## Apply style formating
	@echo "--> Running ruff format"
	@ruff format $(src_dirs)
	@echo "--> Running ruff check --ignore ALL --select I"
	@ruff check --ignore ALL --select I $(src_dirs)


# Run tests
.PHONY: tests coverage

tests:  ## Run tests
	@echo "--> Running Python tests"
	@pytest -x -m "not slow" --cov compressai --cov-append --cov-report= ./tests/

coverage: ## Run coverage
	@echo "--> Running Python coverage"
	@coverage report
	@coverage html


# Build docs
.PHONY: docs

docs: ## Build docs
	@echo "--> Building docs"
	@cd docs && SPHINXOPTS="-W" make html
