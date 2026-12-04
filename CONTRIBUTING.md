# Contributing

CompressAI-Extend is maintained by `faymek`. Open a pull request for a fix, or an
issue to discuss a new feature or model integration.

Use Python 3.12 and UV. The Python import and distribution name remain
`compressai`, preserving compatibility with upstream model code.

## Coding style

We try to follow PEP 8 recommendations. Automatic formatting is performed via
[ruff](https://docs.astral.sh/ruff/).

## Testing

Tests and their existing resources are kept in Git, outside the source archive
and wheel. Run development tests from a Git checkout:

```sh
uv sync --locked --no-default-groups --group eval --group test
uv run --no-sync pytest -m "not slow" --cov=compressai
uv run --no-sync coverage report
```

Model-specific tests may need their optional runtime group, weights and CUDA.
See the model card and [test coverage](docs/model-test-coverage.md) for their scope.

## CPU development environment

For development without CUDA extensions:

```sh
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python -e '.[test]' pyyaml bd-metric
```

Use `uv run --no-project --python .venv-cpu/bin/python python -m pytest` to run
tests in that environment. Model-specific CUDA requirements are listed in the
[runtime guide](docs/lic-runtime-environments.md).

## Documentation

See the [documentation index](docs/Readme.md) for guides and API documentation.

## License

By contributing to CompressAI, you agree that your contributions will be
licensed under the same license as described in the LICENSE file at the root of
this repository.
## Extend integrations

The upstream contribution notice above applies to code you are entitled to
license. For third-party ports, retain the original attribution and terms;
do not relicense them under the root license. Submit the pinned source revision,
file mapping, original LICENSE/NOTICE and separate checkpoint terms. See
[third-party review](docs/third-party-notices.md). An unresolved component can be
studied privately without being cleared for the public release subset.
