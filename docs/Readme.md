# Documentation

## Using models

- [Load and evaluate pretrained models](getting-started-extend.md)
- [Model runtime dependencies](lic-runtime-environments.md)
- [Model coverage, weights and licenses](model-test-coverage.md)
- [Measured parameter counts](model-parameters.md)
- [Evaluation results and reproduction evidence](reproduction-results.md)

## Development and release

- [Contributing and CPU setup](../CONTRIBUTING.md)
- [Checkpoint and reproduction tools](../tools/README.md)
- [Weight layout and model-card format](weight-release-layout.md)
- [Published-weight evaluation workflow](public-release-workflow.md)
- [Current release status](public-release-acceptance.md)
- [Third-party notices](third-party-notices.md)

## Build the API documentation

From the repository root:

```sh
uv sync --locked --no-default-groups --group doc
uv run --no-sync make docs
```

Open `docs/_build/html/index.html` to preview the generated documentation.
