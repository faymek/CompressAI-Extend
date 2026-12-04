# Contributing

If you want to contribute bug-fixes please directly file a pull-request. If you
plan to introduce new features or extend CompressAI, please first open an issue
to start a public discussion or contact us directly.

## Coding style

We try to follow PEP 8 recommendations. Automatic formatting is performed via
[ruff](https://docs.astral.sh/ruff/).

## Testing

Use Python 3.12 and UV from the checkout root:

```sh
uv sync --locked --no-default-groups --group eval --group test
uv run --no-sync pytest -m "not slow" --cov=compressai
uv run --no-sync coverage report
```

Model-specific tests may need their optional runtime group, weights and CUDA.
See the model card and `docs/model-test-coverage.md` for their scope.

## Documentation

See `docs/Readme.md` for more information.

## Licence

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
