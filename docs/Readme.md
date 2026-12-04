# Building the documentation

From the repository root, install the documentation environment:

```sh
uv sync --locked --no-default-groups --group doc
uv run --no-sync make docs
```

Open `docs/_build/html/index.html` to preview the generated documentation.
Dependencies are declared in `pyproject.toml` and resolved in `uv.lock`.
