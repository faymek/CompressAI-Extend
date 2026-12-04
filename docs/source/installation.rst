Installation
============

CompressAI-Extend requires Python 3.12 and a C++17 compiler. Install it from
its compatible source checkout or source distribution. The Python package
name remains ``compressai``.

Install with UV
---------------

From the source directory:

.. code-block:: bash

   uv sync --locked --no-default-groups --group eval
   uv run --no-sync python -c "import compressai; print(compressai.__version__)"

This uses the locked CUDA 12.8 PyTorch build. Models with additional runtime
requirements select their dependency group, for example LALIC:

.. code-block:: bash

   uv sync --locked --no-default-groups --group eval --group lic-lalic

A matching CUDA toolkit is needed for model-specific compiled operators.
See ``docs/lic-runtime-environments.md`` and the selected model card.

CPU environment
---------------

For a separate CPU environment, install the CPU PyTorch build explicitly:

.. code-block:: bash

   uv venv --python 3.12 .venv-cpu
   uv pip install --python .venv-cpu/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
   uv pip install --python .venv-cpu/bin/python -e '.[test]' pyyaml bd-metric

This environment supports core tests; it does not provide the CUDA backends
required by every model.

Build distributions
-------------------

.. code-block:: bash

   uv build

Both the source archive and wheel are written to ``dist/``. The source archive
includes the dependency lock and preserves its source revision when rebuilt
outside a Git checkout.
