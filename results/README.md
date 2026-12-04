# Evaluation outputs

The evaluators write detailed image-level JSON records to this directory. New
records are local artifacts and are ignored by Git. Existing tracked benchmark
records are retained as historical evidence.

Run a model card to produce a result:

```sh
uv run --no-sync python -m compressai.evaluation.batch \
  conf/plan/lalic-mse.yaml --labels mse-l0018 --datasets Kodak --mode both \
  --result results/lalic-kodak.json
```

Model cards and [reproduction results](../docs/reproduction-results.md) record
measured coverage, aggregate results and reference boundaries. For archived full
records, compare the file SHA-256 with the value recorded in the corresponding
model card. The evaluator output includes the code revision and weight provenance.
