# Evaluation results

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
model card. Evaluator output includes the code revision and weight provenance.

## Historical upstream benchmarks

The tracked image and video benchmarks come from upstream CompressAI. Its
evaluation and plotting entry points remain available:

- `compressai.utils.eval_model` evaluates upstream models.
- [run-benchmarks.sh](../examples/run-benchmarks.sh) runs reference-codec benchmarks.
- `compressai.utils.plot` plots R-D curves with Matplotlib or Plotly.

Historical CompressAI runtimes are per-image averages measured on an NVIDIA
Quadro RTX 8000 and 80 Intel Xeon Gold 5218R CPUs at 2.10 GHz. These timings
are separate from Extend model-card measurements and single-CPU reference-codec
timings.

Original upstream image-model PSNR and MS-SSIM used floating-point reconstructions.
The [8bit-decoded](image/8bit-decoded) results instead use reconstructions rescaled
to 8-bit pixels, matching the inputs. The upstream evaluator supports this 8-bit
metric protocol; Extend cards retain their own recorded rounding settings.
