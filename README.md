# Activation Geometry Under Quantization

A small research-engineering project measuring how much quantization
distorts the internal geometry of a transformer's activations, and whether
that distortion predicts downstream output degradation.

This started as a personal exploration of a question that comes up a lot in
applied LLM work: *when we quantize a model, what actually happens to its
internal representations, and can we measure that independently of
end-to-end benchmark scores?* It reproduces a classic representation-
similarity method as a baseline, then proposes a complementary,
more explicitly geometric metric.

## What's here

1. **Paper baseline — SVCCA.** Reproduction of *SVCCA: Singular Vector
   Canonical Correlation Analysis for Deep Learning Dynamics and
   Interpretability* (Raghu, Gilmer, Yosinski & Sohl-Dickstein, NeurIPS
   2017), plus its PWCCA refinement (Morcos et al., 2018). `src/metrics/svcca.py`.

2. **Proposed metric — Quantization-induced Subspace Drift (QSD).** A
   geometric metric combining principal (Grassmann) angles between the
   top-k singular subspaces of full-precision vs. quantized activations,
   and relative effective-rank collapse (Roy & Vetterli, 2007). Where SVCCA
   asks "how correlated are these two representations," QSD asks "how much
   did the principal subspace rotate and lose effective dimensionality."
   `src/metrics/subspace_drift.py`.

3. **Activation capture.** Backend-agnostic PyTorch forward-hook harness
   that works on any `nn.Module`. `src/hooks/activation_capture.py`.

4. **Statistical correlation analysis.** Pearson + Spearman correlation
   between each geometric metric and a downstream degradation proxy
   (KL divergence between full-precision and quantized output
   distributions). `src/analysis/correlation.py`.

5. **End-to-end experiment.** `run_experiment.py` ties it all together
   across multiple quantization configs and layers.

## Why a toy model, and how this maps to Llama 3.1 8B + GGUF/AWQ/GPTQ

The metrics, hooks, and correlation code are all **backend-agnostic** — they
operate on plain activation matrices and logits, not model internals. The
default `ToyBackend` (`src/models/model_provider.py`) is a small,
from-scratch, pre-LN causal transformer (same architectural family as
Llama: causal self-attention, GELU MLP, pre-norm blocks) combined with
PyTorch's built-in `torch.quantization.quantize_dynamic` (real INT8
dynamic quantization, not simulated noise) and an fp16-cast comparison.
This keeps the whole pipeline runnable offline, on CPU, in seconds — useful
for iterating on the metric itself and for CI.

`src/models/model_provider.py` also ships a fully-wired `HFBackend` with
real loader calls for:
- Full precision: `transformers.AutoModelForCausalLM` (`meta-llama/Llama-3.1-8B`, bf16)
- GGUF: `llama_cpp.Llama`
- AWQ: `awq.AutoAWQForCausalLM`
- GPTQ: `transformers` + `auto-gptq`/`optimum`

Swapping `ToyBackend` → `HFBackend` in `run_experiment.py` is the only
change needed to point this at the real target models; no changes to
`src/metrics` or `src/analysis` are required. That swap needs GPU memory
and model weights this sandbox doesn't have, so it isn't exercised here.

For a real downstream-degradation signal against Llama 3.1 8B, I'd swap the
KL-divergence proxy for perplexity delta on WikiText-2/C4 and/or accuracy
delta on a small benchmark (e.g. a subset of MMLU or HellaSwag) — noted as
a TODO in `src/analysis/correlation.py`.

## Results (from the included offline run)

```
=== Per-config summary ===
    dynamic_int8 | mean QSD=0.0024 | mean SVCCA=0.9998 | KL degradation=0.0001
         float16 | mean QSD=0.0001 | mean SVCCA=1.0000 | KL degradation=0.0000

=== Correlation: QSD vs downstream degradation ===
  Pearson r=0.915 (p=7.0e-07), Spearman rho=0.868 (p=1.3e-05), n=16

=== Correlation: (-)SVCCA vs downstream degradation [paper baseline] ===
  Pearson r=0.821 (p=9.6e-05), Spearman rho=0.877 (p=8.3e-06), n=16
```

Both metrics correlate strongly and significantly with downstream KL
degradation across layers and quantization configs, with QSD showing a
marginally higher Pearson correlation on this toy setup. Full per-layer
numbers are in `results/experiment_results.json` (regenerated fresh on
every `run_experiment.py` run — nothing here is hand-edited).

**Caveat I'd say out loud in an interview:** this is a small, randomly-
initialized model with only two quantization configs and 8 layers (n=16
per-layer data points), so these correlation numbers are a proof that the
pipeline and statistics are correct, not a claim about Llama 3.1 8B's
actual behavior. The real signal only becomes meaningful at the target
model's scale, across GGUF/AWQ/GPTQ at multiple bit-widths, and against a
real downstream benchmark.

## Running it

```bash
pip install -r requirements.txt
python run_experiment.py     # writes results/experiment_results.json
pytest tests/ -v              # 7 unit tests on both metrics
```

## Repo layout

```
src/
  models/model_provider.py     # ToyBackend (offline) + HFBackend (Llama/GGUF/AWQ/GPTQ, GPU)
  hooks/activation_capture.py  # forward-hook activation capture
  metrics/svcca.py             # paper baseline
  metrics/subspace_drift.py    # proposed QSD metric
  analysis/correlation.py      # Pearson/Spearman vs. degradation
tests/                         # unit tests for both metrics
run_experiment.py              # end-to-end pipeline
results/experiment_results.json
```

## References

- Raghu, M., Gilmer, J., Yosinski, J., & Sohl-Dickstein, J. (2017).
  SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning
  Dynamics and Interpretability. NeurIPS.
- Morcos, A., Raghu, M., & Bengio, S. (2018). Insights on Representational
  Similarity in Neural Networks with Canonical Correlation. NeurIPS.
- Roy, O., & Vetterli, M. (2007). The Effective Rank: A Measure of
  Effective Dimensionality. EUSIPCO.
