"""
run_experiment.py

End-to-end experiment: for each quantization config,
  1. Build (full_precision_model, quantized_model) pair.
  2. Capture per-layer activations on a fixed batch of inputs from both.
  3. Compute SVCCA (paper baseline) and QSD (this repo's proposed metric)
     per layer.
  4. Compute downstream degradation (KL divergence of output distributions).
  5. Aggregate across layers/configs and run statistical correlation
     between the geometric metrics and the degradation proxy.

Run:
    python run_experiment.py

Swap to the real target models (Llama 3.1 8B vs GGUF/AWQ/GPTQ) by using
`src.models.model_provider.HFBackend` in place of `ToyBackend` below — no
other code in this file needs to change, since hooks/metrics/analysis are
backend-agnostic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.models.model_provider import ToyBackend, ModelPair, Block
from src.hooks.activation_capture import ActivationCapture
from src.metrics.svcca import svcca
from src.metrics.subspace_drift import quantization_subspace_drift
from src.analysis.correlation import kl_degradation, correlate_metric_vs_degradation


def run(seed: int = 0, batch: int = 32, seq_len: int = 48, n_layers: int = 8):
    backend = ToyBackend(seed=seed, n_layers=n_layers)
    input_ids = backend.tokenize(batch, seq_len)

    per_layer_records = []  # one dict per (config, layer)
    per_config_records = []  # aggregated over layers, for the final correlation

    for quant_label in backend.QUANT_LEVELS:
        pair: ModelPair = backend.get_pair(quant_label)

        # --- capture activations from every transformer block ---
        cap_full = ActivationCapture(pair.full_precision, layer_filter=lambda n, m: isinstance(m, Block))
        cap_quant = ActivationCapture(pair.quantized, layer_filter=lambda n, m: isinstance(m, Block))

        with torch.no_grad(), cap_full:
            logits_full = pair.full_precision(input_ids)
        with torch.no_grad(), cap_quant:
            logits_quant = pair.quantized(input_ids)

        degradation = kl_degradation(logits_full, logits_quant)

        common_layers = sorted(set(cap_full.activations) & set(cap_quant.activations))
        layer_qsd, layer_svcca = [], []

        for layer_name in common_layers:
            ax = cap_full.activations[layer_name].numpy()
            ay = cap_quant.activations[layer_name].numpy()

            svcca_res = svcca(ax, ay)
            qsd_res = quantization_subspace_drift(ax, ay, k=10)

            layer_qsd.append(qsd_res.qsd_score)
            layer_svcca.append(svcca_res.mean_cca_corr)

            per_layer_records.append({
                "quant_config": quant_label,
                "layer": layer_name,
                "svcca_mean_corr": svcca_res.mean_cca_corr,
                "pwcca_score": svcca_res.pwcca_score,
                "qsd_score": qsd_res.qsd_score,
                "mean_principal_angle_deg": qsd_res.mean_principal_angle_deg,
                "relative_effective_rank_drop": qsd_res.relative_effective_rank_drop,
            })

        per_config_records.append({
            "quant_config": quant_label,
            "mean_qsd": float(np.mean(layer_qsd)),
            "mean_svcca": float(np.mean(layer_svcca)),
            "kl_degradation": degradation,
        })

    # --- statistical correlation: geometric metric vs downstream degradation ---
    # (per-layer, pooled across configs, gives us enough points for a real test)
    qsd_vals = [r["qsd_score"] for r in per_layer_records]
    svcca_vals = [r["svcca_mean_corr"] for r in per_layer_records]
    # broadcast each config's scalar degradation onto its per-layer rows
    degradation_by_config = {r["quant_config"]: r["kl_degradation"] for r in per_config_records}
    degradation_vals = [degradation_by_config[r["quant_config"]] for r in per_layer_records]

    qsd_corr = correlate_metric_vs_degradation(qsd_vals, degradation_vals)
    svcca_corr = correlate_metric_vs_degradation([-v for v in svcca_vals], degradation_vals)
    # note: SVCCA similarity is expected to *decrease* as degradation increases,
    # so we negate it before correlating so both metrics point the same direction
    # (higher = more distortion) for an apples-to-apples correlation comparison.

    results = {
        "per_layer": per_layer_records,
        "per_config": per_config_records,
        "correlation_qsd_vs_kl_degradation": vars(qsd_corr),
        "correlation_neg_svcca_vs_kl_degradation": vars(svcca_corr),
    }

    out_path = Path("results/experiment_results.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    print(f"Wrote results to {out_path}")
    print("\n=== Per-config summary ===")
    for r in per_config_records:
        print(f"  {r['quant_config']:>14s} | mean QSD={r['mean_qsd']:.4f} "
              f"| mean SVCCA={r['mean_svcca']:.4f} | KL degradation={r['kl_degradation']:.4f}")

    print("\n=== Correlation: QSD vs downstream degradation ===")
    print(f"  Pearson r={qsd_corr.pearson_r:.3f} (p={qsd_corr.pearson_p:.4g}), "
          f"Spearman rho={qsd_corr.spearman_r:.3f} (p={qsd_corr.spearman_p:.4g}), n={qsd_corr.n_points}")

    print("\n=== Correlation: (-)SVCCA vs downstream degradation [paper baseline] ===")
    print(f"  Pearson r={svcca_corr.pearson_r:.3f} (p={svcca_corr.pearson_p:.4g}), "
          f"Spearman rho={svcca_corr.spearman_r:.3f} (p={svcca_corr.spearman_p:.4g}), n={svcca_corr.n_points}")

    return results


if __name__ == "__main__":
    run()
