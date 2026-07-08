"""
correlation.py

Ties the geometric metrics (SVCCA, QSD) to a downstream degradation proxy
and computes statistical correlation, exactly as the job spec asks for:
"performing statistical correlation analysis against downstream model
degradation."

Downstream degradation proxy: KL divergence between the full-precision
model's next-token distribution and the quantized model's next-token
distribution, averaged over the same evaluation prompts used for the
activation capture. This is a standard, task-agnostic stand-in for "how
much did quantization break the model's behavior" (it doesn't require
labeled downstream benchmarks, which suits the offline toy backend; in the
HF backend this would be perplexity delta / benchmark accuracy delta
instead — see src/models/model_provider.HFBackend docstring).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats


@dataclass
class CorrelationResult:
    pearson_r: float
    pearson_p: float
    spearman_r: float
    spearman_p: float
    n_points: int


def kl_degradation(logits_full: torch.Tensor, logits_quant: torch.Tensor) -> float:
    """
    Mean KL(P_full || P_quant) over the batch/seq positions, using the
    final-layer logits. Standard degradation proxy for quantization studies.
    """
    log_p = F.log_softmax(logits_full.float(), dim=-1)
    log_q = F.log_softmax(logits_quant.float(), dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)  # (batch, seq)
    return float(kl.mean().item())


def correlate_metric_vs_degradation(
    metric_values: List[float], degradation_values: List[float]
) -> CorrelationResult:
    """
    Correlates a geometric metric (e.g. per-config QSD or SVCCA score)
    against downstream degradation (e.g. per-config KL divergence / perplexity
    delta) across multiple quantization configurations or layers.

    Both Pearson (linear) and Spearman (monotonic, rank-based) correlation
    are reported: Pearson assumes a roughly linear relationship, Spearman is
    more robust if the relationship is monotonic but non-linear, which is
    common when comparing a bounded geometric score against an unbounded
    divergence.
    """
    x = np.asarray(metric_values, dtype=float)
    y = np.asarray(degradation_values, dtype=float)
    if len(x) < 3:
        raise ValueError("Need at least 3 (metric, degradation) points for a meaningful correlation.")

    pear_r, pear_p = stats.pearsonr(x, y)
    spear_r, spear_p = stats.spearmanr(x, y)

    return CorrelationResult(
        pearson_r=float(pear_r),
        pearson_p=float(pear_p),
        spearman_r=float(spear_r),
        spearman_p=float(spear_p),
        n_points=len(x),
    )
