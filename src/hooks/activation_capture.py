"""
activation_capture.py

Backend-agnostic activation capture via PyTorch forward hooks. Works on any
nn.Module (toy model here, Llama 3.1 8B / GPTQ-dequantized modules in
production) as long as it exposes named sub-modules to hook onto.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn


class ActivationCapture:
    """
    Registers forward hooks on every module whose name matches `layer_filter`
    and stores the (flattened) output activations, keyed by layer name.

    Usage:
        cap = ActivationCapture(model, layer_filter=lambda n, m: isinstance(m, Block))
        with cap:
            model(input_ids)
        acts = cap.activations   # Dict[str, Tensor] of shape (batch*seq, hidden)
    """

    def __init__(self, model: nn.Module, layer_filter=None):
        self.model = model
        self.layer_filter = layer_filter or (lambda name, module: True)
        self.activations: Dict[str, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(out):
                return
            # Flatten (batch, seq, hidden) -> (batch*seq, hidden) so every
            # layer's activations live in a common 2D "points-in-space" form,
            # which is exactly what SVD-based metrics (SVCCA, QSD) expect.
            flat = out.detach().reshape(-1, out.shape[-1]).float()
            self.activations[name] = flat
        return hook

    def __enter__(self):
        for name, module in self.model.named_modules():
            if name == "":
                continue
            if self.layer_filter(name, module):
                self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []

    def leaf_block_filter(self, block_type):
        """Convenience filter: only hook top-level transformer blocks."""
        return lambda name, module: isinstance(module, block_type) and "." not in name
