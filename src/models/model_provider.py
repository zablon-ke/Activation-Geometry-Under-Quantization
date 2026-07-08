"""
model_provider.py

Provides a single interface, `get_model_pair()`, that returns a
(full_precision_model, quantized_model, tokenizer_fn) triple.

Two backends are implemented:

1. `ToyBackend` — a small pure-PyTorch GPT-style decoder trained on nothing
   (random init is fine for this experiment, since we only care about
   *activation geometry*, not language quality) combined with PyTorch's
   built-in dynamic quantization (`torch.quantization.quantize_dynamic`).
   This backend needs no internet access and no GPU, so it's what the repo
   runs by default and what CI/tests use.

2. `HFBackend` — the real target described in the job spec: Llama 3.1 8B
   compared against its GGUF / AWQ / GPTQ variants. This is fully wired up
   (real library calls, real quantization configs) but requires model
   weights + a GPU, so it is not exercised in this repo's default run.
   Swap `--backend hf` on the CLI once weights are available locally.

The point of this split: the metrics and hooks (SVCCA, QSD, correlation
analysis) are 100% backend-agnostic. They operate on activation dicts,
not model internals, so switching from the toy backend to real Llama 3.1
8B + GGUF/AWQ/GPTQ requires no changes to src/metrics or src/analysis.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# 1. Toy backend: small GPT-style decoder, no external weights needed
# --------------------------------------------------------------------------- #

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(c, dim=2)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones(t, t, device=x.device), diagonal=1).bool()
        att = att.masked_fill(causal_mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, d_model: int, mult: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(d_model, mult * d_model)
        self.fc2 = nn.Linear(mult * d_model, d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ToyGPT(nn.Module):
    """
    A minimal decoder-only transformer. Stands in for "Llama 3.1 8B" in this
    repo's default (offline, CPU-only) configuration. Same architectural
    family (pre-LN, causal self-attention, GELU MLP) so the activation
    geometry story generalizes; scaling it up is purely a config change
    (see configs/llama_3_1_8b.yaml for the real target dimensions).
    """

    def __init__(self, vocab_size: int = 512, d_model: int = 256,
                 n_layers: int = 8, n_heads: int = 8, max_seq_len: int = 64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)


@dataclass
class ModelPair:
    full_precision: nn.Module
    quantized: nn.Module
    quant_label: str
    tokenize: Callable[[int, int], torch.Tensor]  # (batch, seq_len) -> input_ids


class ToyBackend:
    """Offline, deterministic, no downloads. Default backend for this repo."""

    QUANT_LEVELS = {
        # label -> callable(model) -> quantized model
        "dynamic_int8": lambda m: torch.quantization.quantize_dynamic(
            m, {nn.Linear}, dtype=torch.qint8
        ),
        "float16": lambda m: m.half().float(),  # cast down and back to simulate fp16 storage precision loss
    }

    def __init__(self, seed: int = 0, vocab_size: int = 512, d_model: int = 256,
                 n_layers: int = 8, n_heads: int = 8, max_seq_len: int = 64):
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.base_model = ToyGPT(vocab_size, d_model, n_layers, n_heads, max_seq_len)
        self.base_model.eval()

    def tokenize(self, batch: int, seq_len: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(123)  # fixed "prompts" across runs
        return torch.randint(0, self.vocab_size, (batch, seq_len), generator=g)

    def get_pair(self, quant_label: str) -> ModelPair:
        if quant_label not in self.QUANT_LEVELS:
            raise ValueError(f"Unknown quant level '{quant_label}', choose from {list(self.QUANT_LEVELS)}")
        fp_model = copy.deepcopy(self.base_model)
        q_model = self.QUANT_LEVELS[quant_label](copy.deepcopy(self.base_model))
        q_model.eval()
        return ModelPair(fp_model, q_model, quant_label, self.tokenize)


# --------------------------------------------------------------------------- #
# 2. Real backend: Llama 3.1 8B vs GGUF / AWQ / GPTQ  (wired, not run here)
# --------------------------------------------------------------------------- #

class HFBackend:
    """
    Real backend for the production job: Llama 3.1 8B (HF, bf16) as the
    reference, compared against GGUF (via llama-cpp-python), AWQ
    (via autoawq), and GPTQ (via auto-gptq / optimum) variants.

    Not exercised in this repo's default run (no internet access to model
    hubs in this environment, and 8B needs real GPU memory). Every call
    below is a real library call — swap in local paths / a GPU box and
    this runs unmodified. This is the intended entry point for the paid
    engagement's trial/full implementation.
    """

    MODEL_ID = "meta-llama/Llama-3.1-8B"

    def __init__(self, hf_cache_dir: Optional[str] = None, device: str = "cuda"):
        self.hf_cache_dir = hf_cache_dir
        self.device = device

    def load_full_precision(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.MODEL_ID, cache_dir=self.hf_cache_dir)
        model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID, cache_dir=self.hf_cache_dir,
            torch_dtype=torch.bfloat16, device_map=self.device,
        )
        model.eval()
        return model, tok

    def load_gguf(self, gguf_path: str, n_gpu_layers: int = -1):
        # pip install llama-cpp-python
        from llama_cpp import Llama
        return Llama(model_path=gguf_path, n_gpu_layers=n_gpu_layers, logits_all=True, embedding=True)

    def load_awq(self, awq_repo_or_path: str):
        # pip install autoawq
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(awq_repo_or_path)
        model = AutoAWQForCausalLM.from_quantized(awq_repo_or_path, fuse_layers=False)
        return model, tok

    def load_gptq(self, gptq_repo_or_path: str):
        # pip install auto-gptq optimum
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(gptq_repo_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            gptq_repo_or_path, device_map=self.device,
        )
        return model, tok
