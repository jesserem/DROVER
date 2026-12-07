# lang_encoder.py — Decoder-only LLMs + multimodal Gemma 4 + multi-layer fusion
#
# Memory-efficient norm_avg via forward hooks: each layer's output is
# layer-normalized and added to a running accumulator as it's computed, then
# released. The full (N+1, B, L, D) hidden_states tuple is never built. This
# is mathematically identical to the previous stack-then-mean implementation
# but uses ~N× less memory at peak.
#
# Layer fusion modes (set via `fusion=...` or auto-defaulted by architecture):
#   - "last":         out.last_hidden_state.
#   - "penultimate":  out.hidden_states[-2].
#   - "middle":       out.hidden_states[num_layers // 2].
#   - "norm_avg":     LayerNorm + mean over all transformer layers (streaming).
#
# Auto-default per architecture:
#   - T5, T5Gemma, ModernBERT/NeoBERT/EuroBERT, EmbeddingGemma -> "last"
#   - Decoder-only causal LMs (Gemma 2/3/4, LLaMA, Mistral, Qwen3 base) -> "norm_avg"
#   - Decoder-only embedding LMs (Qwen3-Embedding) -> "norm_avg"
#
# References:
#   Wang et al., "A Comprehensive Study of Decoder-Only LLMs for Text-to-Image
#     Generation", CVPR 2025 (arXiv 2506.08210).
#   Chen et al., "DiT-Air: Revisiting the Efficiency of Diffusion Model
#     Architecture Design", 2025 (arXiv 2503.10618).
#   Li et al., "Semantic Routing: Multi-Layer LLM Feature Weighting for Diffusion
#     Transformers", Feb 2026 (arXiv 2602.03510).

from __future__ import annotations
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    T5EncoderModel,
    FineGrainedFP8Config,
    Mistral3ForConditionalGeneration,
)


# ---------------------------------------------------------------------------
# Model-family detection
# ---------------------------------------------------------------------------

_CAUSAL_LM_TYPES = {
    "gemma", "gemma2", "gemma3", "gemma3n", "gemma3_text", "gemma4", "qwen3_5", "Qwen3"
    "llama", "mistral", "qwen2", "qwen3", "phi3", "phi4", "Ministral", "mistral3"
}

_LAST_LAYER_TYPES = {
    "t5", "t5gemma", "t5gemma2",
    "bert", "roberta", "deberta-v2", "xlm-roberta",
    "modernbert", "neobert", "eurobert",
}

_DECODER_EMBEDDING_TAGS = {"qwen3-embedding"}
_LAST_LAYER_NAME_TAGS = {"embeddinggemma"}

_VALID_FUSION = {"last", "penultimate", "middle", "norm_avg"}


def _normalize_name(name: str) -> str:
    return name.lower().replace("/", "-").replace("_", "-")


def _is_decoder_embedding(model_name: str) -> bool:
    n = _normalize_name(model_name)
    return any(tag in n for tag in _DECODER_EMBEDDING_TAGS)


def _is_causal_lm(model_name: str, config) -> bool:
    n = _normalize_name(model_name)
    if any(tag in n for tag in _LAST_LAYER_NAME_TAGS):
        return False
    if _is_decoder_embedding(model_name):
        return True

    model_type = getattr(config, "model_type", "").lower()
    # Encoder / encoder-decoder families short-circuit before we look at
    # architectures, since e.g. T5's arch is T5ForConditionalGeneration which
    # would otherwise be ambiguous.
    if model_type in _LAST_LAYER_TYPES:
        return False

    # HF's `architectures` list maps directly onto the AutoModel class. Any
    # class ending in ForCausalLM / LMHeadModel is decoder-only generative;
    # this is the strongest signal and works for novel models we haven't
    # explicitly listed in _CAUSAL_LM_TYPES.
    for arch in getattr(config, "architectures", None) or []:
        a = arch.lower()
        if a.endswith("forcausallm") or a.endswith("lmheadmodel"):
            return True

    if model_type in _CAUSAL_LM_TYPES:
        return True
    return getattr(config, "is_decoder", False)


def _is_fp8_quantized(config) -> bool:
    """Detect whether a HF config declares FP8 quantization (e.g. DeepSeek-V3
    style fine-grained FP8). When True the caller should pass
    FineGrainedFP8Config(dequantize=True) so weights are dequantized to bf16
    at load time instead of trying to run FP8 kernels."""
    qc = getattr(config, "quantization_config", None)
    if qc is None:
        return False
    if isinstance(qc, FineGrainedFP8Config):
        return True
    if isinstance(qc, dict):
        quant_method = qc.get("quant_method", "")
    else:
        quant_method = getattr(qc, "quant_method", "")
    tag = str(quant_method).lower().replace("_", "").replace("-", "")
    return tag in {"fp8", "finegrainedfp8"}


def _default_fusion(model_name: str, config) -> str:
    n = _normalize_name(model_name)
    if any(tag in n for tag in _LAST_LAYER_NAME_TAGS):
        return "last"
    model_type = getattr(config, "model_type", "").lower()
    if model_type in _LAST_LAYER_TYPES:
        return "last"
    if _is_causal_lm(model_name, config):
        return "norm_avg"
    return "last"


# ---------------------------------------------------------------------------
# Config + tokenizer utilities
# ---------------------------------------------------------------------------

def _infer_hidden_size(config) -> Optional[int]:
    dim = getattr(config, "hidden_size", getattr(config, "d_model", None))
    if dim is not None:
        return dim
    for sub_attr in ("text_config", "encoder_config", "decoder_config", "encoder", "decoder"):
        sub_cfg = getattr(config, sub_attr, None)
        if sub_cfg is None:
            continue
        if isinstance(sub_cfg, dict):
            dim = sub_cfg.get("hidden_size") or sub_cfg.get("d_model")
        else:
            dim = getattr(sub_cfg, "hidden_size", None) or getattr(sub_cfg, "d_model", None)
        if dim is not None:
            return dim
    return None


def get_text_dim(model_name: str) -> int:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    dim = _infer_hidden_size(config)
    if dim is None:
        raise ValueError(f"Could not infer hidden size for model {model_name}.")
    return dim


def _setup_tokenizer(tokenizer):
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    return tokenizer


def _is_mistral_model(model_name: str) -> bool:
    return _normalize_name(model_name).startswith("mistralai-")


def get_tokenizer(model_name: str):
    kwargs = {"use_fast": True, "trust_remote_code": True}
    # Mistral AI ships a broken default regex in newer tokenizers; the
    # fix_mistral_regex flag opts into the corrected pattern. Older
    # transformers versions don't know the kwarg, so fall back if rejected.
    if _is_mistral_model(model_name):
        try:
            print(f"Loading tokenizer for {model_name} with Mistral regex fix...")
            return _setup_tokenizer(
                AutoTokenizer.from_pretrained(model_name, fix_mistral_regex=True, **kwargs)
            )
        except TypeError:
            print("Warning: transformers version may be too old to fix Mistral tokenizer regex; proceeding without fix.")
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    return _setup_tokenizer(tokenizer)


# ---------------------------------------------------------------------------
# Layer-fusion helpers (legacy, used only when hooks can't be attached)
# ---------------------------------------------------------------------------

def _norm_avg_layers(hidden_states_tuple, skip_embeddings: bool = True) -> torch.Tensor:
    """Stack-then-mean fallback. Used only if hook attachment fails."""
    layers = hidden_states_tuple[1:] if skip_embeddings else hidden_states_tuple
    stacked = torch.stack(tuple(layers), dim=0)
    normalized = F.layer_norm(stacked, (stacked.shape[-1],))
    return normalized.mean(dim=0)


def _extract_hidden(out, fusion: str) -> torch.Tensor:
    if fusion == "last":
        return out.last_hidden_state
    if not hasattr(out, "hidden_states") or out.hidden_states is None:
        raise RuntimeError(
            f"fusion={fusion!r} requires output_hidden_states=True; got None."
        )
    hs = out.hidden_states
    if fusion == "penultimate":
        return hs[-2]
    if fusion == "middle":
        return hs[len(hs) // 2]
    if fusion == "norm_avg":
        return _norm_avg_layers(hs, skip_embeddings=True)
    raise ValueError(f"Unknown fusion mode: {fusion!r}")


# ---------------------------------------------------------------------------
# Streaming norm_avg via forward hooks
# ---------------------------------------------------------------------------

class _NormAvgAccumulator:
    """
    Streaming accumulator for layer-normalized layer outputs.

    Attached as a forward hook on each transformer layer. As each layer
    finishes its forward pass, its output is layer-normalized and added
    in-place to a running sum. The full hidden_states tuple is never
    materialized.

    Memory profile per forward call:
        ~2 * (B, L, D)  vs. the previous (3 * N) * (B, L, D)
        where N is the number of transformer layers.

    Mathematically identical to:
        stack(layer_outputs).layer_norm(-1).mean(dim=0)
    """
    def __init__(self):
        self.accum: Optional[torch.Tensor] = None
        self.count: int = 0

    def reset(self):
        self.accum = None
        self.count = 0

    def hook(self, module, inputs, output):
        # Layer outputs are sometimes (tensor,) or (tensor, ...extras); take the
        # first element which is the residual-stream hidden state.
        h = output[0] if isinstance(output, tuple) else output
        normed = F.layer_norm(h, (h.shape[-1],))
        if self.accum is None:
            # Clone so we own the storage; subsequent layers will add_ in-place.
            self.accum = normed.clone()
        else:
            self.accum.add_(normed)
        self.count += 1

    def result(self) -> torch.Tensor:
        if self.accum is None or self.count == 0:
            raise RuntimeError("Accumulator empty; was the forward pass run?")
        return self.accum / self.count


def _find_transformer_layers(model: nn.Module) -> Optional[nn.ModuleList]:
    """
    Locate the nn.ModuleList holding the transformer blocks across HF
    architectures. Returns None if no obvious match is found.
    """
    paths_to_try = [
        "layers",                # Gemma, LLaMA, Mistral, Qwen, Phi
        "model.layers",
        "encoder.block",         # T5
        "encoder.layer",         # BERT, RoBERTa, DeBERTa
        "encoder.layers",
        "transformer.h",         # GPT-2
        "transformer.layers",
        "h",
    ]
    for path in paths_to_try:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    # Fallback: pick the longest ModuleList in the model.
    best = None
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 4:
            if best is None or len(mod) > len(best):
                best = mod
    return best


# ---------------------------------------------------------------------------
# Main encoder wrapper
# ---------------------------------------------------------------------------

class LanguageEncoder(nn.Module):
    """
    Generic frozen text encoder wrapper.

    Returns (pooled, token_hidden_states, attention_mask).
    """

    def __init__(
        self,
        name: str = "t5-base",
        use_lora: bool = False,
        use_eos: bool = False,
        fusion: Optional[str] = "norm_avg",
    ):
        super().__init__()
        self.name = name
        self.use_eos = use_eos

        self.config = AutoConfig.from_pretrained(name, trust_remote_code=True)
        self.model_type = getattr(self.config, "model_type", "").lower()
        self._decoder_emb = _is_decoder_embedding(name)
        self.is_causal = _is_causal_lm(name, self.config)
        self.is_decoder = self.is_causal  # backwards-compat alias

        self.fusion = fusion if fusion is not None else _default_fusion(name, self.config)
        if self.fusion not in _VALID_FUSION:
            raise ValueError(f"Unknown fusion mode: {self.fusion!r}. "
                             f"Valid options: {sorted(_VALID_FUSION)}")

        self.tokenizer = get_tokenizer(name)

        # ---------------------------------------------------------- backbone
        # FP8-quantized checkpoints (DeepSeek-V3 style) are dequantized to bf16
        # at load time so the rest of the pipeline stays in bf16 and we don't
        # depend on FP8 kernels at inference.
        self._is_fp8 = _is_fp8_quantized(self.config)
        load_kwargs = {"torch_dtype": torch.bfloat16}
        if self._is_fp8:
            load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)

        if self.model_type == "t5":
            base = T5EncoderModel.from_pretrained(name, **load_kwargs)
        elif "mistral" in self.model_type:
            full = Mistral3ForConditionalGeneration.from_pretrained(name, **load_kwargs)
            base = getattr(full, "model", full)
            base = getattr(base, "language_model", base)
            del full
        elif self.is_causal:
            # All decoder-only / multimodal-causal models go through
            # AutoModelForCausalLM. We then unwrap `.model` (the base
            # transformer without LM head) and `.language_model` (the text
            # tower of multimodal VLMs like Gemma 3/4).
            full = AutoModelForCausalLM.from_pretrained(
                name, trust_remote_code=True, **load_kwargs
            )
            base = getattr(full, "model", full)
            base = getattr(base, "language_model", base)
            del full
        else:
            base = AutoModel.from_pretrained(
                name, trust_remote_code=True, **load_kwargs
            )
            if "t5gemma" in name.lower() and hasattr(base, "encoder"):
                base = base.encoder

        if hasattr(base.config, "use_cache"):
            base.config.use_cache = False

        for p in base.parameters():
            p.requires_grad = False
        base.eval()
        self.model = base

        # ----------------------------------------------------------- output dim
        self.output_dim = _infer_hidden_size(self.model.config)
        if self.output_dim is None:
            raise ValueError(f"Could not infer hidden size for model {name}.")

        # ----------------------------------- streaming norm_avg via hooks
        self._accumulator: Optional[_NormAvgAccumulator] = None
        self._hook_handles: List = []
        self._stream_norm_avg = False

        if self.fusion == "norm_avg":
            layers = _find_transformer_layers(self.model)
            if layers is not None:
                self._accumulator = _NormAvgAccumulator()
                for layer in layers:
                    handle = layer.register_forward_hook(self._accumulator.hook)
                    self._hook_handles.append(handle)
                self._stream_norm_avg = True
                hook_status = f"streaming via hooks on {len(layers)} layers"
            else:
                hook_status = "fallback: stack-then-mean (couldn't locate layers)"
        else:
            hook_status = "n/a"

        # All non-"last" modes need hidden_states UNLESS we're streaming.
        self._need_hidden_states = (self.fusion != "last") and (not self._stream_norm_avg)

        print(
            f"[LanguageEncoder] {name}\n"
            f"  model_type    = {self.model_type or '?'}\n"
            f"  is_causal     = {self.is_causal}    (pool = "
            f"{'last-token' if self.is_causal else 'mean'})\n"
            f"  fusion        = {self.fusion}\n"
            f"  hook_status   = {hook_status}\n"
            f"  hidden_states = {self._need_hidden_states}\n"
            f"  fp8_dequant   = {self._is_fp8}\n"
            f"  output_dim    = {self.output_dim}"
        )

    def __del__(self):
        # Best-effort hook cleanup if the encoder is garbage-collected.
        for h in getattr(self, "_hook_handles", []):
            try:
                h.remove()
            except Exception:
                pass

    @property
    def get_output_dim(self):
        return self.output_dim

    def _pool(self, hs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.is_causal:
            seq_lens = attention_mask.sum(dim=1) - 1
            return hs[torch.arange(hs.shape[0], device=hs.device), seq_lens]
        mask = attention_mask.unsqueeze(-1).to(hs.dtype)
        return (hs * mask).sum(1) / mask.sum(1).clamp_min(1e-9)

    @torch.inference_mode()
    def forward(self, batch_tokens: dict):
        """
        Args:
            batch_tokens: tokenizer output dict with 'input_ids' and 'attention_mask'.

        Returns:
            pooled: (B, D)    - reduced per architecture (last-token or mean).
            hs:     (B, L, D) - per-token features per chosen fusion mode.
            mask:   (B, L)    - the input attention mask.
        """
        device = next(self.model.parameters()).device
        batch = {k: v.to(device, non_blocking=True) for k, v in batch_tokens.items()}

        if self._stream_norm_avg:
            self._accumulator.reset()

        with torch.amp.autocast(
            device_type="cuda",
            enabled=torch.cuda.is_available(),
            dtype=torch.bfloat16,
        ):
            out = self.model(
                **batch,
                return_dict=True,
                output_hidden_states=self._need_hidden_states,
            )
            if self._stream_norm_avg:
                hs = self._accumulator.result()
            else:
                hs = _extract_hidden(out, self.fusion)

            pooled = self._pool(hs, batch["attention_mask"])

        # Drop the model output container; we've already extracted what we need.
        del out
        return pooled, hs, batch["attention_mask"]
