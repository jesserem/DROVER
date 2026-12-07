import math
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from .swiglu import SwiGLU


def _zero_linear_(*linears):
    """Zero a residual sub-block's output projection (weight + bias).

    Used only on the ``no_adaln`` path: AdaLN-zero makes every residual block
    identity at initialisation via its zero-initialised *gate*. When adaLN is
    removed we lose that gate, so we instead zero-init the output projection of
    each residual branch (attention out-proj + the FFN's final linear). This
    reproduces adaLN-zero's identity-at-init (and its gradual-unfreezing
    dynamics) for a stable deep encoder, WITHOUT reintroducing any
    conditioning-dependent modulation — so it stays a faithful "no adaLN"
    ablation. See ReZero / SkipInit / DiT's zero-init-last-layer.
    """
    for lin in linears:
        if lin is None:
            continue
        nn.init.zeros_(lin.weight)
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)

# Multi-head attention here is *decoupled*: the qkv projections are sized to the
# attention inner dim ``num_heads * head_dim`` (NOT pinned to ``hidden_dim``), and
# the output projection maps that inner dim back to ``hidden_dim``. So ``num_heads``
# and ``head_dim`` are independent — change either without the other; the only real
# constraint is the compute/memory budget. When ``num_heads * head_dim ==
# hidden_dim`` (the classic split, and what every pre-existing checkpoint uses) the
# projection shapes are byte-identical to the old fixed ``3 * hidden_dim`` sizing,
# so old weights load unchanged.


# ═══════════════════════════════════════════════════════════════════
#  Encoder  (plain pre-norm transformer — no conditioning)
#
#  Matches the JAX encoder: just learns rich node representations
#  from coordinates.  No timestep, no xt, no language.
# ═══════════════════════════════════════════════════════════════════


class LightDecoderAttention(nn.Module):
    """Multi-head self-attention (no mask) with an optional additive bias.

    ``e_bias`` is optional: when ``None`` no bias is added; when supplied it is
    added to the pre-softmax scores (before softcap), broadcastable to
    ``(B, num_heads, S, S)``.
    """

    def __init__(self, hidden_dim, head_dim, num_heads=8, softcap=30.0, norm_qk=False, init_weights: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        self.qkv = nn.Linear(hidden_dim, 3 * inner_dim, bias=False)
        self.out_proj = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.softcap = softcap
        self.norm_qk = norm_qk
        if self.norm_qk:
            self.norm_q = nn.LayerNorm(self.head_dim, eps=1e-6, bias=False, elementwise_affine=True)
            self.norm_k = nn.LayerNorm(self.head_dim, eps=1e-6, bias=False, elementwise_affine=True)
        if init_weights:
            nn.init.xavier_uniform_(self.qkv.weight)
            nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x: torch.Tensor, e_bias: torch.Tensor = None) -> torch.Tensor:
        B, S, _ = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.norm_qk:
            q = self.norm_q(q)
            k = self.norm_k(k)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if e_bias is not None:
            scores = scores + e_bias
        if self.softcap is not None:
            scores = self.softcap * torch.tanh(scores / self.softcap)     # softcap
        out = torch.matmul(F.softmax(scores, dim=-1), v)
        out = out.transpose(1, 2).reshape(B, S, -1)
        return self.out_proj(out)


class TextEncoderAttention(nn.Module):
    """Vanilla multi-head self-attention (no bias, no mask).

    When `last_layer=True`, only the node update is produced: text contributes
    K/V (so node queries can still attend to it) but no `q_text`/`out_proj_text`
    is materialised, since the downstream `LightDecoderLayer` ignores text.
    """

    def __init__(self, hidden_dim, head_dim, num_heads=8, last_layer=False, init_weights: bool = True,
                 fp32_attention: bool = False, no_joint_attention: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.last_layer = last_layer
        # Ablation: when True the nodes attend only to nodes (plain self-attention);
        # the language token stream is dropped, so no text q/k/v projections and no
        # text output projection are created. Default False keeps the joint
        # node-text attention byte-for-byte (old checkpoints load unchanged).
        self.no_joint_attention = no_joint_attention
        # When True, run the attention math (projections + QK-norm + SDPA) in
        # float32 even under bf16 autocast (see _attend / forward). Default False
        # keeps the original bf16 behaviour byte-for-byte.
        self.fp32_attention = fp32_attention
        inner_dim = num_heads * head_dim
        self.qkv_node = nn.Linear(hidden_dim, 3 * inner_dim, bias=False)
        if not no_joint_attention:
            if last_layer:
                self.kv_text = nn.Linear(hidden_dim, 2 * inner_dim, bias=False)
            else:
                self.qkv_text = nn.Linear(hidden_dim, 3 * inner_dim, bias=False)
        self.norm_q = nn.LayerNorm(self.head_dim, eps=1e-6, bias=False, elementwise_affine=True)
        self.norm_k = nn.LayerNorm(self.head_dim, eps=1e-6, bias=False, elementwise_affine=True)

        self.out_proj_node = nn.Linear(inner_dim, hidden_dim, bias=False)
        if not last_layer and not no_joint_attention:
            self.out_proj_text = nn.Linear(inner_dim, hidden_dim, bias=False)
        if init_weights:
            nn.init.xavier_uniform_(self.qkv_node.weight)
            nn.init.xavier_uniform_(self.out_proj_node.weight)
            if not no_joint_attention:
                if last_layer:
                    nn.init.xavier_uniform_(self.kv_text.weight)
                else:
                    nn.init.xavier_uniform_(self.qkv_text.weight)
                    nn.init.xavier_uniform_(self.out_proj_text.weight)

    def forward(self, x: torch.Tensor, text: torch.Tensor, joint_mask: torch.Tensor, e_bias: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.fp32_attention:
            return self._attend(x, text, joint_mask, e_bias)
        # fp32 island: disable autocast and upcast inputs so the whole attention
        # (projections + QK-norm + SDPA) and its backward run in float32, then
        # cast the outputs back to the residual-stream dtype. Identical math,
        # higher precision — fixes the bf16 backward NaN from large QK-norm gains.
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            out_node, out_text = self._attend(
                x.float(),
                text.float() if text is not None else None,
                joint_mask.float() if joint_mask is not None else None,
                e_bias.float() if e_bias is not None else None,
            )
        out_node = out_node.to(orig_dtype)
        if out_text is not None:
            out_text = out_text.to(orig_dtype)
        return out_node, out_text

    def _attend(self, x: torch.Tensor, text: torch.Tensor, joint_mask: torch.Tensor, e_bias: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = x.shape
        if self.no_joint_attention:
            # Node-only self-attention (ablation): no text keys/values. The
            # optional node-node ``e_bias`` is the SDPA additive mask (None in
            # the encoder). Returns (out_node, None) to match the joint signature.
            qkv_node = self.qkv_node(x).reshape(B, S, 3, self.num_heads, self.head_dim)
            q, k, v = qkv_node.permute(2, 0, 3, 1, 4).unbind(0)
            q = self.norm_q(q)
            k = self.norm_k(k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=e_bias)
            out = out.transpose(1, 2).reshape(B, S, -1)
            return self.out_proj_node(out), None
        _, L, _ = text.shape
        qkv_node = self.qkv_node(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        q_node, k_node, v_node = qkv_node.permute(2, 0, 3, 1, 4).unbind(0)

        if self.last_layer:
            kv_text = self.kv_text(text).reshape(B, L, 2, self.num_heads, self.head_dim)
            k_text, v_text = kv_text.permute(2, 0, 3, 1, 4).unbind(0)
            q = q_node
            k = torch.cat([k_node, k_text], dim=-2)
            v = torch.cat([v_node, v_text], dim=-2)
            q = self.norm_q(q)
            k = self.norm_k(k)
            # Queries = S nodes, keys = [S nodes ; L text]. The optional
            # node-node e_bias adds into the node-key columns of every node row.
            attn_mask = joint_mask
            if e_bias is not None:
                attn_mask = joint_mask.expand(B, 1, S, S + L).clone()
                attn_mask[:, :, :, :S] = attn_mask[:, :, :, :S] + e_bias
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = out.transpose(1, 2).reshape(B, S, -1)
            out_node = self.out_proj_node(out)
            return out_node, None

        qkv_text = self.qkv_text(text).reshape(B, L, 3, self.num_heads, self.head_dim)
        q_text, k_text, v_text = qkv_text.permute(2, 0, 3, 1, 4).unbind(0)
        q = torch.cat([q_node, q_text], dim=-2)
        k = torch.cat([k_node, k_text], dim=-2)
        v = torch.cat([v_node, v_text], dim=-2)
        q = self.norm_q(q)
        k = self.norm_k(k)

        # Joint order is [nodes ; text]; the optional node-node e_bias adds into
        # the top-left (node-query × node-key) block of the attention mask.
        attn_mask = joint_mask
        if e_bias is not None:
            attn_mask = joint_mask.expand(B, 1, S + L, S + L).clone()
            attn_mask[:, :, :S, :S] = attn_mask[:, :, :S, :S] + e_bias

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, S + L, -1)
        out_node = self.out_proj_node(out[:, :S, :])
        out_text = self.out_proj_text(out[:, S:, :])
        return out_node, out_text


class LightDecoderLayer(nn.Module):
    """
    Pre-norm transformer layer (matches JAX TransformerLayer):
        x = x + attn(norm1(x))
        x = x + ffn(norm2(x))
    """

    def __init__(self, hidden_dim, head_dim, num_heads=8, use_elementwise_affine=False, softcap=30.0, norm_qk=False, init_weights: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-6, bias=False, elementwise_affine=True)
        self.attn = LightDecoderAttention(hidden_dim, head_dim, num_heads, softcap=softcap, norm_qk=norm_qk, init_weights=init_weights)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6, bias=False, elementwise_affine=True)
        self.ffn = SwiGLU(hidden_dim, hidden_dim * 4, init_weights=init_weights)

    def forward(self, x: torch.Tensor, e_bias: torch.Tensor = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), e_bias)
        x = x + self.ffn(self.norm2(x))
        return x


class TextEncoderLayer(nn.Module):
    """
    Pre-norm transformer layer (matches JAX TransformerLayer):
        x = x + attn(norm1(x))
        x = x + ffn(norm2(x))

    When `last_layer=True`, only the node stream is updated. The text path
    feeds K/V into joint attention but its update branch (norm2_text, ffn_text,
    `gt_*`/`*t_mlp` adaLN chunks, `q_text` rows of qkv_text, and `out_proj_text`)
    is omitted because the downstream LightDecoderLayer never reads text.
    """

    def __init__(self, hidden_dim, head_dim, num_heads=8, use_elementwise_affine=False, last_layer=False, init_weights: bool = True,
                 fp32_attention: bool = False, no_joint_attention: bool = False, no_adaln: bool = False):
        super().__init__()
        self.last_layer = last_layer
        # ── Ablation flags ───────────────────────────────────────────────
        # no_joint_attention: nodes attend only to nodes; the language token
        #   stream (norm1_text/norm2_text/ffn_text + text attention projections)
        #   is removed, so language reaches nodes only via the adaLN pooled path.
        # no_adaln: drop AdaLN-zero. Norms become plain learnable-affine
        #   LayerNorms, residual gates become 1, and no adaln_layer is created;
        #   language reaches nodes only via the joint node-text attention.
        # Both default False → byte-identical to the original layer, so old
        # checkpoints load unchanged.
        self.no_joint_attention = no_joint_attention
        self.no_adaln = no_adaln

        if not no_adaln:
            # 6 node chunks (shift/scale/gate × {attn, mlp}); joint attention
            # adds the text chunks (6 more non-last; 2 more last-layer, where the
            # text stream is not updated so only its attention-input shift/scale
            # are produced).
            if no_joint_attention:
                n_adaln = 6
            else:
                n_adaln = 8 if last_layer else 12
            self.adaln_layer = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim * n_adaln, bias=True),
            )
            if init_weights:
                self.adaln_layer[1].weight.data.zero_()
                self.adaln_layer[1].bias.data.zero_()
        # Under adaLN the norms are non-affine (adaLN supplies shift/scale);
        # without adaLN they carry their own learnable affine.
        affine = no_adaln
        self.norm1_node = nn.LayerNorm(hidden_dim, eps=1e-6, bias=affine, elementwise_affine=affine)
        if not no_joint_attention:
            self.norm1_text = nn.LayerNorm(hidden_dim, eps=1e-6, bias=affine, elementwise_affine=affine)
        self.norm2_node = nn.LayerNorm(hidden_dim, eps=1e-6, bias=affine, elementwise_affine=affine)
        if not last_layer and not no_joint_attention:
            self.norm2_text = nn.LayerNorm(hidden_dim, eps=1e-6, bias=affine, elementwise_affine=affine)
        self.attn = TextEncoderAttention(hidden_dim, head_dim, num_heads, last_layer=last_layer, init_weights=init_weights,
                                         fp32_attention=fp32_attention, no_joint_attention=no_joint_attention)
        self.ffn_node = SwiGLU(hidden_dim, hidden_dim * 4, init_weights=init_weights)
        if not last_layer and not no_joint_attention:
            self.ffn_text = SwiGLU(hidden_dim, hidden_dim * 4, init_weights=init_weights)

        # no_adaln has no zero-init gate to make the block identity at init;
        # zero-init each residual branch's output projection instead (see
        # _zero_linear_). Only touches no_adaln configs → default is unchanged.
        if no_adaln and init_weights:
            outs = [self.attn.out_proj_node, self.ffn_node.w3]
            if not last_layer and not no_joint_attention:
                outs += [self.attn.out_proj_text, self.ffn_text.w3]
            _zero_linear_(*outs)


    @staticmethod
    def _mod(h, shift, scale):
        # ``scale is None`` ⇒ no-adaLN: input is already normalised, no shift/scale.
        if scale is None:
            return h
        return h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    @staticmethod
    def _gate(gate, y):
        # ``gate is None`` ⇒ no-adaLN: residual branch added ungated.
        return y if gate is None else gate.unsqueeze(1) * y

    def forward(self, x: torch.Tensor, text: torch.Tensor, joint_mask: torch.Tensor, cond: torch.Tensor, e_bias: torch.Tensor = None) -> torch.Tensor:
        if self.no_adaln:
            sn_msa = cn_msa = gn_msa = sn_mlp = cn_mlp = gn_mlp = None
            st_msa = ct_msa = gt_msa = st_mlp = ct_mlp = gt_mlp = None
        else:
            adaln_out = self.adaln_layer(cond)
            if self.no_joint_attention:
                sn_msa, cn_msa, gn_msa, sn_mlp, cn_mlp, gn_mlp = adaln_out.chunk(6, dim=-1)
                st_msa = ct_msa = gt_msa = st_mlp = ct_mlp = gt_mlp = None
            elif self.last_layer:
                sn_msa, cn_msa, gn_msa, sn_mlp, cn_mlp, gn_mlp, st_msa, ct_msa = adaln_out.chunk(8, dim=-1)
                gt_msa = st_mlp = ct_mlp = gt_mlp = None
            else:
                c_node, c_text = adaln_out.chunk(2, dim=-1)
                sn_msa, cn_msa, gn_msa, sn_mlp, cn_mlp, gn_mlp = c_node.chunk(6, dim=-1)
                st_msa, ct_msa, gt_msa, st_mlp, ct_mlp, gt_mlp = c_text.chunk(6, dim=-1)

        if self.no_joint_attention:
            # Node-only stream; the language token stream is untouched (returned
            # unchanged so downstream unpacking still gets a 2-tuple).
            x_res = x
            x_attn, _ = self.attn(self._mod(self.norm1_node(x), sn_msa, cn_msa), None, None, e_bias)
            x = x_res + self._gate(gn_msa, x_attn)
            x = x + self._gate(gn_mlp, self.ffn_node(self._mod(self.norm2_node(x), sn_mlp, cn_mlp)))
            return x, text

        if self.last_layer:
            x_res = x
            x_attn, _ = self.attn(
                self._mod(self.norm1_node(x), sn_msa, cn_msa),
                self._mod(self.norm1_text(text), st_msa, ct_msa),
                joint_mask,
                e_bias,
            )
            x = x_res + self._gate(gn_msa, x_attn)
            x = x + self._gate(gn_mlp, self.ffn_node(
                self._mod(self.norm2_node(x), sn_mlp, cn_mlp)
            ))
            return x, None

        x_res, t_res = x, text
        x_attn, t_attn = self.attn(
            self._mod(self.norm1_node(x), sn_msa, cn_msa),
            self._mod(self.norm1_text(text), st_msa, ct_msa),
            joint_mask,
            e_bias,
        )
        x = x_res + self._gate(gn_msa, x_attn)
        text = t_res + self._gate(gt_msa, t_attn)
        x_res, t_res = x, text
        x = x_res + self._gate(gn_mlp, self.ffn_node(
            self._mod(self.norm2_node(x), sn_mlp, cn_mlp)
        ))
        text = t_res + self._gate(gt_mlp, self.ffn_text(
            self._mod(self.norm2_text(text), st_mlp, ct_mlp)
        ))
        return x, text


# ═══════════════════════════════════════════════════════════════════
#  Decoder  (DiT blocks with adaLN + joint text attention + xt bias)
# ═══════════════════════════════════════════════════════════════════
