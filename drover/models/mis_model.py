"""
MIS variant of ``tsp_model_language.TSPModel``.

Supports **only ``--mode nexco``** (the native adaptive-expansion masked
diffusion of NExCO, ICLR 2026) applied to the *node-selection* Maximum
Independent Set task. Everything problem-agnostic — hyperparameter
persistence, optimiser construction, EMA wiring, the learned-embeddings
substitution, NodeIdx stamping, epoch hooks — is inherited unchanged from
``TSPModel``. The MIS-exclusive pieces here are:

  * ``configure_model``        — builds the node-output ``MISNet`` instead of
                                 the edge ``TSPNet`` / ``CVRPNet``.
  * ``__init__``               — swaps the (edge) NExCO diffusion that the base
                                 builds for the node-vector MIS diffusion.
  * ``_nexco_training_step_mis`` — TOC training with a per-node sigmoid BCE
                                 objective (each node is an independent
                                 Bernoulli "in the MIS?").
  * ``_nexco_test_step_mis`` / ``_flush_consistency_metrics`` — NAE sampling,
                                 independent-set decode, set-size / drop /
                                 language-constraint scoring.

Batch layout (positional, matching the TSP layout so the shared helpers keep
working). Train (10-tuple) / eval (9-tuple)::

    (idx, graph_adj, node_labels, node_mask, cond_input, cond_types,
     command, extra_str, [cond_dropout_mask,] node_idx)

``graph_adj`` (B, N, N) is the symmetric graph (zero diagonal, self-loops
removed); ``node_labels`` (B, N) is the GT independent-set indicator;
``node_mask`` (B, N) bool marks the real (non-padded) nodes.
"""

from __future__ import annotations

import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from drover.models.tsp_model import TSPModel
from drover.network.mis_net import MISNet
from drover.network.encodings import DEFAULT_ENCODING
from drover.conditions.condition_type import ConditionType
from drover.conditions.mis import eval_mis_cond


# ======================================================================
# Loss
# ======================================================================
def mis_bce_loss(
    logits: torch.Tensor,        # (B, N) raw per-node logits
    labels: torch.Tensor,        # (B, N) GT 0/1
    node_mask: torch.Tensor | None = None,  # (B, N) bool
    pos_weight: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Per-node sigmoid BCE, averaged over the real nodes of each instance.

    Returns shape (B,) — per-sample mean BCE — so ``.mean()`` recovers the
    scalar batch loss (matching the TSP/CVRP per-sample loss convention).

    On large MIS graphs the positive class (MIS membership) is rare (~9% on
    RB n200-300), so plain BCE collapses to the class prior when no language
    signal disambiguates the (many) equivalent maximum independent sets.
    ``pos_weight`` upweights the rare positive class (exactly
    ``F.binary_cross_entropy_with_logits``'s argument); the released models use
    none.
    """
    if isinstance(pos_weight, float):
        pos_weight = logits.new_tensor(pos_weight)
    per_node = F.binary_cross_entropy_with_logits(
        logits, labels.float(), reduction='none', pos_weight=pos_weight,
    )
    if node_mask is not None:
        m = node_mask.float()
        denom = m.sum(dim=-1).clamp(min=1.0)
        return (per_node * m).sum(dim=-1) / denom
    return per_node.mean(dim=-1)


class MISModel(TSPModel):
    """MIS LightningModule. NExCO-only."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, param_args):
        mode = getattr(param_args, "mode", None)
        if mode != "nexco":
            raise NotImplementedError(
                f"MISModel only supports --mode nexco; got mode={mode!r}."
            )
        if getattr(param_args, "problem_type", "tsp") != "mis":
            raise ValueError("MISModel requires --problem_type mis.")

        super().__init__(param_args)

        # The base __init__ builds the *edge* NExCO diffusion (problem_type is
        # threaded through but the corruption/projection are edge-based). Swap
        # it for the node-vector MIS diffusion.
        from drover.diffusion.nexco import NexcoMISTextEncoderDiffusionSingle
        mis_kwargs = dict(
            T=self.diffusion_steps,
            alpha=getattr(self.args, "mis_alpha", getattr(self.args, "nexco_alpha", 0.5)),
            train_distortion=getattr(self.args, "nexco_train_distortion", "identity"),
            dummy_t_value=getattr(self.args, "nexco_dummy_t", 0.0),
            retention_schedule=getattr(self.args, "nexco_retention_schedule", "remaining"),
            add_noise=getattr(self.args, "add_noise", False),
            use_defog=getattr(self.args, "nexco_use_defog", False),
            cfg_standard=getattr(self.args, "cfg_standard", False),
            guidance_schedule=getattr(self.args, "guidance_schedule", "linear"),
            guidance_sigmoid_k=getattr(self.args, "guidance_sigmoid_k", 0.5),
            guidance_sigmoid_m=getattr(self.args, "guidance_sigmoid_m", "auto"),
        )
        self.diffusion = NexcoMISTextEncoderDiffusionSingle(**mis_kwargs)

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------
    def configure_model(self):
        if self.model is not None:
            return
        n_enc, n_dec = self.args.n_encoder_layers, self.args.n_decoder_layers
        # Pass num_heads only when explicitly set so an unset arg keeps the
        # network's own default (4 for MIS).
        _num_heads = getattr(self.args, "num_heads", None)
        _num_heads_kwargs = {} if _num_heads is None else {"num_heads": _num_heads}
        self.model = MISNet(
            n_encoder_layers=n_enc,
            n_decoder_layers=n_dec,
            hidden_dim=self.args.hidden_dim,
            out_channels=1,
            head_dim=self.args.head_dim,
            **_num_heads_kwargs,
            t5_model=self.args.t5_model,
            use_lora=self.args.use_lora,
            use_eos=self.args.use_eos,
            use_gradient_checkpointing=self.use_gc,
            dropout_rate=self.args.dropout_rate,
            use_ordinal_embedding=self.args.use_ordinal_embedding,
            use_text_encoder=self.args.use_text_encoder,
            use_light_decoder=self.args.use_light_decoder,
            no_time=getattr(self.args, "no_time", False),
            node_id_encoding=getattr(self.args, "node_id_encoding", DEFAULT_ENCODING),
            learned_embeddings=getattr(self.args, "learned_embeddings", False),
            use_degree_features=getattr(self.args, "mis_degree_features", False),
            rwpe_steps=getattr(self.args, "mis_rwpe_steps", 0),
            walk_steps=getattr(self.args, "mis_walk_steps", 0),
            rand_dim=getattr(self.args, "rand_dim", 0),
            node_input_mode=getattr(self.args, "mis_node_input", "structural"),
            structural_add_id=not getattr(self.args, "mis_structural_drop_id", False),
            struct_id_gain=getattr(self.args, "mis_struct_id_gain", 1.0),
        )
        # dynamic=True: MIS instances have variable node counts (and, with
        # --variable_length, a variable language sequence length), so every batch
        # presents a new (B, Nmax, Nmax) / L shape. The default (static-first)
        # torch.compile would recompile per shape — hundreds of multi-second
        # Inductor compiles that hammer the on-disk compile-cache lock and make
        # training appear stuck. Compiling once with symbolic shapes avoids the
        # recompile storm. (TSP/CVRP keep the default because their shapes are
        # fixed.) Override via TORCH_COMPILE_DYNAMIC=0 if a dynamic graph break
        # ever regresses throughput.
        _dynamic = os.environ.get("TORCH_COMPILE_DYNAMIC", "1") != "0"
        self.model = torch.compile(self.model, dynamic=_dynamic)

    # ------------------------------------------------------------------
    # node_mask stamping (parallel to _set_net_node_idx)
    # ------------------------------------------------------------------
    def _set_net_node_mask(self, node_mask):
        self._forward_node_mask = node_mask
        for m in self._net_node_idx_modules():
            m._ext_node_mask = node_mask

    def _mis_encode(self, graph_adj, cond_input, node_mask):
        net = self.model
        return net.encode_text(graph_adj, cond_input, node_mask=node_mask)

    def _mis_decode(self, v, graph_adj, node_state, t_net, text, cond_input, node_mask):
        net = self.model
        out = net.decode_light(v, graph_adj, node_state, t_net, text, cond_input, node_mask)
        return out[0] if isinstance(out, tuple) else out

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        return self._nexco_training_step_mis(batch, batch_idx)

    def test_step(self, batch, batch_idx, split="test"):
        return self._nexco_test_step_mis(batch, batch_idx, split)

    # ------------------------------------------------------------------
    # Training — time-agnostic optimisation consistency, sigmoid BCE head
    # ------------------------------------------------------------------
    def _nexco_training_step_mis(self, batch, batch_idx):
        (_, graph_adj, node_labels, node_mask, cond_input, cond_types,
         command, extra, cond_dropout_mask, node_idx) = batch
        cond_input = self._substitute_learned_in_cond_input(
            cond_input, cond_types, cond_dropout_mask,
        )
        self._set_net_node_idx(node_idx)
        self._set_net_node_mask(node_mask)

        B = graph_adj.shape[0]
        device = graph_adj.device

        # Encode once (state-agnostic), decode twice (TOC, Eq. 6).
        v_enc, text_enc = self._mis_encode(graph_adj, cond_input, node_mask)

        train_dist = getattr(self.args, "nexco_train_distortion", "identity")
        t1, t2 = self.diffusion.sample_t_double(B, device=device, distortion=train_dist)
        x1, x2 = self.diffusion.get_xt_double_nodes(node_labels, t1, t2)

        t_net1 = self.diffusion._to_net_time(t1).float()
        t_net2 = self.diffusion._to_net_time(t2).float()

        out1 = self._mis_decode(v_enc, graph_adj, x1, t_net1, text_enc, cond_input, node_mask)
        out2 = self._mis_decode(v_enc, graph_adj, x2, t_net2, text_enc, cond_input, node_mask)

        pos_weight = None
        loss_t1 = mis_bce_loss(out1, node_labels, node_mask, pos_weight=pos_weight)
        loss_t2 = mis_bce_loss(out2, node_labels, node_mask, pos_weight=pos_weight)
        loss = loss_t1.mean() + loss_t2.mean()

        mask_u = cond_types == ConditionType.STANDARD.value
        mask_c = ~mask_u
        n_u = mask_u.sum().clamp(min=1)
        n_c = mask_c.sum().clamp(min=1)
        with torch.no_grad():
            log_payload = {
                "train/loss":          loss,
                "train/loss_t1":       loss_t1.mean(),
                "train/loss_t2":       loss_t2.mean(),
                "train/non_cond_loss": (loss_t1 * mask_u).sum() / n_u,
                "train/cond_loss":     (loss_t1 * mask_c).sum() / n_c,
                "debug/per_non_cond":  mask_u.float().mean(),
                "debug/per_cond":      mask_c.float().mean(),
                "debug/t1_mean":       t1.mean(),
                "debug/t2_mean":       t2.mean(),
                "debug/x1_density":    x1.mean(),
                "debug/x2_density":    x2.mean(),
            }
            # ---- Objective-collapse diagnostic (cond vs uncond ranking) ----
            # The per-node BCE head can minimise loss by emitting the class
            # prior everywhere when language does not disambiguate the (many)
            # equivalent maximum independent sets. The "prob gap" =
            # mean(p | node in GT-MIS) - mean(p | node not in GT-MIS) measures
            # whether the model ranks true members above non-members from the
            # *input it has* (graph + partial state). gap ~ 0 with pos_prob ~
            # neg_prob ~ base-rate => the branch has collapsed to the prior and
            # is decoupled from the graph. We expect uncond gap << cond gap if
            # the failure is objective-driven rather than embedding-driven.
            p1 = torch.sigmoid(out1.float())
            nm = node_mask.bool()
            pos = (node_labels > 0.5) & nm
            neg = (node_labels <= 0.5) & nm
            pos_cnt = pos.sum(-1).clamp(min=1)
            neg_cnt = neg.sum(-1).clamp(min=1)
            pos_mean = (p1 * pos).sum(-1) / pos_cnt           # (B,) mean prob on members
            neg_mean = (p1 * neg).sum(-1) / neg_cnt           # (B,) mean prob on non-members
            gap = pos_mean - neg_mean                          # (B,)
            log_payload.update({
                "diag/gap_uncond":      (gap * mask_u).sum() / n_u,
                "diag/gap_cond":        (gap * mask_c).sum() / n_c,
                "diag/pos_prob_uncond": (pos_mean * mask_u).sum() / n_u,
                "diag/neg_prob_uncond": (neg_mean * mask_u).sum() / n_u,
                "diag/pos_prob_cond":   (pos_mean * mask_c).sum() / n_c,
                "diag/neg_prob_cond":   (neg_mean * mask_c).sum() / n_c,
            })
            # ---- Leaked vs FREE members (the key train/eval-gap probe) ----
            # pos_prob above is inflated: x1 already CONTAINS some true members
            # (it is a corrupted subset of the GT MIS), and chosen_bias makes
            # those trivially predict ~1. At eval the NAE starts from an EMPTY
            # state, so only the model's ability to infer members that are NOT
            # already in the input state matters. Split the members:
            #   leaked = label==1 & x1==1  -> trivially copied (expect ~1)
            #   free   = label==1 & x1==0  -> must be INFERRED from the graph
            # If free_prob_uncond ~ neg_prob_uncond (~base rate) while
            # pos_prob_uncond is high, the model is riding the node_state leak
            # and has NOT learned graph-only ranking -> exactly why uncond eval
            # (empty start, no language) collapses while training looks healthy.
            free   = (node_labels > 0.5) & (x1 <= 0.5) & nm
            leaked = (node_labels > 0.5) & (x1 > 0.5) & nm
            free_cnt = free.sum(-1).clamp(min=1)
            leak_cnt = leaked.sum(-1).clamp(min=1)
            free_mean = (p1 * free).sum(-1) / free_cnt
            leak_mean = (p1 * leaked).sum(-1) / leak_cnt
            # Only average over instances that actually have free/leaked members
            # so empty groups don't drag the mean toward 0.
            has_free_u = ((free.any(-1)) & mask_u).float()
            has_free_c = ((free.any(-1)) & mask_c).float()
            log_payload.update({
                "diag/free_prob_uncond": (free_mean * has_free_u).sum() / has_free_u.sum().clamp(min=1),
                "diag/free_prob_cond":   (free_mean * has_free_c).sum() / has_free_c.sum().clamp(min=1),
                "diag/leak_prob_uncond": (leak_mean * mask_u).sum() / n_u,
                "diag/leak_prob_cond":   (leak_mean * mask_c).sum() / n_c,
                "diag/free_gap_uncond":  ((free_mean - neg_mean) * has_free_u).sum() / has_free_u.sum().clamp(min=1),
                "diag/free_gap_cond":    ((free_mean - neg_mean) * has_free_c).sum() / has_free_c.sum().clamp(min=1),
            })

        # ---- Per-corruption-level (per-t-bin) prediction probes ----
        # Mirror of TSPModel._nexco_training_step_new_network's calib_*_t* block:
        # bin the per-node predictions by the corruption level t of the sample
        # they came from, so we can see prediction quality in the easy (low-t,
        # state nearly full) vs hard (high-t, state nearly empty) regimes
        # separately. The high-t bins are the training analog of the eval NAE
        # start (empty state): if free_prob_uncond stays low there while it is
        # high at low t, the model only completes near-full sets and cannot
        # bootstrap the unconditional set from scratch. Split by member class
        # (free=must-infer / leak=copied / neg) and by cond/uncond. Gated behind
        # calib_log_interval like the TSP probes (per-node masking over the full
        # batch is not free at large N).
        calib_interval = max(1, int(getattr(self.args, "calib_log_interval", 50)))
        if (batch_idx % calib_interval) == 0:
            with torch.no_grad():
                nm = node_mask.bool()
                memb = (node_labels > 0.5) & nm
                nonm = (node_labels <= 0.5) & nm
                mask_u_n = mask_u.view(B, 1).expand(B, node_labels.shape[1])
                mask_c_n = mask_c.view(B, 1).expand(B, node_labels.shape[1])
                t_bins = (
                    (0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0), (0.95, 1.0),
                )
                for t_val, p_pred, x_state, suffix in (
                    (t1, torch.sigmoid(out1.float()), x1, "p1"),
                    (t2, torch.sigmoid(out2.float()), x2, "p2"),
                ):
                    t_node = t_val.view(B, 1).expand_as(node_labels)
                    free_m = memb & (x_state <= 0.5)
                    leak_m = memb & (x_state > 0.5)
                    for lo, hi in t_bins:
                        in_bin = (t_node >= lo) & (t_node < hi)
                        tag = f"calib_{suffix}_t{lo:.2f}_{hi:.2f}"
                        for cat_name, cat_mask in (
                            ("free", free_m), ("leak", leak_m), ("neg", nonm),
                        ):
                            for grp_name, grp_mask in (
                                ("uncond", mask_u_n), ("cond", mask_c_n),
                            ):
                                sel = cat_mask & in_bin & grp_mask
                                cnt = sel.sum()
                                if cnt > 0:
                                    log_payload[f"{tag}/{cat_name}_prob_{grp_name}"] = (
                                        (p_pred * sel).sum() / cnt
                                    )

        self.log_dict(
            log_payload, on_step=True, on_epoch=False, prog_bar=False, sync_dist=False
        )
        return loss

    # ------------------------------------------------------------------
    # Eval helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _edges_from_adj(adj_b: np.ndarray) -> List[Tuple[int, int]]:
        """Upper-triangular nonzeros of an (n, n) symmetric adjacency."""
        iu = np.triu(adj_b > 0.5, k=1).nonzero()
        return list(zip(iu[0].tolist(), iu[1].tolist()))


    # ------------------------------------------------------------------
    # NEXCO MIS test step
    # ------------------------------------------------------------------
    def _nexco_test_step_mis(self, batch, batch_idx, split="test"):
        device = batch[1].device
        (real_batch_idx, graph_adj, node_labels, node_mask, cond_input,
         condition_type, raw_cond, extra_str, node_idx) = batch

        N = graph_adj.shape[1]
        P = self.args.parallel_sampling
        is_uncond_mask = (condition_type == ConditionType.STANDARD.value)

        cond_input = self._substitute_learned_in_cond_input(
            cond_input, condition_type, cond_dropout_mask=None,
        )
        pooled, tokens, mask = cond_input

        for group_label, group_idx in [
            ("cond",   (~is_uncond_mask).nonzero(as_tuple=True)[0]),
            ("uncond", is_uncond_mask.nonzero(as_tuple=True)[0]),
        ]:
            if len(group_idx) == 0:
                continue

            Bg = len(group_idx)
            graph_g = graph_adj[group_idx]
            node_mask_g = node_mask[group_idx]

            if node_idx is not None:
                self._set_net_node_idx(node_idx[group_idx])
            else:
                self._set_net_node_idx(None)
            self._set_net_node_mask(node_mask_g)

            if group_label == "uncond":
                cond_g = (pooled[group_idx].to(device),
                          tokens[group_idx].to(device),
                          mask[group_idx].to(device))
                gamma0, gammat = 0, 0
            else:
                cond_g = (pooled[group_idx].to(device),
                          tokens[group_idx].to(device),
                          mask[group_idx].to(device))
                gamma0 = self.gamma0
                gammat = self.gammaT

            final_states_seq: List[torch.Tensor] = []

            # ---- Verify the eval uncond embedding == the trained one ----
            # `diffusion.sample` receives `uncond=self.uncond_embeddings`. This
            # checks that the pooled vector actually fed at eval is identical to
            # the parameter/tensor training optimised, and flags the EMA split
            # (fed = live self.model param, but the forward runs through
            # inference_model = the EMA shadow when --use_ema). cos≈1 and
            # norm-ratio≈1 ⇒ the embedding passing is correct; anything else is
            # the bug. Logged once per eval (gated by --mis_uncond_diagnostic).

            t0_sample = time.time()
            with torch.no_grad():
                for s_idx in range(self.args.sequential_sampling):
                    sample_kwargs = dict(
                        model=self.inference_model,
                        graph_adj=graph_g,
                        node_mask=node_mask_g,
                        cond=cond_g,
                        uncond=self.uncond_embeddings,
                        inference_step=self.args.inference_diffusion_steps,
                        device=device,
                        gamma0=gamma0,
                        gammaT=gammat,
                        alpha=getattr(self.args, "mis_alpha", getattr(self.args, "nexco_alpha", 0.5)),
                        parallel_sampling=P,
                        stochastic_tau=float(getattr(self.args, "nexco_stochastic_tau", 0.2)),
                    )
                    # Warm-start the NAE with a structural min-degree seed for the
                    # unconditional group only. The per-node head is uninformative
                    # at an empty state (AUC ~0.5) but ranks near-perfectly once it
                    # has any correct anchor (AUC ~0.95); the conditional branch
                    # gets that anchor from the language command, the standard
                    # branch has none, so its empty first commit is random. Cond
                    # is left unseeded so a structural pick can't violate a
                    # language constraint.
                    xt_history = self.diffusion.sample(**sample_kwargs)
                    K_steps = self.args.inference_diffusion_steps
                    xt_history = xt_history.reshape(K_steps, Bg * P, N)
                    final_states_seq.append(xt_history[-1].float().cpu())
            sample_time_per_inst = (time.time() - t0_sample) / max(Bg, 1)

            # ---- Teacher-forced partial-state probe (uncond diagnostic) ----
            # The NAE loop starts from an EMPTY set, so a step-0 AUC ~ 0.5 could
            # mean either (a) the model can't *start* a set from nothing (an
            # ambiguity/bootstrapping issue that the trajectory could recover
            # from), or (b) the model is fundamentally decoupled from the graph
            # and cannot identify MIS members even when handed a partially
            # correct set. This probe feeds the model a partial GT-MIS state
            # (50% of the true members kept, same corruption as training) and
            # measures AUC over the NON-leaked nodes (the ones it must infer).
            #   tf_auc >> 0.5 while p_first_auc ~ 0.5  => bootstrapping issue.
            #   tf_auc ~ 0.5 too                       => graph-decoupled head
            #                                             (objective collapse).
            # Swept over several keep fractions (= corruption levels) so the
            # eval-side free-prob/AUC-vs-corruption curve is directly comparable
            # to the training per-t-bin probes. keep=0.0 is the empty NAE start
            # (mirrors p_first); keep=1.0 is the (nearly) full set. Encoder is
            # state-agnostic, so it's run once; only decode repeats per level.

            for gi, b in enumerate(group_idx.tolist()):
                n_b = int(node_mask[b].sum().item())
                adj_b = graph_adj[b, :n_b, :n_b].cpu().numpy()
                edges_b = self._edges_from_adj(adj_b)
                gt_sel = (node_labels[b, :n_b] > 0.5).cpu().numpy()
                gt_size = int(gt_sel.sum())
                ni_b = None if node_idx is None else node_idx[b, :n_b].tolist()

                ct_b = condition_type[b]
                cond_b = (extra_str[b],)

                cand_size: List[int] = []
                cand_success: List[int] = []
                cand_score: List[float] = []
                for fs in final_states_seq:
                    states_b = fs.reshape(Bg, P, N)[gi]          # (P, N)
                    for p_idx in range(P):
                        sel = (states_b[p_idx, :n_b] > 0.5).numpy()
                        selected = np.nonzero(sel)[0].tolist()
                        payload = {"n": n_b, "edges": edges_b, "selected": selected}
                        if is_uncond_mask[b]:
                            sr, ss = 1, 1.0
                        else:
                            sr, ss = eval_mis_cond(
                                payload, cond_b, ct_b, node_idx=ni_b
                            )
                        cand_size.append(len(selected))
                        cand_success.append(int(sr))
                        cand_score.append(float(ss))

                last_size = cand_size[-1]
                last_success = cand_success[-1]
                last_score = cand_score[-1]

                # "best": largest set among constraint-satisfying candidates;
                # if none satisfy, the largest set overall (best_success=0).
                succ_idx = [i for i, s in enumerate(cand_success) if s == 1]
                if succ_idx:
                    best_idx = max(succ_idx, key=lambda i: cand_size[i])
                    best_success = 1
                else:
                    best_idx = int(np.argmax(cand_size)) if cand_size else 0
                    best_success = 0
                best_size = cand_size[best_idx] if cand_size else 0
                best_score = cand_score[best_idx] if cand_score else 0.0

                def _drop(sz):
                    return float((gt_size - sz) / gt_size * 100) if gt_size > 0 else 0.0


                cond_label = ConditionType(condition_type[b].item()).label
                self._consistency_outputs.setdefault(split, []).append({
                    "idx":                int(real_batch_idx[b]),
                    "gt_size":            float(gt_size),
                    "best_size":          float(best_size),
                    "last_size":          float(last_size),
                    "best_drop":          _drop(best_size),
                    "last_drop":          _drop(last_size),
                    "success_rate":       float(last_success),
                    "best_success_rate":  float(best_success),
                    "success_score":      float(last_score),
                    "best_success_score": float(best_score),
                    "cond_label":         cond_label,
                    "all_greedy_time":    float(sample_time_per_inst),
                })

    # ------------------------------------------------------------------
    # Metric flush (MIS: size↑ / drop↓ / constraint success)
    # ------------------------------------------------------------------
    def _flush_consistency_metrics(self, split: str):
        outputs = self._consistency_outputs.pop(split, [])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, outputs)
            all_outputs = [item for rank_out in gathered for item in rank_out]
        else:
            all_outputs = outputs
        if not all_outputs:
            return
        self._dump_test_records(split, all_outputs)

        def mean(key):
            return float(np.mean([o[key] for o in all_outputs]))

        metrics = {
            f"{split}/gt_size":          mean("gt_size"),
            f"{split}/size":             mean("best_size"),
            f"{split}/last_size":        mean("last_size"),
            f"{split}/greedy_drop":      mean("best_drop"),
            f"{split}/last_greedy_drop": mean("last_drop"),
            f"{split}_command/success_greedy":            mean("success_rate"),
            f"{split}_command/best_success_greedy":       mean("best_success_rate"),
            f"{split}_command/success_score_greedy":      mean("success_score"),
            f"{split}_command/best_success_score_greedy": mean("best_success_score"),
            f"{split}/all_greedy_time":  mean("all_greedy_time"),
        }

        # Per-condition breakdown.
        by_cond: dict[str, list] = {}
        for o in all_outputs:
            by_cond.setdefault(o["cond_label"], []).append(o)
        for label, cond_outputs in by_cond.items():
            metrics[f"{split}_{label}/count"] = float(len(cond_outputs))
            metrics[f"{split}_{label}/success_rate"] = float(
                np.mean([o["success_rate"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/best_success_rate"] = float(
                np.mean([o["best_success_rate"] for o in cond_outputs])
            )
            # Per-condition size / drop / runtime over ALL instances of this
            # condition (unrestricted by constraint satisfaction). Mirrors the
            # global f"{split}/..." block so each condition reports its own
            # gt_size, achieved set size, drop, and per-instance sampling time.
            metrics[f"{split}_{label}/gt_size"] = float(
                np.mean([o["gt_size"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/size"] = float(
                np.mean([o["best_size"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_size"] = float(
                np.mean([o["last_size"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/greedy_drop"] = float(
                np.mean([o["best_drop"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_greedy_drop"] = float(
                np.mean([o["last_drop"] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/all_greedy_time"] = float(
                np.mean([o["all_greedy_time"] for o in cond_outputs])
            )
            success_cond = [o for o in cond_outputs if o["success_rate"] == 1.0]
            best_success_cond = [o for o in cond_outputs if o["best_success_rate"] == 1.0]
            if success_cond:
                metrics[f"{split}_{label}/success_greedy_drop"] = float(
                    np.mean([o["last_drop"] for o in success_cond])
                )
                # Achieved set size restricted to constraint-satisfying instances.
                metrics[f"{split}_{label}/success_size"] = float(
                    np.mean([o["last_size"] for o in success_cond])
                )
                # Same value, named like TSP/CVRP's successful_tour_length.
                metrics[f"{split}_{label}/successful_size"] = metrics[
                    f"{split}_{label}/success_size"]
            if best_success_cond:
                metrics[f"{split}_{label}/best_success_greedy_drop"] = float(
                    np.mean([o["best_drop"] for o in best_success_cond])
                )
                metrics[f"{split}_{label}/best_success_size"] = float(
                    np.mean([o["best_size"] for o in best_success_cond])
                )

        success_outputs = [o for o in all_outputs if o["success_rate"] == 1.0]
        best_success_outputs = [o for o in all_outputs if o["best_success_rate"] == 1.0]
        if success_outputs:
            metrics[f"{split}/success_greedy_drop"] = float(
                np.mean([o["last_drop"] for o in success_outputs])
            )
            metrics[f"{split}/success_size"] = float(
                np.mean([o["last_size"] for o in success_outputs])
            )
            metrics[f"{split}/successful_size"] = metrics[f"{split}/success_size"]
        if best_success_outputs:
            metrics[f"{split}/best_success_greedy_drop"] = float(
                np.mean([o["best_drop"] for o in best_success_outputs])
            )
            metrics[f"{split}/best_success_size"] = float(
                np.mean([o["best_size"] for o in best_success_outputs])
            )

        for k, v in metrics.items():
            self.log(k, float(v), sync_dist=True)

        self._flush_mis_uncond_diag(split)

        self.log_dict(
            {
                f"{split}_command_success_greedy": metrics[f"{split}_command/success_greedy"],
                f"{split}_size": metrics[f"{split}/size"],
            },
            prog_bar=True, logger=False, sync_dist=True,
        )

    def _flush_mis_uncond_diag(self, split: str):
        """Aggregate --mis_uncond_diagnostic records (no-op unless the flag is on).

        Logs, for the standard/unconditional group:
          * {split}_standard/p_first_mean / _frac_above_alpha — first-step prob level,
          * {split}_standard/p_first_auc — AUC of first-step probs vs GT-MIS
            membership (rank quality; ~0.5 ⇒ the model's ordering is uninformative),
          * {split}_standard/greedy_baseline_drop — model-free greedy-MIS gap,
          * {split}_standard/model_minus_greedy_drop — model gap minus greedy gap
            (~0 ⇒ the unconditional output is decoupled from the model).
        """
        diag_local = (
            getattr(self, "_mis_uncond_diag", {}).pop(split, [])
            if hasattr(self, "_mis_uncond_diag") else []
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, diag_local)
            diag_all = [item for rank_out in gathered for item in rank_out]
        else:
            diag_all = diag_local
        if not diag_all:
            return

        def dmean(key):
            vals = [
                d[key] for d in diag_all
                if key in d and not (isinstance(d[key], float) and np.isnan(d[key]))
            ]
            return float(np.mean(vals)) if vals else float("nan")

        greedy = dmean("greedy_drop")
        model_drop = dmean("model_best_drop")
        diag_metrics = {
            f"{split}_standard/p_first_mean":            dmean("p_first_mean"),
            f"{split}_standard/p_first_frac_above_alpha": dmean("p_first_frac_above_alpha"),
            f"{split}_standard/p_first_auc":             dmean("p_first_auc"),
            # AUC over non-leaked nodes given a 50%-correct partial MIS. If this
            # is ~0.5 the uncond head is graph-decoupled even with a head start
            # (objective collapse); if it's >> 0.5 while p_first_auc ~ 0.5 the
            # problem is bootstrapping from the empty initial state.
            f"{split}_standard/tf_partial_auc":          dmean("tf_partial_auc"),
            f"{split}_standard/greedy_baseline_drop":    greedy,
            f"{split}_standard/model_minus_greedy_drop": float(model_drop - greedy),
        }
        # Per-corruption-level teacher-forced probes (keep fraction sweep):
        # the eval-side free-prob/AUC-vs-corruption curve, comparable to the
        # training calib_*_t* curve. keep=0.00 is the empty NAE start.
        tf_keys = sorted({
            k for d in diag_all for k in d
            if k.startswith(("tf_auc_k", "tf_free_prob_k", "tf_neg_prob_k"))
        })
        for k in tf_keys:
            diag_metrics[f"{split}_standard/{k}"] = dmean(k)
        for k, v in diag_metrics.items():
            self.log(k, float(v), sync_dist=True)

    # MIS produces no route figures / coordinate scales; the inherited
    # on_*_epoch_end call _flush_consistency_metrics (overridden above) plus
    # _log_success_drops, which is a no-op when _success_drops is unpopulated.


__all__ = ["MISModel", "mis_bce_loss"]
