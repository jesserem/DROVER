"""
CVRP variant of `tsp_model_language.TSPModel`.

Currently supports **only `--mode dfm`** (DeFoG-style discrete flow matching);
all other diffusion modes raise `NotImplementedError`. Everything that is
problem-agnostic — `__init__` body, `configure_model` (which already branches
on `args.problem_type == 'cvrp'` to pick `CvrpTmEncoder`), `forward`, the DFM
training-step bodies, optimiser construction, EMA wiring, epoch hooks, and
the consistency-metric flush — is inherited unchanged from `TSPModel`. The
only override here is the evaluation step, which swaps the TSP heatmap-
decoder + cost evaluator for the CVRP equivalents that respect vehicle
capacity and the 3-channel feature layout `(coords_x, coords_y, demand_norm)`.

Decoder note: the dataloader normalises `demand /= capacity`, so the third
feature channel is already on the [0, 1] scale and we can call
`merge_cvrp_routes` / `CVRPEvaluator` with `capacity=1.0` and
`demands=features[..., 2]`. The original capacity is never needed at eval
time; the cython solver enforces the `<= capacity` constraint via the same
ratio.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from drover.models.tsp_model import TSPModel
from drover.conditions.condition_type import ConditionType
from drover.decoding.cvrp_nexco import nexco_state_diagnostics, nexco_decode_final_state, NEXCO_DIAG_KEYS
from drover.conditions.cvrp import _is_cvrp_type, eval_cvrp_cond
from drover.decoding.cvrp import CVRPEvaluator, cvrp_align_direction
from drover.conditions.tsp import eval_cond
from typing import List


# Keys for the per-instance heatmap-quality diagnostics. Used in eval and in
# _flush_consistency_metrics for global + per-condition aggregation.
DIAG_KEYS = [
    "diag_top1_acc",
    "diag_top2_acc",
    "diag_boundary_cc_mass",
    "diag_interior_cc_mass",
    "diag_depot_col_mean",
    "diag_depot_col_max",
    "diag_entropy",
    # Depot-column-specific p accuracy (parallel to the cust-cust top-1
    # metrics above). See `depot_column_p_metrics` in
    # utils.lang_guided_nexco_diffusion for definitions.
    "diag_depot_top1_acc",
    "diag_depot_topK_acc",
    "diag_depot_col_gt_mean",
    "diag_depot_col_neg_mean",
    "diag_depot_col_gap",
]


class CVRPModel(TSPModel):
    """CVRP LightningModule. DFM-only for now."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, param_args):
        mode = getattr(param_args, "mode", None)
        if mode != "dfm" and mode != "nexco":
            raise NotImplementedError(
                f"CVRPModel currently only supports --mode dfm or --mode nexco; got mode={mode!r}."
            )
        if getattr(param_args, "problem_type", "tsp") != "cvrp":
            raise ValueError(
                "CVRPModel requires --problem_type cvrp."
            )

        # Hyperparameter persistence: handled by TSPModel.__init__ via
        # self.save_hyperparameters(vars(param_args)). Every CVRP checkpoint
        # therefore carries the full CLI config under `hyper_parameters` (and
        # in the logger's hparams.yaml) — no extra call needed here.
        super().__init__(param_args)

    # ------------------------------------------------------------------
    # Training dispatch — narrowed to DFM only
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        return self._nexco_training_step_new_network(batch, batch_idx)

    # ------------------------------------------------------------------
    # Eval dispatch — single CVRP path
    # ------------------------------------------------------------------
    def test_step(self, batch, batch_idx, split="test"):
        return self._nexco_test_step_cvrp(batch, batch_idx, split)

    # ------------------------------------------------------------------
    # CVRP-specific helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _split_features(feats_b: np.ndarray):
        """(V, 3) -> ((V, 2) coords float64, (V,) demand_norm float64)."""
        np_points_2d = feats_b[:, :2].astype(np.float64, copy=False)
        demands_norm = feats_b[:, 2].astype(np.float64, copy=False)
        return np_points_2d, demands_norm

    @staticmethod
    def _trim_depot_padding(route: np.ndarray) -> np.ndarray:
        """Strip pad entries, keeping exactly one closing depot.

        Handles both pad conventions: trailing depot-pad zeros (our preparse)
        and "-1" sentinels (ML4CO fixed-width route padding, present on
        STANDARD/CondType-1 lines of the relabeled CVRP files). A -1 left in
        the route would wrap to node V-1 in the evaluator's distance-matrix
        indexing and corrupt gt_cost / the val gap.
        """
        arr = np.asarray(route, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            return arr
        arr = arr[arr >= 0]
        nz = np.nonzero(arr > 0)[0]
        if nz.size == 0:
            return np.asarray([0, 0], dtype=np.int64)
        last = int(nz[-1])
        out = arr[: last + 2]
        if out[-1] != 0:
            # Closing depot lost to padding — restore it so the return leg
            # is counted.
            out = np.append(out, 0)
        return np.asarray(out, dtype=np.int64)

    @staticmethod
    def _eval_cond_dispatch(route: Sequence[int], cond_text, ct, node_idx=None):
        """Pick CVRP vs TSP constraint evaluator based on ConditionType.

        ``node_idx`` is this instance's raw NodeIdx (customer labels, depot
        excluded — exactly what relabel.py emits and what eval_cvrp_cond /
        eval_cond expect). None ⇒ legacy (no relabel)."""
        ct_val = ct.item() if hasattr(ct, "item") else int(ct)
        if _is_cvrp_type(ct_val):
            return eval_cvrp_cond(route, cond_text, ct_val, node_idx=node_idx)
        return eval_cond(route, cond_text, ct_val, node_idx=node_idx)

    def _prep_net_node_idx(self, node_idx):
        """CVRP: v_input row 0 is the depot (no label). Prepend a depot slot
        id (0) so the NodeIdx labels align with the depot+customers rows.
        None ⇒ legacy canonical ids."""
        if node_idx is None:
            return None
        depot = node_idx.new_zeros((node_idx.shape[0], 1))
        return torch.cat([depot, node_idx], dim=1)


    # ------------------------------------------------------------------
    # Eval step — adapted from TSPModel._consistency_test_step
    # ------------------------------------------------------------------

    def _nexco_test_step_cvrp(self, batch, batch_idx, split: str = "test"):
        """NEXCO-specific CVRP test step. See module docstring for design notes.
    
        This is a free function written to be called as
        ``_nexco_test_step_cvrp(self, batch, ...)`` so it can be imported and
        bound without having to subclass; alternatively, copy the body into
        ``CVRPModel`` directly.
        """
        device = batch[1].device
        (real_batch_idx, points, adj_matrix, gt_tour, cond_input,
        condition_type, raw_cond, extra_str, node_idx) = batch

        V = points.shape[1]
        P = self.args.parallel_sampling

        is_uncond_mask = (condition_type == ConditionType.STANDARD.value)
        # --learned_embeddings substitution (see TSPModel._consistency_test_step).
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
            points_g = points[group_idx]
            adj_matrix_g = adj_matrix[group_idx]

            # NEXCO: do NOT pre-repeat by P. diffusion.sample handles the
            # post-encode replication so the text encoder runs once per
            # instance (not P times). The network's _node_embeddings
            # auto-tiles node_idx by 2 to match the cfg cond+uncond block
            # built inside encode_text, so node_idx at size Bg is correct.
            if node_idx is not None:
                ni_g = node_idx[group_idx]
                self._set_net_node_idx(ni_g)
            else:
                self._set_net_node_idx(None)

            if group_label == "uncond":
                cond_g = (
                    pooled[group_idx].to(device),
                    tokens[group_idx].to(device),
                    mask[group_idx].to(device),
                )
                gamma0, gammat = 0, 0
            else:
                cond_g = (
                    pooled[group_idx].to(device),
                    tokens[group_idx].to(device),
                    mask[group_idx].to(device),
                )
                gamma0 = self.gamma0
                gammat = self.gammaT

            # ── Run NAE; keep ONLY the final state of each sequential sample. ──
            # NEXCO trajectories are monotone — intermediate states are not
            # independent samples and don't belong in the candidate pool.
            final_states_seq: List[torch.Tensor] = []
            # When --debug_nexco or --show_denoinising is on, also retain
            # the full per-step history for the per-instance figures.
            return_log_dict = bool(getattr(self.args, "return_log_dict", False))
            log_dict: dict = {}
            t0_sample = time.time()
            with torch.no_grad():
                for _ in range(self.args.sequential_sampling):
                    # NAE starts from x_1 = 0 regardless of `xt`. Pass zeros at
                    # the un-repeated size; sample() replicates internally when
                    # parallel_sampling > 1.
                    xt = torch.zeros_like(adj_matrix_g, dtype=torch.long)

                    demands_norm_g = points_g[..., 2]
                    K_per_inst = demands_norm_g.sum(dim=-1).ceil().clamp(min=1.0)

                    sample_kwargs = dict(
                        model=self.inference_model,
                        xt=xt,
                        v=points_g,
                        inference_step=self.args.inference_diffusion_steps,
                        inference_schedule=self.args.inference_schedule,
                        device=device,
                        cond=cond_g,
                        uncond=self.uncond_embeddings,
                        gamma0=gamma0,
                        gammaT=gammat,
                        K_prior=K_per_inst,
                        return_log_dict=return_log_dict,
                        adj_matrix=adj_matrix_g,  # for diagnostics; ignored if not supported by the model
                        parallel_sampling=P,
                        stochastic_tau=float(getattr(self.args, "nexco_stochastic_tau", 0.2)),
                    )

                    sample_out = self.diffusion.sample(**sample_kwargs)
                    if return_log_dict:
                        xt_history, log_dict = sample_out
                    else:
                        xt_history = sample_out
                        log_dict = {}
                    T_steps = self.args.inference_diffusion_steps
                    xt_history = xt_history.reshape(T_steps, Bg * P, V, V)
                    final_state_seq = xt_history[-1].float().cpu()
                    final_states_seq.append(final_state_seq)


            # Per-group diffusion-sampling wall time, amortized per instance.
            sample_time_per_inst = (time.time() - t0_sample) / max(Bg, 1)

            # ── Per-instance decode + scoring ──
            for gi, b in enumerate(group_idx.tolist()):
                feats_b = points[b].cpu().numpy()
                np_points_2d, demands_norm = self._split_features(feats_b)
                np_gt_route_b = self._trim_depot_padding(gt_tour[b].cpu().numpy())

                cvrp_solver = CVRPEvaluator(np_points_2d, demands=demands_norm, capacity=1.0)
                gt_cost = cvrp_solver.evaluate(np_gt_route_b)

                candidate_routes: List[np.ndarray] = []
                decode_paths: List[str] = []

                for final_states in final_states_seq:
                    # final_states: (Bg*P, V, V) → slice instance gi's P samples.
                    states_b = final_states.reshape(Bg, P, V, V)[gi]  # (P, V, V)
                    for p_idx in range(P):
                        state_np = states_b[p_idx].numpy()
                        flat_route, decode_path = nexco_decode_final_state(
                            final_state=state_np,
                            points=np_points_2d,
                            demands=demands_norm,
                            capacity=1.0,
                            depot_idx=0,
                            no_dist_div=getattr(self.args, "no_dist_div", False),
                        )
                        candidate_routes.append(flat_route)
                        decode_paths.append(decode_path)

                # Diagnostics on the *first* parallel sample of the *last*
                # sequential sample — the same convention as the DFM eval.
                final_state_diag = final_states_seq[-1].reshape(Bg, P, V, V)[gi, 0]
                gt_adj_t = adj_matrix[b].cpu()
                # Was the fallback used for the matching candidate?
                #   sequential index = -1 (last)        → -P offset from end of decode_paths
                #   parallel index   =  0 (first)       → -P (the first one in that block)
                used_fallback_first = (decode_paths[-P] == "fallback") if P >= 1 else False
                diag_metrics = nexco_state_diagnostics(
                    final_state_diag, gt_adj_t, used_fallback_first
                )

                all_costs = [cvrp_solver.evaluate(r) for r in candidate_routes]
                arg_min = int(np.argmin(all_costs))
                last_cost = float(all_costs[-1])
                fallback_rate = float(np.mean([d == "fallback" for d in decode_paths]))
                if fallback_rate > 0:
                    print(f"Instance {b}: fallback_rate={fallback_rate:.2f}")

                # ── 2-opt refinement (standard / uncond condition only) ──
                # Refine every candidate route via the C++ kernel; capacity is
                # enforced inside the kernel. Skipped for conditional instances
                # because constraint satisfaction (especially ordering / depot-
                # adjacency constraints) can flip when the route is rewritten.
                two_opt_iters_cfg = int(getattr(
                    self.args, 'two_opt_iterations', 0))
                two_opt_time = 0.0
                two_opt_best_cost_reduction = 0.0
                two_opt_last_cost_reduction = 0.0
                pre_two_opt_best_cost = float(all_costs[arg_min])
                pre_two_opt_last_cost = last_cost
                two_opt_applied = (
                    two_opt_iters_cfg > 0 and bool(is_uncond_mask[b])
                )
                if two_opt_applied:
                    from drover.diffusion.projections.two_opt import (
                        two_opt_cvrp_batch,
                    )
                    t0 = time.time()
                    candidate_routes, _ = two_opt_cvrp_batch(
                        np_points_2d, demands_norm, candidate_routes,
                        depot_idx=0,
                        capacity=1.0,
                        max_iters=two_opt_iters_cfg,
                    )
                    two_opt_time = time.time() - t0
                    all_costs = [
                        cvrp_solver.evaluate(r) for r in candidate_routes
                    ]
                    arg_min = int(np.argmin(all_costs))
                    last_cost = float(all_costs[-1])
                    two_opt_best_cost_reduction = (
                        pre_two_opt_best_cost - float(all_costs[arg_min])
                    )
                    two_opt_last_cost_reduction = (
                        pre_two_opt_last_cost - last_cost
                    )

                # Constraint satisfaction. With P > 1 we evaluate every
                # candidate so the aggregate metric becomes "lowest gap among
                # candidates that satisfied the command" (per the user's
                # spec). When no candidate satisfies we fall back to the
                # global cost-minimum candidate; the instance still counts as
                # a failure for success_rate.
                if is_uncond_mask[b]:
                    cand_success = [1] * len(candidate_routes)
                    cand_score   = [1.0] * len(candidate_routes)
                    success_rate = 1
                    success_score = 1.0
                else:
                    cond_b = (extra_str[b],)
                    ct_b = condition_type[b]
                    ct_val = int(ct_b.item() if hasattr(ct_b, "item") else ct_b)
                    ni_b = None if node_idx is None else node_idx[b].tolist()
                    cand_success: list[int] = []
                    cand_score: list[float] = []
                    for r in candidate_routes:
                        r_aligned = cvrp_align_direction(
                            r, ct_val, extra_str[b], node_idx=ni_b
                        )
                        sr, ss = self._eval_cond_dispatch(
                            list(r_aligned), cond_b, ct_b, node_idx=ni_b
                        )
                        cand_success.append(int(sr))
                        cand_score.append(float(ss))
                    success_rate  = cand_success[-1]
                    success_score = cand_score[-1]

                # Per-instance aggregation across the (sequential * P) candidates.
                # best_success_rate := 1 if ANY candidate satisfied the command.
                # best_cost := lowest cost among satisfying candidates; if
                # none satisfied, fall back to the global cost-minimum.
                succ_idx = [i for i, s in enumerate(cand_success) if s == 1]
                if succ_idx:
                    best_idx = min(succ_idx, key=lambda i: all_costs[i])
                    best_success_rate = 1
                else:
                    best_idx = arg_min
                    best_success_rate = 0
                best_cost = float(all_costs[best_idx])
                best_success_score = float(cand_score[best_idx])

                cond_label = ConditionType(condition_type[b].item()).label

                self._maybe_save_route_figure(
                    problem='cvrp',
                    split=split,
                    np_points=np_points_2d,
                    route=candidate_routes[-1],
                    raw_cond=raw_cond[b] if b < len(raw_cond) else "",
                    cond_label=cond_label,
                    instance_id=real_batch_idx[b],
                    demands=demands_norm,
                    success=None if is_uncond_mask[b] else success_rate,
                    success_score=None if is_uncond_mask[b] else success_score,
                )


                scale_b = self._get_coord_scale(split, real_batch_idx[b])
                out_record = {
                    'idx':                int(real_batch_idx[b]),
                    'instance_name':      self._get_instance_name(split, real_batch_idx[b]),
                    'num_nodes':          int(V),
                    'num_customers':      int(V - 1),
                    "gt_cost":            float(gt_cost),
                    "best_greedy_cost":   best_cost,
                    "last_greedy_cost":   last_cost,
                    "last_drop":          float((last_cost - gt_cost) / gt_cost * 100),
                    "best_drop":          float((best_cost - gt_cost) / gt_cost * 100),
                    "success_rate":       float(success_rate),
                    "best_success_rate":  float(best_success_rate),
                    "success_score":      float(success_score),
                    "best_success_score": float(best_success_score),
                    "cond_label":         cond_label,
                    "all_greedy_time":    float(sample_time_per_inst + two_opt_time),
                    "fallback_rate":      fallback_rate,
                    # Unnormalized (original coord-unit) costs. Equal to the
                    # normalized counterparts when --coord_normalize='none'.
                    "gt_cost_raw":          float(gt_cost * scale_b),
                    "best_greedy_cost_raw": float(best_cost * scale_b),
                    "last_greedy_cost_raw": float(last_cost * scale_b),
                    "coord_scale":          float(scale_b),
                    **diag_metrics,
                    **log_dict,  # includes any model-specific diagnostics returned by sample()
                }
                if two_opt_applied:
                    pre_best_drop = (
                        float((pre_two_opt_best_cost - gt_cost) / gt_cost * 100)
                        if gt_cost > 0 else 0.0
                    )
                    pre_last_drop = (
                        float((pre_two_opt_last_cost - gt_cost) / gt_cost * 100)
                        if gt_cost > 0 else 0.0
                    )
                    out_record.update({
                        "two_opt_time":                 float(two_opt_time),
                        "two_opt_pre_best_cost":        float(pre_two_opt_best_cost),
                        "two_opt_pre_last_cost":        float(pre_two_opt_last_cost),
                        "two_opt_best_cost_reduction":  float(two_opt_best_cost_reduction),
                        "two_opt_last_cost_reduction":  float(two_opt_last_cost_reduction),
                        # Pre / post 2-opt gaps as percentage points of GT cost,
                        # so they line up with `best_drop` / `last_drop`. The
                        # *_post_* fields duplicate `best_drop`/`last_drop` for
                        # the refined subset, which lets the aggregator compute
                        # an apples-to-apples average over the same instances.
                        "two_opt_pre_best_drop":        pre_best_drop,
                        "two_opt_pre_last_drop":        pre_last_drop,
                        "two_opt_post_best_drop":       float((best_cost - gt_cost) / gt_cost * 100) if gt_cost > 0 else 0.0,
                        "two_opt_post_last_drop":       float((last_cost - gt_cost) / gt_cost * 100) if gt_cost > 0 else 0.0,
                        # Reduction expressed as percentage points of GT cost,
                        # so it's directly comparable to `best_drop` etc.
                        "two_opt_best_drop_reduction":
                            float(two_opt_best_cost_reduction / gt_cost * 100) if gt_cost > 0 else 0.0,
                        "two_opt_last_drop_reduction":
                            float(two_opt_last_cost_reduction / gt_cost * 100) if gt_cost > 0 else 0.0,
                    })
                self._consistency_outputs.setdefault(split, []).append(out_record)

    def _flush_consistency_metrics(self, split: str):
        """Gather per-step results from all ranks, compute epoch metrics, log on every rank."""


        outputs = self._consistency_outputs.pop(split, [])

        # ALL ranks must participate in the collective regardless of local output count.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, outputs)
            all_outputs = [item for rank_out in gathered for item in rank_out]
        else:
            all_outputs = outputs

        if not all_outputs:
            return

        # Per-instance benchmark CSVs (TSPLIB / CVRPLIB splits tagged with NAME).
        # Gap columns average the successful samples only (cf. the
        # success_greedy_drop metrics below); the penalized gap charges
        # failed samples 100.  See TSPModel._export_instance_results.
        self._export_instance_results(split, all_outputs)
        self._dump_test_records(split, all_outputs)

        def mean(key):
            return float(np.mean([o[key] for o in all_outputs]))

        def mean_if_present(key):
            vals = [o[key] for o in all_outputs if key in o]
            return float(np.mean(vals)) if vals else None

        metrics = {
            f"{split}/gt_cost":               mean('gt_cost'),
            f"{split}/greedy_cost":           mean('best_greedy_cost'),
            f"{split}/last_greedy_cost":      mean('last_greedy_cost'),
            f"{split}/greedy_drop":           mean('best_drop'),
            f"{split}/last_greedy_drop":      mean('last_drop'),
            f"{split}_command/success_greedy":            mean('success_rate'),
            f"{split}_command/best_success_greedy":       mean('best_success_rate'),
            f"{split}_command/success_score_greedy":      mean('success_score'),
            f"{split}_command/best_success_score_greedy": mean('best_success_score'),
            f"{split}/all_greedy_time": mean('all_greedy_time'),
        }
        # Unnormalized (original coord-unit) costs. Equal to the normalized
        # counterparts when --coord_normalize='none'.
        for raw_key, dst_key in [
            ('gt_cost_raw',          f"{split}/gt_cost_raw"),
            ('best_greedy_cost_raw', f"{split}/greedy_cost_raw"),
            ('last_greedy_cost_raw', f"{split}/last_greedy_cost_raw"),
            ('coord_scale',          f"{split}/coord_scale"),
        ]:
            v = mean_if_present(raw_key)
            if v is not None:
                metrics[dst_key] = v

        # ── NEW: per-instance heatmap diagnostics, aggregated GLOBALLY ──
        # Only present in CVRP test outputs; gracefully no-op for TSP.
        # Collect keys from ALL outputs (not just [0]) because NAE's batch-level
        # early-stop yields a variable number of `infer_calib/..._step{k}` keys.
        diag_keys_present: set[str] = set()
        for o in all_outputs:
            for k in o:
                if (k.startswith("diag_") or k.startswith("infer_calib/")
                        or k == "fallback_rate"
                        or k.startswith("two_opt_")):
                    diag_keys_present.add(k)
        for key in diag_keys_present:
            vals = [o[key] for o in all_outputs if key in o]
            if not vals:
                continue
            # `two_opt_time` is a wall-clock duration — sum it instead of
            # averaging so the value is interpretable as total refinement
            # time across the split (matches the TSP aggregator).
            if key == "two_opt_time":
                metrics[f"{split}/{key}"] = float(np.sum(vals))
            else:
                metrics[f"{split}/{key}"] = float(np.mean(vals))

        # Per-condition-type breakdowns.
        by_cond: dict[str, list] = {}
        for o in all_outputs:
            by_cond.setdefault(o['cond_label'], []).append(o)
        for label, cond_outputs in by_cond.items():
            metrics[f"{split}_{label}/count"] = float(len(cond_outputs))
            metrics[f"{split}_{label}/success_rate"] = float(
                np.mean([o['success_rate'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/best_success_rate"] = float(
                np.mean([o['best_success_rate'] for o in cond_outputs])
            )
            # Per-condition cost / drop / runtime over ALL instances of this
            # condition (unrestricted by constraint satisfaction). Mirrors the
            # global f"{split}/..." block so each condition reports its own
            # gt_cost, achieved cost, gap, and per-instance sampling time.
            metrics[f"{split}_{label}/gt_cost"] = float(
                np.mean([o['gt_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/greedy_cost"] = float(
                np.mean([o['best_greedy_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_greedy_cost"] = float(
                np.mean([o['last_greedy_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/greedy_drop"] = float(
                np.mean([o['best_drop'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_greedy_drop"] = float(
                np.mean([o['last_drop'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/all_greedy_time"] = float(
                np.mean([o['all_greedy_time'] for o in cond_outputs])
            )
            # Unnormalized (original coord-unit) per-condition costs, when present.
            for raw_key, dst_key in [
                ('gt_cost_raw',          f"{split}_{label}/gt_cost_raw"),
                ('best_greedy_cost_raw', f"{split}_{label}/greedy_cost_raw"),
                ('last_greedy_cost_raw', f"{split}_{label}/last_greedy_cost_raw"),
            ]:
                raw_vals = [o[raw_key] for o in cond_outputs if raw_key in o]
                if raw_vals:
                    metrics[dst_key] = float(np.mean(raw_vals))
            success_cond = [o for o in cond_outputs if o['success_rate'] == 1.0]
            best_success_cond = [o for o in cond_outputs if o['best_success_rate'] == 1.0]
            if success_cond:
                metrics[f"{split}_{label}/success_greedy_drop"] = float(
                    np.mean([o['last_drop'] for o in success_cond])
                )
                # Achieved cost restricted to constraint-satisfying instances.
                metrics[f"{split}_{label}/success_greedy_cost"] = float(
                    np.mean([o['last_greedy_cost'] for o in success_cond])
                )
                # Same, as tour length in original coord units (the cost
                # above is in normalized units under --coord_normalize).
                raw_vals = [o['last_greedy_cost_raw']
                            for o in success_cond if 'last_greedy_cost_raw' in o]
                if raw_vals:
                    metrics[f"{split}_{label}/successful_tour_length"] = float(
                        np.mean(raw_vals))
            if best_success_cond:
                metrics[f"{split}_{label}/best_success_greedy_drop"] = float(
                    np.mean([o['best_drop'] for o in best_success_cond])
                )
                metrics[f"{split}_{label}/best_success_greedy_cost"] = float(
                    np.mean([o['best_greedy_cost'] for o in best_success_cond])
                )
            # ── NEW: per-instance heatmap diagnostics, aggregated PER CONDITION ──
            # Same any-output-may-have-it semantics as the global aggregation.
            for key in diag_keys_present:
                vals = [o[key] for o in cond_outputs if key in o]
                if not vals:
                    continue
                if key == "two_opt_time":
                    metrics[f"{split}_{label}/{key}"] = float(np.sum(vals))
                else:
                    metrics[f"{split}_{label}/{key}"] = float(np.mean(vals))

        # Drop restricted to examples where the constraint was satisfied.
        success_outputs = [o for o in all_outputs if o['success_rate'] == 1.0]
        best_success_outputs = [o for o in all_outputs if o['best_success_rate'] == 1.0]
        if success_outputs:
            metrics[f"{split}/success_greedy_drop"] = float(
                np.mean([o['last_drop'] for o in success_outputs])
            )
            metrics[f"{split}/success_greedy_cost"] = float(
                np.mean([o['last_greedy_cost'] for o in success_outputs])
            )
            raw_vals = [o['last_greedy_cost_raw']
                        for o in success_outputs if 'last_greedy_cost_raw' in o]
            if raw_vals:
                metrics[f"{split}/successful_tour_length"] = float(
                    np.mean(raw_vals))
        if best_success_outputs:
            metrics[f"{split}/best_success_greedy_drop"] = float(
                np.mean([o['best_drop'] for o in best_success_outputs])
            )
            metrics[f"{split}/best_success_greedy_cost"] = float(
                np.mean([o['best_greedy_cost'] for o in best_success_outputs])
            )

        for k, v in metrics.items():
            self.log(k, float(v), sync_dist=True)

        final_log_values = {
            f"{split}_command_success_greedy" : metrics[f"{split}_command/success_greedy"],
            f"{split}_success_greedy_drop": metrics.get(f"{split}/success_greedy_drop", 0.0),
        }
        self.log_dict(
            final_log_values,
            prog_bar=True, logger=False, sync_dist=True,
        )

__all__ = [
    "CVRPModel",
    "DIAG_KEYS",
    "NEXCO_DIAG_KEYS",
    "nexco_decode_final_state",
    "nexco_state_diagnostics",
]
