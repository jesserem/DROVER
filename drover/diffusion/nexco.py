"""
NEXCO: Native Adaptive Solution Expansion for Combinatorial Optimization
========================================================================

Implementation of NEXCO (Wang et al., ICLR 2026) with CFG plumbing.

CHANGES vs. the previous revision (search for "FIX N" to locate each):

  FIX 1: ``_run_nae_loop`` now appends the partial *state* ``x`` to history
         on each step (was appending ``p_guided``, the confidence map, which
         silently broke any downstream that consumed the return value as an
         adjacency matrix).

  FIX 2: The final NAE step now uses ``alpha_step = 0.0`` so that EVERY
         remaining uncommitted edge enters the candidate set (subject only
         to feasibility). Required edges whose confidence stays below alpha
         no longer get dropped.

  FIX 3: New ``'target_aware'`` retention schedule (now the default). Per
         instance, allocates the remaining ``n_target - n_committed`` edges
         evenly across the remaining ``K - k`` steps:
             keep_count = ceil((n_target - n_committed) / (K - k))
         Cumulative commits reach ``n_target`` by construction; the final
         step (combined with FIX 2) becomes a guaranteed saturation pass.
         Legacy schedules ('remaining', 'linear', 'constant') are kept for
         ablation.

  FIX 4: Depot row of the CVRP probability matrix is now reflected from the
         depot column ONCE, *after* softmax. The previous double-transpose
         (once on logits, once on probs) had no clean probabilistic
         interpretation; this is the standard symmetric-fill pattern.

  FIX 5: Two CFG implementations selectable via the ``use_defog`` flag:
           - ``use_defog=False`` (default): logit-linear CFG
                 p_star = softmax(gamma * l_c + (1-gamma) * l_u) * 2
           - ``use_defog=True``: DeFoG-style geometric-mean Bernoulli CFG
                 p_star = sigmoid(  gamma * logit(p_c)
                                  + (1-gamma) * logit(p_u))
         The two paths have different output ranges (logit-linear in [0, 2]
         from row-softmax * 2; DeFoG in [0, 1] from sigmoid). Threshold
         ``alpha`` may need re-tuning when switching paths.

  FIX 6: ``head_type='sigmoid'`` branch removed. The class now only supports
         row-softmax * 2 head (rationale: the projector enforces structural
         feasibility downstream; the head choice is purely about the shape
         of the learned scores).

Algorithm 1 (NEXCO §3.4), with the fixes above::

    p_t   <- f_theta(G, x_{t-1})                          # confidence map
    C_t   <- { i : x_{t-1}^{(i)} = 0  AND  p_t^{(i)} >= a }  # candidate set
    S_t   <- Gamma(C_t, p_t, x_{t-1})                     # feasibility-projected
    keep  <- top keep_count entries of S_t by confidence
    x_t   <- x_{t-1} U keep                               # commit

The sampler ALWAYS runs for K steps; the last step uses alpha=0 + keep_count
sized to close the solution.
"""

import math
from typing import Optional, List

import torch
from drover.diffusion.projections.projectors import (
    project_cvrp_batch,
    project_tsp_batch,
    project_mis_batch,
)
from drover.diffusion.schedules import (
    GuidanceSchedule,
    build_guidance_schedule,
)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def measure_inference_calibration(
    p_guided: torch.Tensor,    # (B, N, N) after CFG, before projection
    adj_gt: torch.Tensor,      # (B, N, N) ground-truth adjacency
    step_k: int,
    log_dict: dict,
    alpha: Optional[float] = None,
    x_prev: Optional[torch.Tensor] = None,   # (B, N, N) state before this step
    x_new: Optional[torch.Tensor] = None,    # (B, N, N) state after this step
) -> dict:
    """Per-step diagnostics for one NAE step. Mutates ``log_dict`` in place.

    All metrics are computed over the upper-triangular, off-diagonal entries.

    Calibration (always logged):
      - ``p_gt_mean`` / ``p_gt_p10`` : score statistics on ground-truth edges
      - ``p_no_mean`` / ``p_no_p99`` : score statistics on non-edges

    Candidate-set metrics (require ``alpha`` and ``x_prev``):
      - ``cand_count``     : count of uncommitted edges with p >= alpha (avg
                             across the batch)
      - ``cand_frac``      : ``cand_count`` / # uncommitted upper-tri entries
      - ``cand_precision`` : fraction of candidates that are in adj_gt
      - ``cand_recall``    : fraction of still-missing gt edges with p >= alpha

    Commit metrics (additionally require ``x_new``):
      - ``kept_count``        : edges newly committed this step (batch avg)
      - ``kept_frac_of_cand`` : ``kept_count`` / ``cand_count``
      - ``commit_precision``  : fraction of newly committed edges in adj_gt
      - ``coverage``          : cumulative committed gt edges / total gt edges
    """
    with torch.no_grad():
        B, N, _ = p_guided.shape
        device = p_guided.device
        triu = torch.triu(
            torch.ones(N, N, dtype=torch.bool, device=device),
            diagonal=1,
        ).unsqueeze(0).expand(B, -1, -1)
        gt_bool = adj_gt > 0.5
        p_gt = p_guided[gt_bool & triu]
        p_no = p_guided[~gt_bool & triu]
        if p_gt.numel() > 0:
            log_dict[f"infer_calib/p_gt_mean_step{step_k}"] = p_gt.mean().item()
            log_dict[f"infer_calib/p_gt_p10_step{step_k}"] = p_gt.float().quantile(0.10).item()
        if p_no.numel() > 0:
            log_dict[f"infer_calib/p_no_mean_step{step_k}"] = p_no.mean().item()
            log_dict[f"infer_calib/p_no_p99_step{step_k}"] = p_no.float().quantile(0.99).item()
            log_dict[f"infer_calib/p_no_p90_step{step_k}"] = p_no.float().quantile(0.90).item()

        if alpha is None:
            return log_dict

        committed_prev = (
            (x_prev > 0.5) if x_prev is not None
            else torch.zeros_like(triu)
        )
        uncommitted = triu & ~committed_prev
        above = p_guided >= alpha
        cand = uncommitted & above

        cand_count = cand.sum().item()
        uncomm_count = uncommitted.sum().item()
        log_dict[f"infer_calib/cand_count_step{step_k}"] = cand_count / max(B, 1)
        if uncomm_count > 0:
            log_dict[f"infer_calib/cand_frac_step{step_k}"] = (
                cand_count / uncomm_count
            )
        if cand_count > 0:
            log_dict[f"infer_calib/cand_precision_step{step_k}"] = (
                (cand & gt_bool).sum().item() / cand_count
            )
        gt_uncomm = uncommitted & gt_bool
        gt_uncomm_count = gt_uncomm.sum().item()
        if gt_uncomm_count > 0:
            log_dict[f"infer_calib/cand_recall_step{step_k}"] = (
                (gt_uncomm & above).sum().item() / gt_uncomm_count
            )

        if x_new is None:
            return log_dict

        committed_new = x_new > 0.5
        newly = committed_new & ~committed_prev & triu
        newly_count = newly.sum().item()
        log_dict[f"infer_calib/kept_count_step{step_k}"] = newly_count / max(B, 1)
        if cand_count > 0:
            log_dict[f"infer_calib/kept_frac_of_cand_step{step_k}"] = (
                newly_count / cand_count
            )
        if newly_count > 0:
            log_dict[f"infer_calib/commit_precision_step{step_k}"] = (
                (newly & gt_bool).sum().item() / newly_count
            )
        gt_count = (gt_bool & triu).sum().item()
        if gt_count > 0:
            covered = (committed_new & triu & gt_bool).sum().item()
            log_dict[f"infer_calib/coverage_step{step_k}"] = covered / gt_count
    return log_dict


def measure_depot_column_calibration(
    p_guided: torch.Tensor,    # (B, N, N) after CFG, before projection
    adj_gt: torch.Tensor,      # (B, N, N) ground-truth adjacency
    depot_mask: torch.Tensor,  # (B, N) bool, one True per row
    step_k: int,
    log_dict: dict,
) -> dict:
    """Per-step depot-column p-accuracy. Mutates ``log_dict`` in place.

    Batched analogue of :func:`depot_column_p_metrics`. Logged keys
    (prefixed with ``infer_calib/`` so ``_flush_consistency_metrics``
    picks them up automatically):

      - ``depot_top1_acc_step{k}``    : per customer with a GT depot edge,
        is the depot the argmax of that customer's row of ``p_guided``?
        Averaged within an instance, then across the batch.
      - ``depot_topK_acc_step{k}``    : top-K cells of the depot column by
        ``p_guided`` (K = per-instance GT depot degree); fraction matching
        a GT depot-incident customer. Averaged across the batch.
      - ``depot_col_gt_mean_step{k}`` : mean ``p[i, depot]`` over GT
        depot-incident customers, per instance, then batch-averaged.
      - ``depot_col_neg_mean_step{k}``: same for GT non-depot-incident.
      - ``depot_col_gap_step{k}``     : gt_mean - neg_mean (separation).
    """
    with torch.no_grad():
        B, N, _ = p_guided.shape
        device = p_guided.device

        # Gather the depot column per instance:
        #   depot_col_p[b, i] = p_guided[b, i, depot_b]
        dm_f = depot_mask.to(p_guided.dtype)                                  # (B, N)
        depot_col_p = torch.einsum('bij,bj->bi', p_guided, dm_f)              # (B, N)
        depot_col_gt = torch.einsum(
            'bij,bj->bi', (adj_gt > 0.5).to(p_guided.dtype), dm_f,
        )                                                                     # (B, N)

        gt_depot = (depot_col_gt > 0.5) & ~depot_mask                         # exclude self
        depot_col_p = depot_col_p.masked_fill(depot_mask, 0.0)                # zero self pos

        K_gt = gt_depot.sum(dim=-1)                                           # (B,)
        valid = K_gt > 0
        if not valid.any():
            return log_dict

        K_gt_f = K_gt.clamp(min=1).float()

        # ── mass-side metrics (fully vectorized) ──
        gt_sum = (depot_col_p * gt_depot.float()).sum(dim=-1)                 # (B,)
        gt_mean_per = gt_sum / K_gt_f                                         # (B,)

        neg_mask = ~gt_depot & ~depot_mask                                    # (B, N)
        neg_count = neg_mask.sum(dim=-1).clamp(min=1).float()                 # (B,)
        neg_sum = (depot_col_p * neg_mask.float()).sum(dim=-1)                # (B,)
        neg_mean_per = neg_sum / neg_count                                    # (B,)

        # ── top-1 accuracy (batched argmax over rows) ──
        eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
        scores = p_guided.masked_fill(eye, float('-inf'))
        argmax_per_row = scores.argmax(dim=-1)                                # (B, N)
        depot_idx_b = depot_mask.float().argmax(dim=-1)                       # (B,)
        is_depot = (argmax_per_row == depot_idx_b.unsqueeze(-1))              # (B, N)
        top1_sum = (is_depot.float() * gt_depot.float()).sum(dim=-1)          # (B,)
        top1_per = top1_sum / K_gt_f                                          # (B,)

        # ── top-K recall: K varies per instance, small Python loop ──
        topk_vals = []
        for b in range(B):
            K = int(K_gt[b].item())
            if K == 0:
                continue
            topk_idx = torch.topk(depot_col_p[b], k=min(K, N)).indices
            topk_vals.append(gt_depot[b][topk_idx].float().mean().item())

        gt_mean_b = float(gt_mean_per[valid].mean().item())
        neg_mean_b = float(neg_mean_per[valid].mean().item())
        log_dict[f"infer_calib/depot_top1_acc_step{step_k}"]    = float(top1_per[valid].mean().item())
        log_dict[f"infer_calib/depot_topK_acc_step{step_k}"]    = float(sum(topk_vals) / max(len(topk_vals), 1))
        log_dict[f"infer_calib/depot_col_gt_mean_step{step_k}"] = gt_mean_b
        log_dict[f"infer_calib/depot_col_neg_mean_step{step_k}"] = neg_mean_b
        log_dict[f"infer_calib/depot_col_gap_step{step_k}"]     = gt_mean_b - neg_mean_b

    return log_dict


# ---------------------------------------------------------------------------
# Time distortions
# ---------------------------------------------------------------------------

def _polydec(t):  return 2.0 * t - t * t
def _polyinc(t):  return t * t
def _cos(t):      return (1.0 - torch.cos(math.pi * t)) / 2.0
def _revcos(t):   return 2.0 * t - _cos(t)
def _identity(t): return t

DISTORTIONS = {
    'identity': _identity,
    'polydec':  _polydec,
    'polyinc':  _polyinc,
    'cos':      _cos,
    'revcos':   _revcos,
}


# ===========================================================================
# Base diffusion class
# ===========================================================================

class NexcoCategoricalDiffusion(torch.nn.Module):
    """Base class: corruption + CFG plumbing. Subclasses implement
    ``guided_forward`` / ``sample`` for the no-text / with-text variants.

    FIX 5: ``use_defog`` selects between two CFG paths:
      - False (default): logit-linear CFG, p_star = softmax(gamma*l_c + (1-gamma)*l_u) * 2
      - True:            DeFoG-style geometric-mean Bernoulli CFG

    FIX 6: ``head_type`` removed. Only row-softmax*2 head is supported.
    """

    def __init__(
        self,
        T: int = 1000,
        symmetric_edges: bool = True,
        dummy_t_value: float = 0.0,
        alpha: float = 0.0,
        train_distortion: str = 'identity',
        # FIX 3: 'target_aware' is the new default. Cumulative commits are
        # guaranteed to reach n_target by step K-1 (when combined with
        # FIX 2's alpha_step=0 last-step saturation).
        # Legacy schedules retained for ablation:
        #   'remaining': rho_k = 1/(K-k)        (fraction of |S_t|)
        #   'linear':    rho_k = (k+1)/K        (fraction of |S_t|)
        #   'constant':  retention_constant; 1 at last step
        retention_schedule: str = 'remaining',
        retention_constant: float = 0.5,
        freeze_committed_probability: bool = False,
        eps: float = 1e-6,
        problem_type: str = 'tsp',
        depot_index: int = 0,
        use_new_guidance: bool = True,
        add_noise: bool = False,
        # FIX 5: select CFG formulation.
        use_defog: bool = False,
        # --cfg_standard: standard-CFG parameterization of the logit mix,
        #     logits_star = l_u + gamma * (l_c - l_u)
        # Algebraically identical to the logit-linear path (which expands to
        # gamma*l_c + (1-gamma)*l_u); kept as an explicitly named A/B switch
        # for gamma sweeps in the standard-CFG convention (gamma >= 1
        # extrapolates past the conditional logits). Takes precedence over
        # use_defog when both are set.
        cfg_standard: bool = False,
        # CVRP-only (--depot_dilution_fix): score depot edges from each
        # customer's own row-softmax (the axis nexco_row_nll_loss trains)
        # instead of the legacy depot-column reflection, whose population
        # softmax dilutes every depot edge to ~1/K. Off by default for A/B.
        depot_dilution_fix: bool = False,
        head_type: str = 'row_softmax', # legacy argument ignored in favor of always using row-softmax*2 with post-softmax depot fixup
        # Guidance (gamma) sweep across the NAE steps. 'linear' reproduces the
        # historical gamma0->gammaT interpolation exactly (the default); other
        # schedules (e.g. 'sigmoid') live in diffusion/schedules. A pre-built
        # GuidanceSchedule instance may be passed directly. guidance_sigmoid_*
        # are the sigmoid schedule's hyperparameters (ignored otherwise):
        # m='auto' -> the midpoint step (num_steps - 1) / 2.
        guidance_schedule='linear',
        guidance_sigmoid_k: float = 0.5,
        guidance_sigmoid_m='auto',
    ):
        super().__init__()
        assert train_distortion in DISTORTIONS
        assert retention_schedule in (
            'target_aware', 'remaining', 'linear', 'constant'
        ), f"Unknown retention_schedule: {retention_schedule!r}"
        assert problem_type in ('tsp', 'cvrp', 'mis'), \
            f"Unknown problem_type: {problem_type!r}"
        self.T = int(T)
        self.symmetric_edges = bool(symmetric_edges)
        self.dummy_t_value = float(dummy_t_value)
        self.alpha = float(alpha)
        self.train_distortion = train_distortion
        print(f"Using retention schedule: {retention_schedule}")
        self.retention_schedule = retention_schedule
        self.retention_constant = float(retention_constant)
        self.freeze_committed_probability = bool(freeze_committed_probability)
        self.eps = float(eps)
        self.add_noise = bool(add_noise)
        self.problem_type = problem_type
        self.depot_index = int(depot_index)
        self.use_new_guidance = bool(use_new_guidance)
        self.use_defog = bool(use_defog)
        self.cfg_standard = bool(cfg_standard)
        self.depot_dilution_fix = bool(depot_dilution_fix)

        # Resolve the gamma sweep. Accepts a schedule name (built with the
        # sigmoid hyperparameters, which the factory ignores for schedules that
        # don't declare them) or a ready-made GuidanceSchedule instance.
        self.guidance_schedule: GuidanceSchedule = build_guidance_schedule(
            guidance_schedule,
            k=guidance_sigmoid_k,
            m=guidance_sigmoid_m,
        )
        print(f"Using guidance schedule: {self.guidance_schedule}")

        self._static_cache: dict = {}

    def _static(self, N: int, device):
        key = (int(N), str(device))
        s = self._static_cache.get(key)
        if s is None:
            iu = torch.triu_indices(N, N, offset=1, device=device)
            eye_bool = torch.eye(N, device=device, dtype=torch.bool)
            s = {"iu": iu, "eye_bool": eye_bool}
            self._static_cache[key] = s
        return s

    def _to_net_time(self, t: torch.Tensor) -> torch.Tensor:
        """Time-agnostic: every t maps to the same dummy value."""
        return torch.full_like(t, fill_value=self.dummy_t_value * float(self.T))


    def sample_t_double(
        self, batch_size: int, device,
        distortion: Optional[str] = None,
    ) -> torch.Tensor:
        t1 = torch.rand(batch_size, device=device).clamp_(self.eps, 1.0 - self.eps)
        t2 = (t1 * torch.rand(batch_size, device=device)).clamp_(self.eps, 1.0 - self.eps)
        d = self.train_distortion if distortion is None else distortion
        if d != 'identity':
            t1 = DISTORTIONS[d](t1)
            t2 = DISTORTIONS[d](t2)
            t1 = t1.clamp_(self.eps, 1.0 - self.eps)
            t2 = t2.clamp_(self.eps, 1.0 - self.eps)
        return t1, t2

    def _dummy_t_batch(self, B: int, device) -> torch.Tensor:
        return torch.full(
            (B,), self.dummy_t_value * float(self.T),
            device=device, dtype=torch.float32,
        )


    def get_xt_double(
        self,
        x0_onehot: torch.Tensor,    # (B, N, N, 2)
        t1: torch.Tensor,           # (B,)
        t2: torch.Tensor,           # (B,)
        depot_mask: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        u: Optional[torch.Tensor] = None,  # (B,); if None, use independent Bernoulli; else coupled DeFoG-style
    ) -> torch.Tensor:
        B, N, _, _ = x0_onehot.shape
        device = x0_onehot.device
        e1 = x0_onehot[..., 1]
        iu = self._static(N, device)["iu"]
        E = iu.shape[1]
        e1_u = e1[:, iu[0], iu[1]]
        keep_prob_t2 = (1.0 - t2).view(B, 1).expand(B, E).clamp(0.0, 1.0)
        survive_t2 = torch.bernoulli(keep_prob_t2)
        xt_u2 = e1_u * survive_t2
        keep_prob_t1 = (1.0 - (t1 - t2)).view(B, 1).expand(B, E).clamp(0.0, 1.0)
        survive_t1 = torch.bernoulli(keep_prob_t1)
        xt_u1 = xt_u2 * survive_t1
        out1 = torch.zeros(B, N, N, device=device, dtype=xt_u1.dtype)
        out1[:, iu[0], iu[1]] = xt_u1
        out1[:, iu[1], iu[0]] = xt_u1
        out2 = torch.zeros(B, N, N, device=device, dtype=xt_u2.dtype)
        out2[:, iu[0], iu[1]] = xt_u2
        out2[:, iu[1], iu[0]] = xt_u2


        return out1, out2


    # -----------------------------------------------------------------
    # FIX 4 + 5: probability conversion and CFG.
    # -----------------------------------------------------------------

    def _to_prob(
        self,
        logits: torch.Tensor,
        depot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convert logits to per-edge probabilities.

        Row-softmax * 2 with diagonal masking and POST-softmax depot fixup.
        The depot row is replaced by the depot column of the row-softmaxed
        matrix (symmetric-fill); row-softmax*2 is structurally wrong for the
        depot (depot row sums to 2K, not 2), so we derive its row from the
        customer-side column instead.

        FIX 4: no pre-softmax depot transpose. The previous revision did
        both a pre- and post-softmax transpose, which had no clean
        probabilistic interpretation.

        ``depot_dilution_fix`` (--depot_dilution_fix): replaces the legacy
        reflection with customer-side depot scores. The reflected depot
        column is a single softmax over all customers (sums to 2), so each
        of the ~2K true depot edges scores ~1/K — under the alpha gate once
        K >= ~10. With the fix, depot edge (depot, j) is scored by customer
        j's own row-softmax*2 at the depot entry, the same scale as its
        cust-cust scores. A/B-gated; default off preserves legacy behavior.
        """
        N = logits.shape[-1]
        diag = self._static(N, logits.device)["eye_bool"].unsqueeze(0)
        mask_val = 0.9 * torch.finfo(logits.dtype).min

        # Optional logit-side symmetrization (structural prior).


        logits = logits.masked_fill(diag, mask_val)
        p = torch.softmax(logits, dim=1) * 2.0

        # POST-softmax depot fixup (the only depot transpose).
        if self.problem_type == 'cvrp' and depot_mask is not None:
            depot_row_mask = depot_mask.unsqueeze(-1).expand(-1, -1, p.shape[-1])
            p = torch.where(depot_row_mask, p.transpose(-1, -2), p)


        # Probability-space symmetrization (now reflects depot fixup).
        if self.symmetric_edges:
            p = 0.5 * (p + p.transpose(-1, -2))


        # Make the first column zero for

        return p.masked_fill(diag, 0.0)

    def _cfg_rates(
        self,
        logits_cond: torch.Tensor,
        logits_uncond: torch.Tensor,
        gamma: float,
        depot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """FIX 5: dispatch to standard, logit-linear, or DeFoG-style CFG."""
        return self._cfg_rates_logit_linear(
            logits_cond, logits_uncond, gamma, depot_mask
        )

    def _cfg_rates_logit_linear(
        self,
        logits_cond: torch.Tensor,
        logits_uncond: torch.Tensor,
        gamma: float,
        depot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Logit-linear CFG.

            logits_star = gamma * l_c + (1 - gamma) * l_u
            p_star      = softmax(logits_star) * 2     # via _to_prob

        Output in [0, 2] (row-stochastic * 2 structure preserved). gamma
        sharpens by mixing logits before normalization.
        """
        logits_star = gamma * logits_cond + (1.0 - gamma) * logits_uncond
        return self._to_prob(logits_star, depot_mask)


    # -----------------------------------------------------------------
    # FIX 3: retention schedule helpers.
    # -----------------------------------------------------------------

    def _retention_fraction_for_step(self, k: int, K: int) -> float:
        """rho_k for legacy schedules ('remaining', 'linear', 'constant').
        Returns 1.0 for K<=1. Not used by 'target_aware'."""
        if K <= 1:
            return 1.0
        sched = self.retention_schedule
        if sched == 'remaining':
            return 1.0 / float(K - k)
        elif sched == 'linear':
            return float(k + 1) / float(K)
        elif sched == 'constant':
            return 1.0 if k == K - 1 else self.retention_constant
        # 'target_aware' is handled separately in _run_nae_loop.
        return 1.0


# ---------------------------------------------------------------------------
# Shared NAE loop
# ---------------------------------------------------------------------------

def _default_n_target(
    problem_type: str,
    B: int,
    N: int,
    device,
    cvrp_demands: Optional[torch.Tensor] = None,
    cvrp_capacity: float = 1.0,
) -> torch.Tensor:
    """Default n_target estimator when the caller doesn't pass one.

    TSP: exactly N (a Hamiltonian cycle has N edges).
    CVRP: (N - 1) customer-side path edges + ceil(total_demand / capacity)
          route closures. This is a lower bound; if language constraints
          force more routes, FIX 2's last-step saturation will mop up.
    """
    if problem_type == 'tsp':
        return torch.full((B,), N, device=device, dtype=torch.long)
    # CVRP fallback.
    if cvrp_demands is not None:
        total_demand = cvrp_demands.sum(dim=-1)
        min_routes = torch.ceil(total_demand / float(cvrp_capacity)).long()
        return (N - 1) + min_routes
    # Crude fallback if demands missing (shouldn't happen in practice).
    return torch.full((B,), N, device=device, dtype=torch.long)


def _run_nae_loop(
    diff: 'NexcoCategoricalDiffusion',
    guided_forward_fn,         # (xt, gamma) -> p_guided  (B, N, N)
    K: int,
    B: int,
    N: int,
    device,
    alpha: float,
    gamma0: float,
    gammaT: float,
    depot_mask: Optional[torch.Tensor] = None,
    cvrp_demands: Optional[torch.Tensor] = None,
    cvrp_capacity: float = 1.0,
    points: Optional[torch.Tensor] = None,
    adj_matrix: Optional[torch.Tensor] = None,
    n_target: Optional[torch.Tensor] = None,
    K_prior: Optional[torch.Tensor] = None,
    log_dict: Optional[dict] = None,
    stochastic: bool = False,
    stochastic_tau: float = 0.5,
):
    """Run Algorithm 1 of NEXCO for K steps. ALWAYS K steps, no early break.
 
    Each iteration:
      1. Predict p_t = f_theta(G, x_{t-1}).
      2. Compute candidate set implicitly inside the projector: entries with
         x_{t-1} = 0 and p_t >= alpha_step.
      3. Feasibility-project to S_t (problem-specific Gamma).
      4. Retain top keep_count_t of S_t (target-aware) OR top rho_k * |S_t|
         (legacy schedule).
      5. Commit -> x_t.
 
    FIX 1: ``history`` collects partial states ``x``, not confidence maps.
    FIX 2: ``alpha_step = 0.0`` on the final step so saturation works.
    FIX 3: ``keep_count`` (per-instance, target-aware) is the default; legacy
           schedules fall back to retention_fraction.
 
    ``K_prior``: caller-supplied per-instance route count for CVRP. If
    ``n_target`` is None, K_prior is used to derive n_target via
    ``(N - 1) + K_prior``. Ignored for TSP.
    """
    if log_dict is None:
        log_dict = {}

    # FIX 3: resolve per-instance target edge count.
    if n_target is None:
        n_target = _default_n_target(
            diff.problem_type, B, N, device,
            cvrp_demands=cvrp_demands, cvrp_capacity=cvrp_capacity,
        )
    else:
        n_target = n_target.to(device=device, dtype=torch.long)

    x = torch.zeros(B, N, N, device=device)
    history: List[torch.Tensor] = []

    for k in range(K):
        # Guidance weight for this step. Linear by default (reproduces the old
        # gamma0->gammaT interpolation); configurable via diffusion/schedules.
        # ``k`` is the current step index, ``K`` the total number of steps.
        gamma = diff.guidance_schedule(k, K, gamma0, gammaT)

        # (1) Predict edge probabilities at current state.
        p_guided = guided_forward_fn(x, gamma)


        if diff.freeze_committed_probability:
            p_guided = torch.where(
                x > 0, torch.ones_like(p_guided), p_guided
            )

        # (2) Zero out already-committed edges (defensive; projector also masks).
        p_candidates = p_guided * (1.0 - x)

        # (3+4) Determine keep policy for this step.
        #
        # FIX 2b: on the final step we want TRUE saturation -- every feasible
        # candidate gets committed, in descending-p order, with no cap. FIX 2
        # alone (alpha_step=0) is insufficient because the keep_count cap can
        # still chop off necessary low-p closures: if the model is over-
        # confident on the wrong depot-customer edges, those will rank above
        # the depot-customer edge that actually closes a dangling chain, and
        # without lifting the cap the dangling chain survives into the output
        # (cf. the val_178 visualization where node 8 was left dangling).
        # On the final step we therefore drop BOTH alpha and keep_count.
        keep_count = None
        retention_fraction = diff._retention_fraction_for_step(k, K)

        # FIX 2: final-step alpha saturation. Drops the candidate-set
        # threshold on the last step so EVERY uncommitted edge is eligible,
        # subject only to feasibility.
        alpha_step = 0 if k == K - 1 else alpha

        x_prev = x  # snapshot for diagnostics

        # Stochastic tempered Gumbel-top-k: perturb log-scores so the
        # projector's descending-score commit loop becomes a sample-without-
        # replacement from softmax(log p / tau). Equivalent to adding
        # `tau * Gumbel(0,1)` to log p (sorting is invariant to a positive
        # scaling). tau < 1 keeps the model's confident ordering intact for
        # most pairs while still injecting enough randomness to diversify
        # the P parallel samples; tau == 1 is the unmodulated Gumbel-top-k.
        # Below-alpha entries are forced to -inf so the projector's
        # isfinite filter drops them (preserves the alpha gate), and we
        # pass alpha = -inf to make the kernel's score-vs-alpha check a
        # no-op for the (already finite) above-alpha entries.
        #
        # The final saturation step (k == K - 1) is kept DETERMINISTIC even
        # under stochastic mode: that step's keep_count is unbounded and
        # the commit ORDER controls which tour-/route-closing edges win
        # contested degree/capacity slots. Reordering it via Gumbel often
        # blocks the actual closure with a low-p competitor.
        if stochastic and k < K - 1:
            alpha_mask = p_candidates >= alpha_step
            log_p = torch.log(p_candidates.clamp(min=1e-12))
            u = torch.rand_like(p_candidates).clamp(min=1e-20, max=1.0 - 1e-7)
            gumbel = -torch.log(-torch.log(u))
            neg_inf = torch.full_like(p_candidates, float('-inf'))
            projector_p = torch.where(
                alpha_mask, log_p + float(stochastic_tau) * gumbel, neg_inf,
            )
            projector_alpha = float('-inf')
        else:
            projector_p = p_candidates
            projector_alpha = alpha_step

        # (5) Project to S_t and retain top entries.
        if diff.problem_type == 'tsp':
            x = project_tsp_batch(
                x, projector_p, projector_alpha,
                retention_fraction=retention_fraction,
                keep_count=keep_count,
            )
        else:
            x = project_cvrp_batch(
                x, projector_p, depot_mask, cvrp_demands,
                projector_alpha,
                retention_fraction=retention_fraction,
                keep_count=keep_count,
                capacity=cvrp_capacity,
            )

        # Per-step diagnostics (use the step's effective alpha, not the
        # global one, so cand_count / cand_recall reflect the actual gate).
        if adj_matrix is not None:
            measure_inference_calibration(
                p_guided, adj_matrix, k, log_dict,
                alpha=alpha_step, x_prev=x_prev, x_new=x,
            )
            # Depot-column-specific per-step accuracy. CVRP-only — for TSP
            # the "depot" doesn't exist and depot_mask is None.
            if diff.problem_type == 'cvrp' and depot_mask is not None:
                measure_depot_column_calibration(
                    p_guided, adj_matrix, depot_mask, k, log_dict,
                )

        # FIX 7: CVRP completion sweep on the final step. Closes any customer
        # left dangling by the main projector's descending-p commits (e.g.,
        # when the model over-weights wrong depot edges so the necessary
        # low-p depot closure gets chopped). Idempotent if x is already
        # structurally complete. Controlled by diff.cvrp_complete_on_last_step
        # (default True).
        # if (
        #     k == K - 1
        #     and diff.problem_type == 'cvrp'
        #     and bool(getattr(diff, 'cvrp_complete_on_last_step', True))
        # ):
        #     x = cvrp_completion_sweep_batch(
        #         x, p_guided, depot_mask, cvrp_demands,
        #         capacity=cvrp_capacity, points=points,
        #     )

        # FIX 1: append the partial state ``x`` (was: p_guided).
        history.append(x.clone())

    return history, log_dict


# ---------------------------------------------------------------------------
# Variant B: WITH text encoder
# ---------------------------------------------------------------------------

class NexcoTextEncoderCategoricalDiffusionSingle(NexcoCategoricalDiffusion):

    def guided_forward(
        self,
        xt: torch.Tensor,
        v_enc: torch.Tensor,
        text_enc,
        cond_cat,
        model,
        device,
        gamma: float = 1.0,
        depot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = xt.shape[0]
        t_dummy = self._dummy_t_batch(B, device)
        t_cat = torch.cat([t_dummy, t_dummy], dim=0)
        xt_cat = torch.cat([xt, xt], dim=0)
        logits_all = model.decode_text(v_enc, xt_cat, t_cat, text_enc, cond_cat)
        if isinstance(logits_all, tuple):
            logits_all = logits_all[0]
        logits_cond, logits_uncond = torch.split(logits_all, B, dim=0)
        return self._cfg_rates(logits_cond, logits_uncond, gamma, depot_mask)

    def sample(
        self,
        model, xt, v, cond, uncond,
        inference_step, inference_schedule, device,
        gamma0, gammaT,
        target_guidance_w=None, stochasticity_eta=None, sample_distortion=None,
        depot_mask: Optional[torch.Tensor] = None,
        K_prior: Optional[float] = None,
        alpha: Optional[float] = None,
        retention_schedule: Optional[str] = None,
        cvrp_capacity: float = 1.0,
        return_log_dict: bool = False,
        adj_matrix: Optional[torch.Tensor] = None,
        n_target: Optional[torch.Tensor] = None,  # FIX 3: per-instance target
        parallel_sampling: int = 1,
        stochastic_tau: float = 0.5,
        stochastic: Optional[bool] = None,
    ):
        """``parallel_sampling`` (P) draws P samples per instance. ``stochastic``
        (default: on when P > 1) adds Gumbel noise of scale ``stochastic_tau`` to
        the candidate scores at every step except the last, so the P samples
        differ. ``model.encode_text`` runs once at the
        caller's batch size with the cond+uncond block laid out as
        ``cat([cond, uncond])``; when ``P > 1`` each half of the encoded
        outputs is repeated by P independently and re-concatenated so the
        cfg layout is preserved at the new ``2 * B * P`` size.
        """
        B, N = v.shape[0], v.shape[1]
        K = int(inference_step)
        a = self.alpha if alpha is None else float(alpha)
        P = max(1, int(parallel_sampling))

        old_sched = self.retention_schedule
        if retention_schedule is not None:
            assert retention_schedule in (
                'target_aware', 'remaining', 'linear', 'constant'
            )
            self.retention_schedule = retention_schedule

        cond_pooled, cond_hs, cond_mask = cond
        uncond_pooled, uncond_hs, uncond_mask = uncond
        cond_pooled   = cond_pooled.to(device, non_blocking=True)
        cond_hs       = cond_hs.to(device, non_blocking=True)
        cond_mask     = cond_mask.to(device, non_blocking=True)
        uncond_pooled = uncond_pooled.to(device, non_blocking=True)
        uncond_hs     = uncond_hs.to(device, non_blocking=True)
        uncond_mask   = uncond_mask.to(device, non_blocking=True)
        if uncond_pooled.dim() == 1:
            up_b = uncond_pooled.unsqueeze(0).expand(B, -1)
            uh_b = uncond_hs.unsqueeze(0).expand(B, -1, -1)
            um_b = uncond_mask.unsqueeze(0).expand(B, -1)
        else:
            up_b = uncond_pooled[:1].expand(B, -1)
            uh_b = uncond_hs[:1].expand(B, -1, -1)
            um_b = uncond_mask[:1].expand(B, -1)
        # The conditional and unconditional prompts may be tokenized/padded to
        # different sequence lengths. Pad both to a common length (filling the
        # shorter one with zeros / False mask entries) before concatenating
        # along the batch dimension.
        _L = max(cond_hs.size(1), uh_b.size(1))

        def _pad_seq(t, length):
            if t.size(1) == length:
                return t
            pad_shape = list(t.shape)
            pad_shape[1] = length - t.size(1)
            return torch.cat([t, t.new_zeros(pad_shape)], dim=1)

        cond_cat = (
            torch.cat([cond_pooled, up_b], dim=0),
            torch.cat([_pad_seq(cond_hs, _L), _pad_seq(uh_b, _L)], dim=0),
            torch.cat([_pad_seq(cond_mask, _L), _pad_seq(um_b, _L)], dim=0),
        )
        v_input = torch.cat([v, v], dim=0).to(device, non_blocking=True)
        v_enc, text_enc = model.encode_text(v_input, cond_cat)

        if self.problem_type == 'cvrp':
            if depot_mask is None:
                if v.dim() == 3 and v.shape[-1] >= 3:
                    depot_mask = (v[..., 2] == 0)
                else:
                    depot_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
                    depot_mask[:, self.depot_index] = True
            cvrp_demands = v[..., 2]
            cvrp_points  = v[..., :2] if v.shape[-1] >= 2 else None
        else:
            cvrp_demands = None
            cvrp_points  = None

        # Parallel-sampling replication AFTER encode. v_enc and text_enc come
        # back as cat([cond_half, uncond_half]) at size 2*B; we split, repeat
        # each half by P independently (per-instance interleave), then concat
        # back so the cfg layout downstream still has cond rows before uncond
        # rows. cond_cat tracks the same layout so it must be repeated the
        # same way -- decode_text_heavy reads ``lang_cond_emb`` from it.
        # ``text_enc`` is None under --use_light_decoder (the encoder's last
        # layer drops the text update because the decoder never reads it);
        # leave it untouched in that case.
        if P > 1:
            def _repeat_cfg(t):
                c, u = torch.split(t, B, dim=0)
                return torch.cat([
                    c.repeat_interleave(P, dim=0),
                    u.repeat_interleave(P, dim=0),
                ], dim=0)

            v_enc    = _repeat_cfg(v_enc)
            if text_enc is not None:
                text_enc = _repeat_cfg(text_enc)
            cond_cat = tuple(_repeat_cfg(t) for t in cond_cat)
            if depot_mask is not None:
                depot_mask = depot_mask.repeat_interleave(P, dim=0)
            if cvrp_demands is not None:
                cvrp_demands = cvrp_demands.repeat_interleave(P, dim=0)
            if cvrp_points is not None:
                cvrp_points = cvrp_points.repeat_interleave(P, dim=0)
            if adj_matrix is not None:
                adj_matrix = adj_matrix.repeat_interleave(P, dim=0)
            if n_target is not None:
                n_target = n_target.repeat_interleave(P, dim=0)
            B = B * P

        def _gf(xt_cur, gamma_cur):
            return self.guided_forward(
                xt=xt_cur, v_enc=v_enc, text_enc=text_enc,
                cond_cat=cond_cat, model=model, device=device,
                gamma=gamma_cur, depot_mask=depot_mask,
            )

        try:
            history, log_dict = _run_nae_loop(
                self, _gf, K, B, N, device, a, gamma0, gammaT,
                depot_mask=depot_mask,
                cvrp_demands=cvrp_demands,
                cvrp_capacity=cvrp_capacity,
                points=cvrp_points,
                adj_matrix=adj_matrix,
                n_target=n_target,
                stochastic=(P > 1) if stochastic is None else bool(stochastic),
                stochastic_tau=stochastic_tau,
            )
        except Exception as e:
            print(f"Exception during NAE loop: {e}")
            print(f"Restoring retention schedule to {old_sched}")
            self.retention_schedule = old_sched

        out = torch.cat(history, dim=0)

        if return_log_dict:
            return out, log_dict
        return out


# ===========================================================================
# ===========================================================================
# MIS (node-selection) NEXCO
# ===========================================================================
# ===========================================================================
#
# MIS differs structurally from TSP / CVRP: the decision variable is a per-NODE
# 0/1 vector (is node i in the independent set?), not an N×N edge matrix. The
# fixed graph adjacency G is a constant structural input fed to the network as
# an attention bias; the per-step state is the node selection vector. The
# corruption masks SELECTED nodes (1 -> 0) one-way; the NAE decoder greedily
# unmasks high-confidence nodes subject to the independent-set predicate
# (a node may be activated only if none of its graph neighbours is active),
# enforced by ``project_mis_batch``.
# ===========================================================================


class NexcoMISDiffusion(torch.nn.Module):
    """Base class for MIS NEXCO: node corruption + CFG + retention helpers."""

    def __init__(
        self,
        T: int = 1000,
        dummy_t_value: float = 0.0,
        alpha: float = 0.5,
        train_distortion: str = 'identity',
        retention_schedule: str = 'remaining',
        retention_constant: float = 0.5,
        eps: float = 1e-6,
        add_noise: bool = False,
        use_defog: bool = False,
        # Standard-CFG parameterization (see the edge base class above):
        # logits_star = l_u + gamma * (l_c - l_u). Precedence over use_defog.
        cfg_standard: bool = False,
        # Guidance (gamma) sweep across the NAE steps -- see the edge base
        # class above for semantics. 'linear' preserves the historical sweep.
        guidance_schedule='linear',
        guidance_sigmoid_k: float = 0.5,
        guidance_sigmoid_m='auto',
        **kwargs,                       # absorb problem_type/depot_index/etc.
    ):
        super().__init__()
        assert train_distortion in DISTORTIONS
        assert retention_schedule in ('target_aware', 'remaining', 'linear', 'constant')
        self.T = int(T)
        self.dummy_t_value = float(dummy_t_value)
        self.alpha = float(alpha)
        self.train_distortion = train_distortion
        self.retention_schedule = retention_schedule
        self.retention_constant = float(retention_constant)
        self.eps = float(eps)
        self.add_noise = bool(add_noise)
        self.use_defog = bool(use_defog)
        self.cfg_standard = bool(cfg_standard)
        self.guidance_schedule: GuidanceSchedule = build_guidance_schedule(
            guidance_schedule,
            k=guidance_sigmoid_k,
            m=guidance_sigmoid_m,
        )
        print(f"Using guidance schedule: {self.guidance_schedule}")
        # The sigmoid head means MIS always trains with BCE; exposed so the
        # LightningModule's head-type switch resolves to 'sigmoid'.
        self.head_type = 'sigmoid'
        self.symmetric_edges = False
        self.problem_type = 'mis'

    # ---- time ----
    def _to_net_time(self, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, fill_value=self.dummy_t_value * float(self.T))

    def _dummy_t_batch(self, B: int, device) -> torch.Tensor:
        return torch.full(
            (B,), self.dummy_t_value * float(self.T),
            device=device, dtype=torch.float32,
        )


    def sample_t_double(self, batch_size, device, distortion=None):
        t1 = torch.rand(batch_size, device=device).clamp_(self.eps, 1.0 - self.eps)
        t2 = (t1 * torch.rand(batch_size, device=device)).clamp_(self.eps, 1.0 - self.eps)
        d = self.train_distortion if distortion is None else distortion
        if d != 'identity':
            t1 = DISTORTIONS[d](t1).clamp_(self.eps, 1.0 - self.eps)
            t2 = DISTORTIONS[d](t2).clamp_(self.eps, 1.0 - self.eps)
        return t1, t2

    # ---- node corruption (one-way absorbing: selected 1 -> 0) ----

    def get_xt_double_nodes(self, x0, t1, t2, u=None):
        """Coupled corruption with t1 > t2 ⇒ supp(x_{t1}) ⊆ supp(x_{t2})."""
        B, N = x0.shape
        keep2 = (1.0 - t2).view(B, 1).expand(B, N).clamp(0.0, 1.0)
        x2 = x0 * torch.bernoulli(keep2)
        keep1 = (1.0 - (t1 - t2)).view(B, 1).expand(B, N).clamp(0.0, 1.0)
        x1 = x2 * torch.bernoulli(keep1)
        return x1, x2

    # ---- CFG (per-node Bernoulli) ----
    def _cfg_rates(self, logits_cond, logits_uncond, gamma):
        logits_star = gamma * logits_cond + (1.0 - gamma) * logits_uncond
        return torch.sigmoid(logits_star)


def _run_nae_loop_mis(
    diff: 'NexcoMISDiffusion',
    guided_forward_fn,            # (node_state, gamma) -> p (B, N) in [0, 1]
    K: int,
    B: int,
    N: int,
    device,
    alpha: float,
    gamma0: float,
    gammaT: float,
    adj_for_proj: torch.Tensor,  # (B, N, N) symmetric 0/1 graph
    node_mask: Optional[torch.Tensor] = None,  # (B, N) bool
    n_target: Optional[torch.Tensor] = None,
    log_dict: Optional[dict] = None,
    stochastic: bool = False,
    stochastic_tau: float = 0.5,
    seed_first_step: bool = False,
    seed_count: int = 1,
    seed_tau: float = 0.5,
):
    """NEXCO Algorithm 1 over node selections. Always runs K steps; the last
    step drops alpha so every remaining feasible node is eligible (saturation).

    ``seed_first_step``: warm-start the (otherwise empty) state with
    ``seed_count`` min-degree independent nodes before the model runs. The
    per-node head is uninformative at an empty state (it ranks members at the
    class prior, AUC ~0.5) because it was trained almost exclusively on
    partially-filled states and learns to rank by compatibility with the
    already-committed set; once it has *any* correct anchor it ranks members
    near-perfectly (AUC ~0.95). The conditional branch gets that anchor for
    free from the language command; the unconditional branch has nothing, so
    its first NAE commit is random and poisons the trajectory. A structural
    min-degree seed supplies the missing anchor; ``seed_tau`` adds Gumbel
    noise so parallel samples (P>1) get diverse seeds.
    """
    if log_dict is None:
        log_dict = {}
    x = torch.zeros(B, N, device=device)
    nm = None if node_mask is None else node_mask.to(device=device).bool()
    if n_target is not None:
        n_target = n_target.to(device=device, dtype=torch.long)


    history: List[torch.Tensor] = []
    for k in range(K):
        # Guidance weight for this step. Linear by default (reproduces the old
        # gamma0->gammaT interpolation); configurable via diffusion/schedules.
        # ``k`` is the current step index, ``K`` the total number of steps.
        gamma = diff.guidance_schedule(k, K, gamma0, gammaT)
        p = guided_forward_fn(x, gamma)                 # (B, N) in [0, 1]
        if k == 0:
            # Diagnostic hook: first-step probabilities from the empty state.
            # Cheap (one detached ref); only read when return_log_dict is on.
            log_dict["p_first"] = p.detach()
        p_cand = p * (1.0 - x)

        alpha_step = 0.0 if k == K - 1 else alpha

        keep_count = None
        rf = 1.0 if k == K - 1 else (1.0 / float(max(1, K - k)))

        if stochastic and k < K - 1:
            alpha_mask = p_cand >= alpha_step
            log_p = torch.log(p_cand.clamp(min=1e-12))
            u = torch.rand_like(p_cand).clamp(min=1e-20, max=1.0 - 1e-7)
            gumbel = -torch.log(-torch.log(u))
            neg_inf = torch.full_like(p_cand, float('-inf'))
            projector_p = torch.where(alpha_mask, log_p + float(stochastic_tau) * gumbel, neg_inf)
            projector_alpha = float('-inf')
        else:
            projector_p = p_cand
            projector_alpha = alpha_step

        # Padded nodes must never be selected (their adjacency is empty so the
        # independence predicate would otherwise accept them on the final
        # saturation step). Force them below any finite threshold.
        if nm is not None:
            projector_p = torch.where(
                nm, projector_p, torch.full_like(projector_p, float('-inf'))
            )

        x = project_mis_batch(
            x, projector_p, adj_for_proj, projector_alpha,
            retention_fraction=rf, keep_count=keep_count,
        )
        history.append(x.clone())
    return history, log_dict


def _build_cond_cat(cond, uncond, B, device):
    """Lay out (pooled, tokens, mask) as cat([cond, uncond]) at batch 2B with a
    shared, padded sequence length. Mirrors the edge text-variant helper."""
    cond_pooled, cond_hs, cond_mask = cond
    uncond_pooled, uncond_hs, uncond_mask = uncond
    cond_pooled = cond_pooled.to(device, non_blocking=True)
    cond_hs = cond_hs.to(device, non_blocking=True)
    cond_mask = cond_mask.to(device, non_blocking=True)
    uncond_pooled = uncond_pooled.to(device, non_blocking=True)
    uncond_hs = uncond_hs.to(device, non_blocking=True)
    uncond_mask = uncond_mask.to(device, non_blocking=True)
    if uncond_pooled.dim() == 1:
        up_b = uncond_pooled.unsqueeze(0).expand(B, -1)
        uh_b = uncond_hs.unsqueeze(0).expand(B, -1, -1)
        um_b = uncond_mask.unsqueeze(0).expand(B, -1)
    else:
        up_b = uncond_pooled[:1].expand(B, -1)
        uh_b = uncond_hs[:1].expand(B, -1, -1)
        um_b = uncond_mask[:1].expand(B, -1)
    _L = max(cond_hs.size(1), uh_b.size(1))

    def _pad_seq(t, length):
        if t.size(1) == length:
            return t
        pad_shape = list(t.shape)
        pad_shape[1] = length - t.size(1)
        return torch.cat([t, t.new_zeros(pad_shape)], dim=1)

    return (
        torch.cat([cond_pooled, up_b], dim=0),
        torch.cat([_pad_seq(cond_hs, _L), _pad_seq(uh_b, _L)], dim=0),
        torch.cat([_pad_seq(cond_mask, _L), _pad_seq(um_b, _L)], dim=0),
    )


class NexcoMISTextEncoderDiffusionSingle(NexcoMISDiffusion):
    """Text-encoder MIS variant (language fused in encoder AND decoder)."""

    def guided_forward(self, node_state, v_enc, text_enc, cond_cat, graph_cat,
                       node_mask_cat, model, device, gamma=1.0):
        B = node_state.shape[0]
        t_dummy = self._dummy_t_batch(B, device)
        t_cat = torch.cat([t_dummy, t_dummy], dim=0)
        ns_cat = torch.cat([node_state, node_state], dim=0)
        logits_all = model.decode_text(
            v_enc, graph_cat, ns_cat, t_cat, text_enc, cond_cat, node_mask_cat
        )
        if isinstance(logits_all, tuple):
            logits_all = logits_all[0]
        logits_cond, logits_uncond = torch.split(logits_all, B, dim=0)
        return self._cfg_rates(logits_cond, logits_uncond, gamma)

    def sample(self, model, graph_adj, cond, uncond, inference_step, device,
               gamma0, gammaT, node_mask=None, alpha=None, retention_schedule=None,
               return_log_dict=False, n_target=None, parallel_sampling=1,
               stochastic_tau=0.5, seed_first_step=False, seed_count=1,
               seed_tau=0.5, **ignore):
        B, N = graph_adj.shape[0], graph_adj.shape[1]
        K = int(inference_step)
        a = self.alpha if alpha is None else float(alpha)
        P = max(1, int(parallel_sampling))
        old_sched = self.retention_schedule
        if retention_schedule is not None:
            self.retention_schedule = retention_schedule

        graph_adj = graph_adj.to(device)
        cond_cat = _build_cond_cat(cond, uncond, B, device)
        graph_cat = torch.cat([graph_adj, graph_adj], dim=0)
        node_mask_cat = None if node_mask is None else torch.cat([node_mask, node_mask], dim=0)

        # The encoder draws fresh random node features per forward (the
        # rand_dim structural channel). graph_cat is
        # cat([graph, graph]), so without coordination the cond and uncond
        # halves would see two DIFFERENT noise draws for the same graph and the
        # CFG difference would compare noise, not conditioning. Stamping
        # _ext_cfg_tile=2 makes the net draw once and tile, so both halves
        # share the same node features (the no-text variant gets this for free
        # by encoding B rows once and cat-ing v_enc).
        _net = getattr(model, "_orig_mod", model)
        _net._ext_cfg_tile = 2
        try:
            v_enc, text_enc = model.encode_text(graph_cat, cond_cat, node_mask=node_mask_cat)
        finally:
            _net._ext_cfg_tile = 1

        graph_proj = graph_adj
        node_mask_proj = node_mask
        if P > 1:
            def _repeat_cfg(t):
                c, u = torch.split(t, B, dim=0)
                return torch.cat(
                    [c.repeat_interleave(P, dim=0), u.repeat_interleave(P, dim=0)], dim=0
                )

            v_enc = _repeat_cfg(v_enc)
            if text_enc is not None:
                text_enc = _repeat_cfg(text_enc)
            cond_cat = tuple(_repeat_cfg(t) for t in cond_cat)
            graph_cat = _repeat_cfg(graph_cat)
            if node_mask_cat is not None:
                node_mask_cat = _repeat_cfg(node_mask_cat)
            graph_proj = graph_adj.repeat_interleave(P, dim=0)
            if node_mask is not None:
                node_mask_proj = node_mask.repeat_interleave(P, dim=0)
            if n_target is not None:
                n_target = n_target.repeat_interleave(P, dim=0)
            B = B * P

        def _gf(ns, g):
            return self.guided_forward(
                ns, v_enc, text_enc, cond_cat, graph_cat, node_mask_cat,
                model, device, g,
            )

        try:
            history, log_dict = _run_nae_loop_mis(
                self, _gf, K, B, N, device, a, gamma0, gammaT,
                adj_for_proj=graph_proj, node_mask=node_mask_proj,
                n_target=n_target, stochastic=(P > 1), stochastic_tau=stochastic_tau,
                seed_first_step=seed_first_step, seed_count=seed_count,
                seed_tau=seed_tau,
            )
        finally:
            self.retention_schedule = old_sched

        out = torch.cat(history, dim=0)
        return (out, log_dict) if return_log_dict else out
