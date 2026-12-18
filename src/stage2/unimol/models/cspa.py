"""Contextual Sparse Pocket Aggregation (CSPA) for pocket-ligand scores.

Entmax threshold/backward adapted from deep-spin/entmax (MIT), Ben Peters and
Vlad Niculae. See ../../../../licenses/ENTMAX_LICENSE and Peters et al., ACL 2019.
Only last-axis, full-sort 1.5-entmax is needed for the small pocket bags here.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Entmax15(torch.autograd.Function):
    """Full-sort 1.5-entmax and its analytical backward pass."""

    @staticmethod
    def forward(ctx, logits):
        shifted = (logits - logits.max(dim=-1, keepdim=True).values) / 2
        ordered = shifted.sort(dim=-1, descending=True).values
        ranks = torch.arange(
            1,
            ordered.size(-1) + 1,
            dtype=ordered.dtype,
            device=ordered.device,
        )
        mean = ordered.cumsum(-1) / ranks
        mean_sq = ordered.square().cumsum(-1) / ranks
        delta = (1 - ranks * (mean_sq - mean.square())) / ranks
        thresholds = mean - delta.clamp_min(0).sqrt()
        support = (thresholds <= ordered).sum(-1, keepdim=True)
        threshold = thresholds.gather(-1, support - 1)
        weights = (shifted - threshold).clamp_min(0).square()
        ctx.save_for_backward(weights)
        return weights

    @staticmethod
    def backward(ctx, grad_output):
        (weights,) = ctx.saved_tensors
        root = weights.sqrt()
        weighted_grad = grad_output * root
        correction = weighted_grad.sum(-1, keepdim=True) / root.sum(-1, keepdim=True)
        return weighted_grad - correction * root


def entmax15(logits):
    """Normalize along the last axis; use FP32 for FP16/BF16 inputs."""
    if logits.ndim == 0 or logits.shape[-1] == 0:
        raise ValueError("entmax requires a nonempty last dimension")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return _Entmax15.apply(logits)


class ContextualSparsePocketAggregation(nn.Module):
    """Contextual Sparse Pocket Aggregation (CSPA).

    Paper path: ``score_ligands`` computes ligand-conditioned sparse weights
    from a shared structural prior and standardized pocket-ligand scores.
    It aggregates original scores, not standardized scores or embeddings.

    ``forward`` is the inherited feature-pooling interface; it is NOT the
    score-level path used by the paper configuration. Parameter names and
    floating-point operation order are preserved for checkpoint compatibility.
    The zero-initialized score projection makes the structural prior zero;
    paper-path weights can still vary through ligand compatibility.
    """

    def __init__(self, dim=128, hidden_dim=32, temperature=1.0):
        super().__init__()
        if dim <= 0 or hidden_dim <= 0:
            raise ValueError("CS-IPPP dimensions must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("CS-IPPP temperature must be finite and positive")
        self.dim = dim
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.value = nn.Linear(4 * dim, hidden_dim)
        self.gate = nn.Linear(4 * dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def structural_logits(self, pockets):
        """Map candidate features [K, D] to a shared structural prior [K].

        Context concatenates normalized features, deviations from the bag mean,
        feature-mean products and bag standard deviations, yielding [K, 4D].
        This prior is independent of the query ligand.
        """
        if pockets.ndim != 2 or pockets.size(0) == 0 or pockets.size(1) != self.dim:
            raise ValueError("CS-IPPP requires a nonempty [num_pockets, dim] bag")
        # Disabling autocast also protects this path after model.half(). Casts
        # retain autograd links to the trainable (possibly FP16) parameters.
        dtype = torch.float64 if pockets.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=pockets.device.type, enabled=False):
            values = pockets.to(dtype)
            normalized = F.layer_norm(values, (self.dim,))
            mean = normalized.mean(0, keepdim=True)
            centered = normalized - mean
            std = (centered.square().mean(0, keepdim=True) + 1e-5).sqrt()
            context = torch.cat(
                (normalized, centered, normalized * mean, std.expand_as(normalized)),
                dim=-1,
            )
            value = F.linear(context, self.value.weight.to(dtype), self.value.bias.to(dtype))
            gate = F.linear(context, self.gate.weight.to(dtype), self.gate.bias.to(dtype))
            hidden = value.tanh() * gate.sigmoid()
            logits = F.linear(hidden, self.score.weight.to(dtype)).squeeze(-1)
        return logits

    def score_ligands(self, pockets, pocket_ligand_scores, return_weights=False):
        """Aggregate complete-pocket scores with ligand-conditioned weights.

        Args:
            pockets: Candidate features [K, D], used to compute the prior.
            pocket_ligand_scores: Original matching scores [K, L].
            return_weights: Also return the sparse weights [K, L] if True.

        Returns:
            Aggregated scores [L], or (scores [L], weights [K, L]).

        The prior and relative compatibility determine weights; the final sum
        uses original matching scores. Only scalar scores are aggregated.
        """
        if pocket_ligand_scores.ndim != 2:
            raise ValueError("pocket_ligand_scores must have shape [num_pockets, num_ligands]")
        if pocket_ligand_scores.size(0) != pockets.size(0) or pocket_ligand_scores.size(1) == 0:
            raise ValueError("pocket and ligand score dimensions are inconsistent")
        dtype = torch.float64 if pocket_ligand_scores.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=pockets.device.type, enabled=False):
            # 1. Relative compatibility: standardize over K for each ligand.
            scores = pocket_ligand_scores.to(dtype)
            centered = scores - scores.mean(dim=0, keepdim=True)
            scale = (centered.square().mean(dim=0, keepdim=True) + 1e-5).sqrt()
            compatibility = centered / scale
            # 2. Combine structural context and compatibility, then normalize
            # over pockets. entmax operates on the last axis, hence [L, K].
            prior = self.structural_logits(pockets).to(dtype).unsqueeze(-1)
            weights = entmax15(
                ((prior + compatibility) / self.temperature.to(dtype)).transpose(0, 1)
            ).transpose(0, 1)
            # 3. Preserve the absolute scale of the original matching scores.
            aggregated = (weights * scores).sum(dim=0).to(pocket_ligand_scores.dtype)
        return (aggregated, weights) if return_weights else aggregated

    def forward(self, pockets, return_weights=False):
        """Legacy feature pooling [K, D] -> [D]; not the paper scoring path."""
        logits = self.structural_logits(pockets)
        dtype = logits.dtype
        with torch.autocast(device_type=pockets.device.type, enabled=False):
            weights = entmax15(logits / self.temperature.to(dtype))
            pooled = (weights.unsqueeze(-1) * pockets.to(dtype)).sum(0).to(pockets.dtype)
        return (pooled, weights) if return_weights else pooled
