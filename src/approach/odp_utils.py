"""Class-wise drift weights and numerical safeguards for Gaussian prototypes."""
import torch
from torch.distributions import MultivariateNormal


def add_arguments(parser):
    parser.add_argument("--dwd-mode", choices=("supplied", "normalized", "uniform", "permuted"),
                        default="supplied", help="Original implementation, or explicit old-class controls")
    parser.add_argument("--kappa", type=float, default=1.0,
                        help="Sigmoid sharpness for normalized and permuted modes only")


def drift_adapter(owner, current):
    if owner.dwd_mode == "supplied":
        return owner.adapter_module or current
    return current


def old_logits(owner, features):
    if owner.dwd_mode == "supplied":
        return torch.cat([head(features) for head in owner.heads], dim=1)
    # Rotation encodes targets as y + k*n. The first n outputs are real classes.
    return torch.cat([head(features)[:, :n] for head, n in
                      zip(owner.heads, owner.classes_in_tasks)], dim=1)


@torch.no_grad()
def class_weights(owner, normalized_drift, task):
    """Compute detached class scores without backpropagating through the drift estimate."""
    if owner.dwd_mode == "supplied":
        raw = owner.drift_scale * torch.sigmoid(normalized_drift)
        previous = owner._drift_weights_ema
        if previous is None or previous.numel() != raw.numel():
            owner._drift_weights_ema = raw.clone()
        else:
            m = owner.drift_momentum
            owner._drift_weights_ema = m * previous + (1 - m) * raw
        return owner._drift_weights_ema
    if owner.dwd_mode == "uniform":
        return torch.ones_like(normalized_drift)
    scores = torch.sigmoid(owner.kappa * normalized_drift)
    weights = scores / scores.mean()
    if owner.dwd_mode == "permuted":
        # One permutation per task, with no change to the training RNG.
        if getattr(owner, "_perm_task", None) != task:
            generator = torch.Generator().manual_seed(torch.initial_seed() + task)
            owner._perm = torch.randperm(len(weights), generator=generator).to(weights.device)
            owner._perm_task = task
        weights = weights[owner._perm]
    return weights


@torch.no_grad()
def safe_mvn(mean, cov, eps=1e-4):
    """Repair rank-deficient covariances only if Cholesky factorization fails."""
    cov = (cov + cov.T) * 0.5
    if not torch.isfinite(cov).all():
        raise ValueError("Class covariance contains non-finite values.")
    factor, info = torch.linalg.cholesky_ex(cov)
    # cuSOLVER can return an invalid factor for a nearly singular matrix
    # even when info == 0. Check the factor before passing it to the sampler.
    if info.item() or not torch.isfinite(factor).all() or (factor.diagonal() <= 0).any():
        values, vectors = torch.linalg.eigh(cov.double())
        repaired = (vectors * values.clamp_min(eps)) @ vectors.T
        factor = torch.linalg.cholesky((repaired + repaired.T) * 0.5).to(mean.dtype)
    return MultivariateNormal(mean, scale_tril=factor)


def cholesky_for_ac(cov):
    """Keep the original 1e-6 regularizer and increase only if factorization fails."""
    eye = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
    factor, info = torch.linalg.cholesky_ex(cov + 1e-6 * eye)
    if info.item() or not torch.isfinite(factor).all():
        jitter = 1e-5 * cov.detach().diagonal().abs().max().clamp_min(1)
        factor = torch.linalg.cholesky((cov + cov.T) * 0.5 + jitter * eye)
    return factor


@torch.no_grad()
def invert_covariances(covs):
    """Invert regularized evaluation matrices. Repair only failed class inversions."""
    if not torch.isfinite(covs).all():
        raise FloatingPointError("Non-finite covariance before Bayes evaluation")
    inv, info = torch.linalg.inv_ex(covs)
    failed = (info != 0) | ~torch.isfinite(inv).flatten(1).all(dim=1)
    if failed.any():
        bad = covs[failed].double()
        values, vectors = torch.linalg.eigh(0.5 * (bad + bad.transpose(-1, -2)))
        inv[failed] = ((vectors * values.clamp_min(1e-6).reciprocal().unsqueeze(1))
                       @ vectors.transpose(-1, -2)).to(covs.dtype)
    return inv
