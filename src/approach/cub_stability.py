"""Task-0 feature perturbation and optimizer groups for pretrained CUB-200."""
import math
import os
from pathlib import Path

import torch


_DEFAULTS = {
    "rho_ce": 0.0,
    "lambda_fp_ce": 0.5,
    "fp_use_grad_norm": False,
    "lambda_fp_gn": 0.1,
    "mixup_alpha": 0.0,
    "cutmix_alpha": 0.0,
    "DA_lr": 0.0,
    "DA_wd": 0.0,
    "pretrained_path": None,
}


def add_arguments(parser):
    group = parser.add_argument_group("Pretrained CUB-200")
    group.add_argument("--rho-ce", type=float, help="Task-0 CE perturbation radius. Zero disables it.")
    group.add_argument("--lambda-fp-ce", type=float, help="Perturbed CE coefficient.")
    group.add_argument("--fp-use-grad-norm", action="store_true",
                       help="Add the feature-gradient norm at perturbed features.")
    group.add_argument("--lambda-fp-gn", type=float, help="Gradient-norm coefficient.")
    group.add_argument("--mixup-alpha", type=float, help="Compatibility option. Only zero is supported.")
    group.add_argument("--cutmix-alpha", type=float, help="Compatibility option. Only zero is supported.")
    group.add_argument("--DA-lr", type=float, help="Joint distiller and adapter learning rate.")
    group.add_argument("--DA-wd", type=float, help="Joint distiller and adapter weight decay.")
    group.add_argument("--pretrained-path", type=str,
                       help="Path to the ImageNet ResNet-18 state dict for --pretrained-net.")
    parser.set_defaults(**_DEFAULTS)


def settings(cfg):
    """Extract only the options used by this training protocol."""
    return {name: getattr(cfg, name) for name in _DEFAULTS}


def configure(owner, options):
    """Validate only the extra options forwarded by an ODP constructor."""
    unknown = set(options) - _DEFAULTS.keys()
    if unknown:
        raise TypeError("Unknown approach options: " + ", ".join(sorted(unknown)))
    values = {**_DEFAULTS, **options}
    if values["mixup_alpha"] != 0 or values["cutmix_alpha"] != 0:
        raise ValueError("CUB-200 requires --mixup-alpha 0 and --cutmix-alpha 0.")
    for key in ("rho_ce", "lambda_fp_ce", "lambda_fp_gn", "DA_lr", "DA_wd"):
        if not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError("--{} must be finite and nonnegative".format(key.replace("_", "-")))
    owner.rho_ce = values["rho_ce"]
    owner.lambda_fp_ce = values["lambda_fp_ce"]
    owner.fp_use_grad_norm = values["fp_use_grad_norm"]
    owner.lambda_fp_gn = values["lambda_fp_gn"]
    owner.pretrained_path = values["pretrained_path"]
    owner.DA_lr_user = values["DA_lr"]
    owner.DA_wd_user = values["DA_wd"]
    owner.DA_lr = owner.DA_lr_user or (owner.lr_adapter if owner.pretrained else owner.lr)
    owner.DA_wd = owner.DA_wd_user or owner.wd


def parameter_groups(owner, criterion, distiller, adapter):
    """Optimizer inputs for joint training, separate from task-end refinement."""
    backbone = list(owner.model.parameters())
    task_head = list(criterion.parameters())
    d_params = list(distiller.parameters())
    a_params = list(adapter.parameters())
    old_heads = list(owner.heads.parameters())
    override = owner.DA_lr_user > 0 or owner.DA_wd_user > 0
    if not owner.pretrained and not override:
        return backbone + task_head + d_params + a_params + old_heads

    if owner.pretrained:
        # Preserve the framework's split. Only the last bottleneck parameter
        # (bias in this ResNet-18) shares the current classification head's LR.
        groups = [
            {"params": backbone[:-1], "lr": owner.lr_backbone},
            {"params": task_head + backbone[-1:]},
        ]
    else:
        groups = [{"params": backbone}, {"params": task_head}]
    if override:
        groups.extend({"params": params, "lr": owner.DA_lr, "weight_decay": owner.DA_wd}
                      for params in (d_params, a_params))
    else:
        groups.extend([{"params": d_params}, {"params": a_params, "lr": owner.lr_adapter}])
    groups.append({"params": old_heads})
    return groups


def add_perturbation(owner, total_loss, t, features, criterion, targets):
    """Follow the CUB task-0 objective, detaching the backbone on this branch."""
    if t != 0 or owner.rho_ce <= 0:
        return total_loss
    z = features.detach().requires_grad_(True)
    ce, _ = criterion(z, targets)
    grad, = torch.autograd.grad(ce, z)
    direction = grad / (grad.norm(dim=1, keepdim=True) + 1e-12)
    z_adv = (z + owner.rho_ce * direction).detach()
    loss_adv, _ = criterion(z_adv, targets)
    total_loss = total_loss + owner.lambda_fp_ce * loss_adv
    if owner.fp_use_grad_norm and owner.lambda_fp_gn > 0:
        z_req = z_adv.detach().requires_grad_(True)
        loss_pert, _ = criterion(z_req, targets)
        grad_pert, = torch.autograd.grad(loss_pert, z_req, create_graph=True)
        total_loss = total_loss + owner.lambda_fp_gn * grad_pert.norm(dim=1).mean()
    return total_loss


def load_resnet18(model, path=None):
    """Load a local torchvision ResNet-18 state dict, preserving ODP's bottleneck."""
    path = path or os.environ.get("RESNET18_WEIGHTS")
    filename = "resnet18-f37072fd.pth"
    if path:
        candidates = [Path(path).expanduser()]
    else:
        candidates = [Path(__file__).resolve().parents[2] / filename,
                      Path(torch.hub.get_dir()) / "checkpoints" / filename]
    checkpoint = next((p for p in candidates if p.is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError(
            "Missing ImageNet ResNet-18 weights. Set --pretrained-path or RESNET18_WEIGHTS "
            "to the local {} file. Checked: {}".format(filename, ", ".join(map(str, candidates)))
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a torchvision ResNet-18 state dict in {}".format(checkpoint))
    state.pop("fc.weight", None)
    state.pop("fc.bias", None)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"bottleneck.weight", "bottleneck.bias"} or unexpected:
        raise ValueError(
            "Incompatible ResNet-18 checkpoint {}. Missing keys: {}. Unexpected keys: {}. "
            "Only ODP bottleneck weights and bias should be missing.".format(checkpoint, missing, unexpected)
        )
    return checkpoint
