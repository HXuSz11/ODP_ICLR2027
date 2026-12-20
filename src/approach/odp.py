"""Online Drift Projection for exemplar-free class-incremental learning.

A task has three phases: train the encoder and the two maps, transport the
old Gaussians, then append the new classes. Only the optional drift monitor
reads old validation data. No previous training loader is kept by the learner.
"""
import copy
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from . import cub_stability
from .criterions.ce import CE
from .criterions.proxy_nca import ProxyNCA
from .criterions.proxy_yolo import ProxyYolo
from .losses import Distillation, compute_rotations
from .models.resnet18 import resnet18
from .models.resnet32 import resnet32
from .prototypes import PrototypeBank

CRITERIA = {"ce": CE, "proxy-nca": ProxyNCA, "proxy-yolo": ProxyYolo}


class TaskModules(NamedTuple):
    """The classification head and the two maps are initialized per task."""

    criterion: nn.Module
    distiller: nn.Module  # D: current -> previous
    adapter: nn.Module    # A: previous -> current


def _encoder(cfg):
    if cfg.nnet == "resnet18":
        model = resnet18(num_features=cfg.S, is_224=cfg.use_224)
        if cfg.pretrained_net:
            path = cub_stability.load_resnet18(model, cfg.pretrained_path)
            print("Loaded ImageNet encoder from", path)
        return model
    if cfg.nnet == "resnet32":
        if cfg.pretrained_net or cfg.use_224:
            raise ValueError("ResNet-32 uses small inputs and random initialization")
        return resnet32(num_features=cfg.S)

    from .models.vit import vit_small
    state = torch.load("dino_deitsmall16_pretrain.pth", map_location="cpu", weights_only=True)
    model = vit_small(num_features=cfg.S)
    model.load_state_dict(state, strict=False)
    for name, param in model.named_parameters():
        param.requires_grad_("blocks.11" in name)
    return model


def _task_loader(loader, training, rotate):
    # Four views share one batch budget. Validation keeps the final partial batch.
    size = loader.batch_size // 4 if rotate else loader.batch_size
    return DataLoader(loader.dataset, batch_size=size, num_workers=loader.num_workers,
                      shuffle=training, drop_last=training, pin_memory=loader.pin_memory)


class OnlineDriftProjection(Distillation, PrototypeBank):
    """Learn from one contiguous block of new classes at a time."""

    _drift_eps = 1e-8
    _gate_diag_delta = 0.05
    _gate_applied_thresh = 0.90

    def __init__(self, args, cfg, device, logger):
        self.cfg, self.device, self.logger = cfg, device, logger
        self.variant = "base" if args.approach == "odp_ptr" else "study"
        self.nepochs, self.lr, self.wd = args.nepochs, args.lr, args.weight_decay
        self.lr_adapter, self.lr_backbone = cfg.lr_adapter, cfg.lr_backbone
        self.pretrained = cfg.pretrained_net
        cub_stability.configure(self, cub_stability.settings(cfg))

        self.S = cfg.S
        self.model = _encoder(cfg).to(device)
        self.heads = nn.ModuleList()
        self.old_model = self.head_ema = self.pseudo_head = None
        self.distiller_module = self.adapter_module = None

        # task_offset[t] is the number of old classes at the start of task t.
        self.classes_in_tasks, self.task_offset = [], [0]
        self.val_data_loaders = []
        self.means = torch.empty((0, self.S), device=device)
        self.covs = torch.empty((0, self.S, self.S), device=device)
        self.covs_raw = torch.empty_like(self.covs)
        self.covs_inverted = None

        self.lambda_bi = cfg.lamb if cfg.lambda_bi is None else cfg.lambda_bi
        self.lambda_aux_logit_kd = cfg.lamb if cfg.aux_logit_kd_weight is None else cfg.aux_logit_kd_weight
        self.tau_aux = cfg.tau if cfg.aux_logit_kd_tau is None else cfg.aux_logit_kd_tau
        self.dwd_mode, self.kappa = cfg.dwd_mode, cfg.kappa
        self.drift_scale, self.drift_momentum = cfg.drift_scale, cfg.drift_momentum
        self._drift_weights_ema = None
        self._kd_boost_indices_per_task = {}

    def train(self, t, trn_loader, val_loader, all_val_loader=None):
        """Fit task t using a frozen copy of the preceding encoder as teacher."""
        count = len(set(trn_loader.dataset.labels))
        self.classes_in_tasks.append(count)
        self.task_offset.append(self.task_offset[-1] + count)
        self.all_val_loader = all_val_loader if self.cfg.log_drift_every else None
        if self.cfg.classifier == "linear" or self.cfg.log_drift_every:
            self.val_data_loaders.append(val_loader)

        self.old_model = copy.deepcopy(self.model).eval().requires_grad_(False) if t else None
        self.train_backbone(t, trn_loader, val_loader, count)
        if self.cfg.dump:
            self._dump(t, model=self.model, distiller=self.distiller_module,
                       adapter_before=self.adapter_module)

        if t and self.cfg.adaptation_strategy != "none":
            self.adapt_distributions(t, trn_loader, val_loader)
        self.create_distributions(t, trn_loader, val_loader, count)
        self.prepare_classifier()
        if self.cfg.dump:
            self._dump(t, covs_inv=self.covs_inverted, means=self.means,
                       covs=self.covs, covs_raw=self.covs_raw)
        if self.cfg.classifier == "linear":
            self.train_linear_head(t)
        self.old_model = None

    def _dump(self, t, **artifacts):
        for name, obj in artifacts.items():
            if obj is not None:
                value = obj.state_dict() if isinstance(obj, nn.Module) else obj
                torch.save(value, Path(self.logger.exp_path) / f"{name}_{t}.pth")

    def _build_projection(self, kind):
        if kind == "linear":
            return nn.Linear(self.S, self.S)
        hidden = self.cfg.multiplier * self.S
        return nn.Sequential(nn.Linear(self.S, hidden), nn.GELU(), nn.Linear(hidden, self.S))

    def _task_modules(self, count, rotate):
        distiller = self._build_projection(self.cfg.distiller).to(self.device)
        adapter = self._build_projection(self.cfg.adapter).to(self.device)
        criterion = CRITERIA[self.cfg.criterion]
        head = criterion(count, self.S, self.device, smoothing=self.cfg.smoothing)
        if rotate:
            # Expand after the ordinary initialization to preserve seeded runs.
            head = criterion(4 * count, self.S, self.device, smoothing=self.cfg.smoothing)
        if self.cfg.new_head_ema_kd and hasattr(head, "head"):
            self._reset_or_init_head_ema(head.head)
        return TaskModules(head, distiller, adapter)

    def train_backbone(self, t, train, valid, count):
        rotate = t == 0 and self.cfg.rotation
        train = _task_loader(train, True, rotate)
        valid = _task_loader(valid, False, rotate)
        if not len(train):
            raise ValueError(f"No full training batch for task {t}. Reduce --batch-size.")

        modules = self._task_modules(count, rotate)
        self.heads.eval()
        groups = cub_stability.parameter_groups(self, *modules)
        lr = self.lr * 0.1 if t and not self.pretrained else self.lr
        optimizer = torch.optim.SGD(groups, lr=lr, weight_decay=self.wd, momentum=0.9)
        milestones = [int(f * self.nepochs) for f in (0.3, 0.6, 0.9)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
        # Clip the same parameter sequence regardless of learning-rate groups.
        params = [p for module in (self.model, *modules, self.heads) for p in module.parameters()]

        for epoch in range(self.nepochs):
            for module in (self.model, *modules):
                module.train()
            context = self.epoch_context(t, modules.adapter)
            stats, diagnostics = self._epoch(t, epoch, train, modules, context, optimizer, params)
            scheduler.step()
            validate = epoch == 9 if self.variant == "base" else (epoch + 1) % 10 == 0
            if validate:
                val_stats, _ = self._epoch(t, epoch, valid, modules, context)
                stats += " | Val " + val_stats
            print(f"Epoch {epoch + 1}/{self.nepochs} | Train {stats}")
            self._report_gates(diagnostics)
            period = self.cfg.log_drift_every
            if period and (epoch + 1) % period == 0:
                self._monitor_drift(t, epoch, valid)

        if hasattr(modules.criterion, "head"):
            self.heads.append(modules.criterion.head.eval().requires_grad_(False))
        self.distiller_module = modules.distiller.eval()
        # The first task has no old classes, so its forward map is untrained.
        self.adapter_module = modules.adapter.eval() if t else None

    def _epoch(self, t, epoch, loader, modules, context, optimizer=None, params=None):
        """Use identical feature, target and loss conventions for both splits."""
        training = optimizer is not None
        if not training:
            for module in (self.model, *modules):
                module.eval()
        criterion, distiller, adapter = modules
        diagnostics = Counter()
        totals = torch.zeros(5, device=self.device, dtype=torch.float64)
        samples = 0
        with torch.set_grad_enabled(training):
            for images, targets in loader:
                if t == 0 and self.cfg.rotation:
                    images, targets = compute_rotations(images, targets, self.classes_in_tasks[t])
                images = images.to(self.device, non_blocking=True)
                targets = (targets - self.task_offset[t]).to(self.device, non_blocking=True)
                if training:
                    optimizer.zero_grad()
                features = self.model(images)
                if training and epoch < int(0.01 * self.nepochs):
                    features = features.detach()  # Warm up the head before the encoder.
                loss, logits = criterion(features, targets)
                total, alignment, kd, repel, diag = self.batch_objective(
                    t, epoch, loss, features, images, logits, distiller,
                    adapter, criterion, targets, context, training)
                if training:
                    total.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    if self.cfg.new_head_ema_kd and hasattr(criterion, "head"):
                        self._update_head_ema(criterion.head)
                diagnostics.update(diag)
                samples += len(images)
                with torch.no_grad():
                    totals[:4] += torch.stack((loss, alignment, kd, repel)) * len(images)
                    if logits is not None:
                        totals[4] += (logits.argmax(dim=1) == targets).sum()

        ce, align, kd, proto, acc = (totals / max(samples, 1)).tolist()
        line = f"Loss {ce:.3f} Align {align:.3f} KD {kd:.3f} Proto {proto:.3f} Acc {acc:.2%}"
        if training and self.cfg.alpha > 0:
            line += f" AC {diagnostics['ac']/len(loader):.3f} Det {diagnostics['det']/len(loader):.5f}"
        return line, diagnostics

    def _report_gates(self, stats):
        if stats["g_count"]:
            names = ("conf", "proto", "floor", "final")
            print("Gates", *(f"{n}={stats['g_'+n+'_sum']/stats['g_count']:.3f}" for n in names))
        n = stats["sample_total"]
        if n:
            c = max(1, stats["conf_count"])
            print(f"Conflicts {stats['conf_count']/n:.1%} Strong {stats['strong_conf_count']/n:.1%} "
                  f"Gated {stats['gate_on_conf_count']/c:.1%} "
                  f"Suppression {stats['supp_mass']/max(stats['raw_mass'], 1e-8):.1%} "
                  f"Gap {stats['conf_gap_sum']/c:.3f} Gate {stats['conf_gate_sum']/c:.3f}")

    def _monitor_drift(self, t, epoch, valid):
        # Iterating a DataLoader consumes RNG even when shuffle is disabled.
        training = self.model.training
        try:
            self.model.eval()
            with torch.random.fork_rng(devices=[]):
                self._snapshot_drift_metrics(t, epoch, valid)
        finally:
            self.model.train(training)
