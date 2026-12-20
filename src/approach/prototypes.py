"""Gaussian class statistics, prototype transport and evaluation for ODP."""

import csv
import random
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import odp_utils
from .losses import loss_ac
from .views import ClassDirectoryDataset, ClassMemoryDataset


class SampledDataset(Dataset):
    """Draw a class uniformly, then sample one feature from its Gaussian."""

    def __init__(self, distributions, samples, task_offset):
        self.distributions = distributions
        self.samples = samples
        self.total_classes = task_offset[-1]

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        target = random.randint(0, self.total_classes - 1)
        return self.distributions[target].sample(), target


def _class_view(images, mask, transform):
    """Build a single-class view for either file paths or in-memory pixels."""
    if isinstance(images, list):
        paths = [images[i] for i in np.flatnonzero(mask)]
        return ClassDirectoryDataset(paths, transform)
    return ClassMemoryDataset(images[mask], transform)


def _sgd(parameters, lr, milestones):
    optimizer = torch.optim.SGD(parameters, lr=lr, weight_decay=5e-4, momentum=0.9)
    return optimizer, torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)


class PrototypeBank:
    """Mixin for a learner whose class IDs are contiguous across tasks.

    The bank stores means and covariances in global class order. At a task
    boundary, transport the previous rows first, then append the new classes.
    Raw covariances record the estimates at each class's first appearance.
    """

    def _class_features(self, dataset, workers):
        """Keep each evaluation batch together with its horizontal flips."""
        loader = DataLoader(dataset, batch_size=128, num_workers=workers)
        features = torch.empty((2 * len(dataset), self.S), device=self.device)
        start = 0
        for images in loader:
            images = images.to(self.device, non_blocking=True)
            size = len(images)
            features[start:start + size] = self.model(images)
            features[start + size:start + 2 * size] = self.model(images.flip(3))
            start += 2 * size
        return features

    def _regularize(self, cov):
        cov = self.shrink_cov(cov, self.cfg.shrink)
        if self.cfg.adaptation_strategy == "diag":
            return torch.diag(cov.diagonal())
        return cov

    @torch.no_grad()
    def create_distributions(self, t, trn_loader, val_loader, num_classes_in_t):
        """Estimate new Gaussians on training images using evaluation transforms."""
        data = trn_loader.dataset
        labels = np.asarray(data.labels)
        self.model.eval()
        means = torch.empty((num_classes_in_t, self.S), device=self.device)
        covs = torch.empty((num_classes_in_t, self.S, self.S), device=self.device)
        raw = torch.empty_like(covs)
        for c in range(num_classes_in_t):
            class_id = self.task_offset[t] + c
            view = _class_view(data.images, labels == class_id, val_loader.dataset.transform)
            features = self._class_features(view, trn_loader.num_workers)
            means[c] = features.mean(0)
            estimate = torch.cov(features.T)
            raw[c] = estimate
            covs[c] = self._regularize(estimate)
            if covs[c].isnan().any():
                raise RuntimeError(f"NaN in covariance matrix of class {class_id}")

        self.means = torch.cat((self.means, means))
        self.covs = torch.cat((self.covs, covs))
        self.covs_raw = torch.cat((self.covs_raw, raw))

    def get_adapter_optimizer(self, parameters, milestones=(30, 60, 90)):
        return _sgd(parameters, self.lr_adapter, milestones)

    def get_pseudo_head_optimizer(self, parameters, milestones=(15,)):
        return _sgd(parameters, 0.1, milestones)

    def adapt_distributions(self, t, trn_loader, val_loader):
        """Warm-start the old-to-new map and optionally refine it on current data."""
        self.model.eval()
        adapter = self._build_projection(self.cfg.adapter).to(self.device, non_blocking=True)
        if self.adapter_module is not None:
            try:
                adapter.load_state_dict(self.adapter_module.state_dict(), strict=self.variant == "base")
            except RuntimeError as exc:
                print(f"Adapter warm start failed: {exc}")

        if self.cfg.adapt_train:
            self._refine_adapter(adapter, trn_loader, val_loader)
        if self.cfg.dump:
            torch.save(adapter.state_dict(), f"{self.logger.exp_path}/adapter_after_{t}.pth")

        self._transport(t, adapter.eval())
        # The base run keeps the joint-training map for the next task's drift scores.
        if self.variant != "base":
            adapter.zero_grad(set_to_none=True)
            self.adapter_module = adapter

    def _refine_adapter(self, adapter, trn_loader, val_loader):
        """Fit the map between frozen encoders, dropping partial training batches."""
        train = DataLoader(trn_loader.dataset, batch_size=trn_loader.batch_size,
                           num_workers=trn_loader.num_workers, shuffle=True, drop_last=True)
        valid = DataLoader(val_loader.dataset, batch_size=val_loader.batch_size,
                           num_workers=val_loader.num_workers)
        optimizer, scheduler = self.get_adapter_optimizer(adapter.parameters())
        for epoch in range(self.nepochs // 2):
            adapter.train()
            mse_sum = ac_sum = det_sum = 0.0
            for images, _ in train:
                images = images.to(self.device, non_blocking=True)
                optimizer.zero_grad()
                with torch.no_grad():
                    new = self.model(images)
                    old = self.old_model(images)
                projected = adapter(old)
                mse = F.mse_loss(projected, new)
                penalty = 0.0
                if self.cfg.alpha > 0:
                    penalty, det = loss_ac(projected, self.cfg.beta)
                    ac_sum += float(penalty.detach())
                    det_sum += float(det.detach().abs().clamp(max=1e8))
                (mse + self.cfg.alpha * penalty).backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                mse_sum += float(len(images) * mse.detach())
            scheduler.step()

            # Iterating a loader consumes RNG state. Keep each protocol's cadence.
            val_sum = 0.0
            validate = epoch == 9 if self.variant == "base" else epoch % 10 == 9
            if validate:
                adapter.eval()
                with torch.no_grad():
                    for images, _ in valid:
                        images = images.to(self.device, non_blocking=True)
                        new = self.model(images)
                        projected = adapter(self.old_model(images))
                        val_sum += float(len(images) * F.mse_loss(projected, new))

            steps = max(1, len(train))
            print(f"Epoch: {epoch} Train loss: {mse_sum / max(1, len(train.dataset)):.2f} "
                  f"Val loss: {val_sum / max(1, len(valid.dataset)):.2f} "
                  f"Singularity: {ac_sum / steps:.3f} Det: {det_sum / steps:.5f}")

    @torch.no_grad()
    def _transport(self, t, adapter):
        """Push means directly or re-estimate moments from transported samples."""
        count = self.task_offset[t]
        # Computing drift also updates the running weights, even without blending.
        weights = self._compute_class_drift_weights(adapter, t)
        if self.cfg.adaptation_strategy == "mean":
            old = self.means[:count]
            projected = adapter(old)
            if self.cfg.drift_proto_blend and count:
                projected = old + weights[:, None] * (projected - old)
            self.means[:count] = projected
            return

        if self.cfg.adaptation_strategy not in ("full", "diag"):
            return
        for c in range(count):
            mean, cov = self.means[c], self.covs[c]
            samples = odp_utils.safe_mvn(mean, cov).sample((self.cfg.N,))
            if samples.isnan().any():
                raise RuntimeError(f"NaN in sampled features for class {c}")
            projected = adapter(samples)
            new_mean = projected.mean(0)
            new_cov = self._regularize(torch.cov(projected.T))
            if self.cfg.drift_proto_blend:
                w = weights[c] if weights.numel() else 1.0
                new_mean = mean + w * (new_mean - mean)
                new_cov = (1 - w) * cov + w * new_cov
            self.means[c], self.covs[c] = new_mean, new_cov

    @torch.no_grad()
    def shrink_cov(self, cov, alpha1=1.0, alpha2=0.0):
        """Scale diagonal and off-diagonal means, or add fixed jitter for alpha2=-1."""
        eye = torch.eye(cov.size(0), device=cov.device)
        if alpha2 == -1.0:
            return cov + alpha1 * eye
        result = cov + alpha1 * cov.diagonal().mean() * eye
        if alpha2 and cov.size(0) > 1:
            result = result + alpha2 * cov[eye == 0].mean() * (1 - eye)
        return result

    @torch.no_grad()
    def norm_cov(self, cov):
        """Convert a batch of class covariances to correlation matrices."""
        std = (cov.diagonal(dim1=1, dim2=2) + 1e-12).sqrt()
        return cov / (std.unsqueeze(2) @ std.unsqueeze(1) + 1e-12)

    @torch.no_grad()
    def prepare_classifier(self):
        """Cache precision matrices while preserving the bank for the next task."""
        covs = self.covs.clone()
        for i, cov in enumerate(covs):
            covs[i] = self.shrink_cov(cov, 3)
        if self.cfg.normalize:
            covs = self.norm_cov(covs)
        self.covs_inverted = odp_utils.invert_covariances(covs)

    def _distances(self, features):
        if self.cfg.classifier != "bayes":
            return torch.cdist(features, self.means)
        means = self.means
        if self.cfg.normalize:
            features = F.normalize(features, dim=-1)
            means = F.normalize(means, dim=-1)
        diff = features[:, None] - means
        row = diff.unsqueeze(2) @ self.covs_inverted
        return (row @ diff.unsqueeze(3)).squeeze(-1).squeeze(-1)

    @torch.no_grad()
    def eval(self, t, val_loader):
        """Report task-aware and task-agnostic accuracy from the same scores."""
        self.model.eval()
        correct_tag = correct_taw = total = 0
        start = self.task_offset[t]
        end = start + self.classes_in_tasks[t]
        for images, target in val_loader:
            features = self.model(images.to(self.device, non_blocking=True))
            if self.cfg.classifier == "linear":
                scores = self.pseudo_head(features)
                predict = torch.argmax
            else:
                scores = self._distances(features)
                predict = torch.argmin
            tag = predict(scores, dim=1)
            taw = predict(scores[:, start:end], dim=1) + start
            correct_tag += (tag.cpu() == target).sum().item()
            correct_taw += (taw.cpu() == target).sum().item()
            total += target.numel()
        if not total:
            raise ValueError(f"Empty evaluation loader for task {t}")
        return 0, correct_taw / total, correct_tag / total

    def train_linear_head(self, t):
        """Train the optional linear classifier using only sampled features."""
        distributions = [odp_utils.safe_mvn(m, c) for m, c in zip(self.means, self.covs)]
        dataset = SampledDataset(distributions, 10_000, self.task_offset)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)
        head = nn.Linear(self.S, self.task_offset[-1]).to(self.device)
        optimizer, scheduler = self.get_pseudo_head_optimizer(head.parameters())

        for epoch in range(30):
            head.train()
            train_loss = 0.0
            for features, targets in loader:
                features = features.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                optimizer.zero_grad()
                loss = F.cross_entropy(head(features), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                train_loss += float(len(features) * loss.detach())
            scheduler.step()
            print(f"Epoch: {epoch} Linear head Train loss: {train_loss / len(dataset):.2f}")

        self.pseudo_head = head.eval()
        with torch.no_grad():
            batches = []
            for val_loader in self.val_data_loaders:
                for images, _ in val_loader:
                    features = self.model(images.to(self.device, non_blocking=True))
                    batches.append(head(features))
            if batches:
                logits = torch.cat(batches)
                offsets = self.task_offset[:t + 2]
                averages = [float(logits[:, a:b].mean()) for a, b in zip(offsets, offsets[1:])]
                print(f"Logits per task: {averages}")

    @torch.no_grad()
    def _snapshot_drift_metrics(self, t, epoch, val_loader=None):
        """Measure prototype error using held-out images of earlier tasks only."""
        if not t:
            return
        history = getattr(self, "all_val_loader", None)
        loaders = [dl for dl in history[:t] if dl is not None] if history is not None else []
        loaders = loaders or self.val_data_loaders[:t]
        if not loaders:
            return

        reference = val_loader if val_loader is not None else loaders[-1]
        transform = getattr(reference.dataset, "transform", None)
        workers = getattr(reference, "num_workers", 0)
        sources = [dl.dataset.images for dl in loaders]
        if isinstance(sources[-1], list):
            images = list(chain.from_iterable(sources))
        else:
            images = np.concatenate(sources)
        labels = np.concatenate([dl.dataset.labels for dl in loaders])

        count = self.task_offset[t]
        observed = torch.full((count, self.S), float("nan"), device=self.device)
        for c in range(count):
            view = _class_view(images, labels == c, transform)
            if len(view):
                observed[c] = self._class_features(view, workers).mean(0)

        valid = observed.isfinite().all(dim=1)
        if valid.any():
            error = (observed[valid] - self.means[:count][valid]).norm(dim=1)
            indices = valid.nonzero(as_tuple=True)[0]
            directory = Path(getattr(self.logger, "exp_path", "."))
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"drift_task{t}_epoch{epoch}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["class", "mu_l2"])
                writer.writerows(zip(indices.tolist(), error.tolist()))
