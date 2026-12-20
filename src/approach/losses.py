"""ODP objectives shared by training and validation.

The distiller maps current features to the old space. The adapter maps old
features forward. Drift estimates set detached weights for the old-class KD.
"""

import copy
from typing import NamedTuple, Optional

import torch
from torch import nn
import torch.nn.functional as F

from . import cub_stability, odp_utils


def compute_rotations(images, targets, total_classes):
    """Give each quarter-turn its own block of class labels on the first task."""
    turns = range(1, 4)
    views = [images] + [torch.rot90(images, k, (2, 3)) for k in turns]
    labels = [targets] + [targets + k * total_classes for k in turns]
    return torch.cat(views), torch.cat(labels)


def loss_ac(features, beta):
    """Encourage feature diversity until each Cholesky diagonal reaches beta."""
    cov = torch.cov(features.T)
    factor = odp_utils.cholesky_for_ac(cov)
    return -torch.diag(factor).clamp(max=beta).mean(), torch.det(cov)


class EpochContext(NamedTuple):
    """Frozen class statistics shared across batches of one epoch."""

    projected: Optional[torch.Tensor] = None  # old means in the current space
    precision: Optional[torch.Tensor] = None  # inverse covariances in the old space


class Distillation:
    """Loss terms and diagnostics for the ODP trainer."""

    @torch.no_grad()
    def epoch_context(self, t, adapter):
        count = self.task_offset[t]
        if not count:
            return EpochContext()

        projected = precision = None
        if self.cfg.proto_contrast or self.cfg.kd_gate_mode in ("proto", "hybrid"):
            mapper = self._get_drift_adapter(t, adapter)
            if mapper is not None:
                projected = mapper(self.means[:count])
        if self.cfg.proto_contrast and self.cfg.proto_contrast_metric == "maha":
            covs = self.covs[:count].clone()
            for i in range(count):
                covs[i] = self.shrink_cov(covs[i], self.cfg.shrink)
            precision = torch.linalg.inv(covs)
        return EpochContext(projected, precision)

    def batch_objective(self, t, epoch, loss, features, images, logits, distiller,
                        adapter, criterion, targets, context, training):
        """Return total, feature KD, logit KD, repulsion, and additive diagnostics."""
        def ramp(fraction):
            return min(1.0, (epoch + 1) / max(1, int(fraction * self.nepochs)))

        total = loss
        alignment = kd = repel = loss.new_zeros(())
        diagnostics = {}
        align = t > 0 and self.cfg.distillation in ("projected_bi", "projected", "feature")
        use_kd = (t > 0 and self.cfg.aux_logit_kd and len(self.heads) > 0
                  and self.cfg.criterion == "ce")
        transfer = t > 0 and training and self.cfg.use_transfer_backbone

        # The frozen teacher is in eval mode. All three branches share its output.
        if align or use_kd or transfer:
            with torch.no_grad():
                old = self.old_model(images)

        if align:
            if self.cfg.distillation == "projected_bi":
                alignment = self.distill_bidirectional(features, old, distiller, adapter)
                total = total + alignment
            else:
                prediction = distiller(features) if self.cfg.distillation == "projected" else features
                alignment = F.mse_loss(prediction, old)
                total = total + self.cfg.lamb * alignment

        if training:
            total = cub_stability.add_perturbation(self, total, t, features, criterion, targets)
        if use_kd:
            kd, diagnostics = self._weighted_kd_logits(
                t, features, old, logits, adapter, context.projected, training)
            total = total + (self.lambda_aux_logit_kd * ramp(self.cfg.kd_rampup_fraction)) * kd
        if t > 0 and self.cfg.proto_contrast:
            repel = self._proto_repel_loss(t, features, distiller, context)
            scale = self.cfg.proto_contrast_weight * ramp(self.cfg.proto_contrast_rampup_fraction)
            total = total + scale * repel
        if transfer:
            with torch.no_grad():
                target = (self._get_drift_adapter(t, adapter) or adapter)(old)
            scale = self.cfg.transfer_backbone_weight * ramp(self.cfg.transfer_backbone_rampup_fraction)
            total = total + scale * F.mse_loss(features, target)
        if training and self.cfg.alpha > 0:
            ac, determinant = loss_ac(features, self.cfg.beta)
            total += self.cfg.alpha * ac
            diagnostics.update(ac=ac.detach().item(),
                               det=determinant.detach().abs().clamp(max=1e8).item())
        return total, alignment, kd, repel, diagnostics

    def distill_bidirectional(self, current, old, distiller, adapter):
        """Align both spaces and penalize round-trip reconstruction errors."""
        def mse(prediction, target):
            return F.mse_loss(prediction, target, reduction="none").mean(dim=1).mean()

        predicted_old = distiller(current)
        predicted_new = adapter(old)
        direct = mse(predicted_old, old) + mse(predicted_new, current.detach())
        # The reconstruction targets are fixed. Joint routing also lets the
        # round trip through D and A update the current encoder (paper Eq. 5).
        joint = self.cfg.cycle_gradient == "joint"
        cycle = mse(adapter(predicted_old if joint else predicted_old.detach()), current.detach())
        cycle = cycle + mse(distiller(predicted_new if joint else predicted_new.detach()), old)
        loss = self.lambda_bi * direct + self.cfg.lambda_cycle * cycle
        if self.cfg.lambda_iso > 0:
            penalty = self._orthonorm_penalty(distiller) + self._orthonorm_penalty(adapter)
            loss += self.cfg.lambda_iso * penalty
        if self.cfg.pair_preserve and self.cfg.lambda_pair > 0:
            loss += self.cfg.lambda_pair * (self._pairwise_geom_loss(current.detach(), predicted_new)
                                        + self._pairwise_geom_loss(old, predicted_old))
        return loss

    def _orthonorm_penalty(self, module):
        """Penalize deviations of W.T @ W from identity for each linear map."""
        penalty = torch.zeros((), device=self.device)
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                weight = layer.weight
                identity = torch.eye(weight.shape[1], device=weight.device, dtype=weight.dtype)
                penalty = penalty + torch.norm(weight.T @ weight - identity, p="fro") ** 2
        return penalty

    @staticmethod
    def _pairwise_geom_loss(reference, prediction):
        """Match pairwise cosine similarities on at most 128 shared examples."""
        if len(reference) > 128:
            indices = torch.randperm(len(reference), device=reference.device)[:128]
            reference, prediction = reference[indices], prediction[indices]

        def similarity(z):
            return F.normalize(z, dim=1) @ F.normalize(z, dim=1).T

        return F.mse_loss(similarity(prediction), similarity(reference))

    def _get_drift_adapter(self, t, adapter_current):
        if t == 0:
            return None
        if self.cfg.ablation_mode == "kd_only":
            return self.adapter_module
        return odp_utils.drift_adapter(self, adapter_current)

    @torch.no_grad()
    def _compute_class_drift_weights(self, adapter, t):
        """Measure old-class displacement using only the stored means."""
        count = self.task_offset[t]
        if not count or adapter is None:
            return torch.ones(count, device=self.device)
        means = self.means[:count]
        drift = torch.norm(adapter(means) - means, p=2, dim=1)
        return odp_utils.class_weights(self, drift / (drift.max() + self._drift_eps), t)

    @torch.no_grad()
    def _logit_weights(self, t, adapter, width):
        """Apply optional class boosting before matching the rotation head width."""
        weights = self._compute_class_drift_weights(self._get_drift_adapter(t, adapter), t)
        count = weights.numel()
        if not count:
            return weights
        k = min(self.cfg.kd_boost_topk, count)
        if k > 0:
            # Fix the boosted subset once per task and keep the stored EMA intact.
            choices = self._kd_boost_indices_per_task
            if t not in choices:
                if self.cfg.kd_boost_permute:
                    choices[t] = torch.randperm(count, device=self.device)[:k].clone()
                else:
                    choices[t] = weights.topk(k, sorted=False).indices
            weights = weights.clone()
            weights[choices[t]] *= self.cfg.kd_boost_factor
        if count == width:
            return weights
        if width % count == 0:
            return weights.repeat_interleave(width // count)
        return weights.repeat((width + count - 1) // count)[:width]

    def _weighted_kd_logits(self, t, features, old, logits, adapter, projected, training):
        """Weight teacher probabilities per class, then gate the loss per image."""
        with torch.no_grad():
            teacher = odp_utils.old_logits(self, old)
        student = odp_utils.old_logits(self, features)
        weights = self._logit_weights(t, adapter, teacher.shape[1])
        temperature = max(self.tau_aux, 1e-6)
        log_q = torch.log_softmax(student / temperature, dim=1)
        p = torch.softmax(teacher / temperature, dim=1)
        target = weights * p if weights.numel() else p
        raw = -(target * log_q).sum(dim=1)
        if self.cfg.kd_gate_mode == "off" and not self.cfg.kd_conflict_aware:
            return raw.mean(), {}

        with torch.no_grad():
            if self.tau_aux != temperature:
                p = torch.softmax(teacher / self.tau_aux, dim=1)
            gates, gap = self._sample_gates(features, logits, projected, p, weights)
        gate = gates["final"]
        gated = raw if gate is None else raw * gate
        stats = self._gate_stats(gates, gap, raw, gated) if training else {}
        return gated.mean(), stats

    def _sample_gates(self, features, logits, projected, probabilities, weights):
        """Take the largest active gate so either signal can preserve distillation."""
        mode = self.cfg.kd_gate_mode
        old_max, index = probabilities.max(dim=1)
        conflict = proto = floor = gap = None
        if mode != "proto" and logits is not None:
            new_max = torch.softmax(logits / self.tau_aux, dim=1).max(dim=1).values
            gap = old_max - new_max
            conflict = torch.sigmoid(self.cfg.kd_conflict_gamma * gap)
            if mode == "off":  # bounded conflict-aware gate
                low = self.cfg.kd_conflict_wmin
                conflict = low + (self.cfg.kd_conflict_wmax - low) * conflict
        if mode in ("proto", "hybrid") and projected is not None and projected.numel():
            similarity = F.normalize(features, dim=1) @ F.normalize(projected, dim=1).T
            nearest = similarity.max(dim=1).values
            proto = torch.sigmoid(self.cfg.kd_proto_gamma * (nearest - self.cfg.kd_proto_thresh))

        final = conflict
        if mode in ("proto", "hybrid", "conflict"):
            drift = weights[index] if weights.numel() else torch.zeros_like(old_max)
            floor = self.cfg.kd_floor_min + (self.cfg.kd_floor_max - self.cfg.kd_floor_min) * drift
            if proto is not None:
                final = proto if conflict is None else torch.maximum(conflict, proto)
            if final is not None:
                final = torch.maximum(final, floor)
        return dict(conf=conflict, proto=proto, floor=floor, final=final), gap

    @torch.no_grad()
    def _gate_stats(self, gates, gap, raw, gated):
        """Accumulate means by example and suppression only on conflict examples."""
        count = len(raw)
        stats = {f"g_{name}_sum": value.mean().item() * count
                 for name, value in gates.items() if value is not None}
        gate = gates["final"]
        if gate is not None:
            stats["g_count"] = count
        if self.cfg.print_gate_diag and gap is not None:
            mask = gap > 0
            stats.update(
                sample_total=count,
                conf_count=mask.sum().item(),
                strong_conf_count=(gap > self._gate_diag_delta).sum().item(),
                gate_on_conf_count=(mask & (gate < self._gate_applied_thresh)).sum().item(),
                raw_mass=raw[mask].sum().item(),
                supp_mass=(raw[mask] - gated[mask]).sum().item(),
                conf_gap_sum=gap[mask].sum().item(),
                conf_gate_sum=gate[mask].sum().item(),
            )
        return stats

    def _proto_repel_loss(self, t, features, distiller, context):
        """Apply a hinge to the nearest old classes under the chosen metric."""
        metric = self.cfg.proto_contrast_metric
        margin = self.cfg.proto_contrast_margin
        topk = self.cfg.proto_contrast_topk
        if metric == "maha":
            # The margin is a squared distance in the old feature space.
            if context.precision is None:
                return features.new_zeros(())
            means = self.means[:self.task_offset[t]].detach()
            diff = distiller(features).unsqueeze(1) - means.unsqueeze(0)
            scores = torch.einsum("bcs,csd,bcd->bc", diff, context.precision, diff).clamp_min_(0.0)
        elif context.projected is None or not context.projected.numel():
            return features.new_zeros(())
        elif metric == "cos":
            scores = F.normalize(features, dim=1) @ F.normalize(context.projected, dim=1).T
        else:
            scores = torch.cdist(features, context.projected, p=2)
        if 0 < topk < scores.shape[1]:
            scores = scores.topk(topk, dim=1, largest=metric == "cos").values
        violation = scores - (1.0 - margin) if metric == "cos" else margin - scores
        return F.relu(violation).mean()

    def _reset_or_init_head_ema(self, head):
        """Rebuild the moving average when the class or rotation count changes."""
        def shapes(module):
            return [p.shape for p in module.parameters()]

        if self.head_ema is None or shapes(self.head_ema) != shapes(head):
            self.head_ema = copy.deepcopy(head).to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def _update_head_ema(self, head):
        if self.head_ema is None:
            return
        momentum = self.cfg.new_head_ema_m
        for average, value in zip(self.head_ema.parameters(), head.parameters()):
            average.copy_(momentum * average + (1 - momentum) * value)
