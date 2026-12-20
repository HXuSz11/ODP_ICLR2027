"""Offline regression tests for ODP presets, weight paths and evaluation."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from approach import odp_utils as ops
from approach.losses import Distillation
from approach.odp import OnlineDriftProjection
from train import class_counts, parse_args, weighted_scores
import run


class TestPresets(unittest.TestCase):
    def test_eight_presets(self):
        for dataset, (key, count, period) in run.DATASETS.items():
            for tasks in (10, 20):
                with self.subTest(dataset=dataset, tasks=tasks):
                    launcher = ROOT / "scripts" / f"{dataset}_{tasks}x{count//tasks}_odp.sh"
                    self.assertIn(f"run.py\" {dataset} --tasks {tasks} ", launcher.read_text())
                    a, o, cls = parse_args(run.arguments(dataset, tasks, 23))
                    self.assertEqual(class_counts(a), [count//tasks] * tasks)
                    self.assertEqual((a.datasets, a.nepochs, a.batch_size, a.seed), ([key], 200, 256, 23))
                    self.assertEqual(a.approach, run.STUDY)
                    self.assertIs(cls, OnlineDriftProjection)
                    self.assertEqual(o.cycle_gradient, "outer")
                    self.assertEqual(o.use_224, dataset in ("imagenet100", "cub200"))
                    self.assertEqual(o.pretrained_net, dataset == "cub200")
                    self.assertEqual(o.log_drift_every, period)
                    self.assertFalse(o.adapt_train)
                    self.assertTrue(o.aux_logit_kd and o.proto_contrast and o.rotation and o.normalize)
                    self.assertEqual((o.distillation, o.dwd_mode), ("projected_bi", "supplied"))
                    self.assertEqual((o.S, o.lambda_bi, o.lambda_cycle, o.aux_logit_kd_weight), (64, 5, 1, 5))
                    self.assertEqual((o.aux_logit_kd_tau, o.kd_rampup_fraction), (2, 0.3))
                    self.assertEqual(o.pair_preserve, dataset != "cub200")
                    self.assertEqual(o.fp_use_grad_norm, dataset == "cub200")
                    self.assertEqual(o.rho_ce, 0.5 if dataset == "cub200" else 0.)

    def test_alternate_profiles(self):
        args, _, _ = parse_args(run.arguments("tiny", 10, 0, first=10))
        self.assertEqual(class_counts(args), [10, 22]+[21]*8)
        for module in ("base", "study"):
            a, o, _ = parse_args(run.arguments("cub200", 20, 0, module, "gatf"))
            self.assertEqual((o.S, o.lambda_bi, o.lambda_cycle), (32, 0.5, 0.5))
            self.assertEqual((o.DA_lr, o.DA_wd, o.lambda_fp_gn, o.lambda_fp_ce), (0.05, 1e-4, 1., 1.))
            self.assertEqual(a.approach, run.STUDY if module == "study" else run.BASE)
            self.assertEqual(o.adapt_train, module == "base")

    def test_shared_learner(self):
        for module, profile in (("study", "odp"), ("base", "odp_ptr")):
            args, opts, learner = parse_args(run.arguments("tiny", 10, 0, module))
            self.assertIs(learner, OnlineDriftProjection)
            self.assertEqual(args.approach, profile)
            self.assertEqual(opts.log_drift_every, 0)

    def test_metric(self):
        out = weighted_scores(np.array([[.5, 0], [.25, 1.]]), [10, 20])
        np.testing.assert_allclose(out, [.5, .75])


class TestAlignment(unittest.TestCase):
    def test_round_trip_gradients(self):
        """Compare both gradient paths to scalar maps A(x)=2x and D(x)=3x."""
        for route in ("outer", "joint"):
            with self.subTest(route=route):
                args = run.arguments("tiny", 10, 0) + ["--cycle-gradient", route]
                _, cfg, _ = parse_args(args)
                cfg.pair_preserve = False
                learner = Distillation()
                learner.cfg, learner.lambda_bi = cfg, 0.0  # isolate cycle loss
                student = torch.tensor([[1.0]], requires_grad=True)
                teacher = torch.tensor([[2.0]])
                a = torch.tensor(2.0, requires_grad=True)
                d = torch.tensor(3.0, requires_grad=True)
                loss = learner.distill_bidirectional(student, teacher, lambda x: d*x, lambda x: a*x)
                loss.backward()
                self.assertEqual(loss.item(), 125.0)
                # The targets stay detached even when the maps are trained jointly.
                gradients = (student.grad.item(), a.grad.item(), d.grad.item())
                expected = (60., 150., 100.) if route == "joint" else (0., 30., 80.)
                self.assertEqual(gradients, expected)


class TestWeights(unittest.TestCase):
    def test_ema(self):
        x = torch.tensor([0.1, 0.9], requires_grad=True)
        m = SimpleNamespace(dwd_mode="supplied", drift_scale=1., drift_momentum=.5, _drift_weights_ema=None)
        w1 = ops.class_weights(m, x, 1)
        w2 = ops.class_weights(m, x.flip(0), 1)
        self.assertFalse(w2.requires_grad)
        torch.testing.assert_close(w1, x.sigmoid())
        torch.testing.assert_close(w2, (x.sigmoid()+x.flip(0).sigmoid())/2)

    def test_normalization_and_controls(self):
        x = torch.linspace(0., 1., 10, requires_grad=True)
        m = SimpleNamespace(dwd_mode="normalized", kappa=1.5)
        w = ops.class_weights(m, x, 2)
        self.assertFalse(w.requires_grad)
        self.assertAlmostEqual(w.mean().item(), 1., places=6)
        self.assertTrue((w[1:] > w[:-1]).all())
        m.dwd_mode = "permuted"
        state = torch.random.get_rng_state()
        first = ops.class_weights(m, x, 2)
        torch.testing.assert_close(first.sort().values, w)
        torch.testing.assert_close(ops.class_weights(m, x, 2), first)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        m.dwd_mode = "uniform"
        torch.testing.assert_close(ops.class_weights(m, x, 2), torch.ones_like(x))

    def test_rotation_and_adapter(self):
        m = SimpleNamespace(heads=[nn.Linear(4, 8), nn.Linear(4, 3)],
                            classes_in_tasks=[2, 3, 4], dwd_mode="normalized", adapter_module=nn.Identity())
        feature = torch.randn(5, 4)
        current = nn.Identity()
        expected = torch.cat([m.heads[0](feature)[:, :2], m.heads[1](feature)], dim=1)
        torch.testing.assert_close(ops.old_logits(m, feature), expected)
        self.assertIs(ops.drift_adapter(m, current), current)
        m.dwd_mode = "supplied"
        self.assertEqual(ops.old_logits(m, feature).size(1), 11)
        self.assertIs(ops.drift_adapter(m, current), m.adapter_module)

    def test_rank_deficient_covariance(self):
        x = torch.randn(4, 64)
        cov = torch.cov(x.T)
        mvn = ops.safe_mvn(torch.zeros(64), cov)
        self.assertTrue(torch.isfinite(mvn.sample((16,))).all())
        inv = ops.invert_covariances(torch.stack([torch.eye(8), torch.zeros(8, 8)]))
        self.assertTrue(torch.isfinite(inv).all())
        torch.testing.assert_close(inv[0], torch.eye(8))


if __name__ == "__main__":
    unittest.main()
