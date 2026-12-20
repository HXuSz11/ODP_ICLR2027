"""Offline checks of the CUB-200 training options. No images or downloads."""
import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from approach import cub_stability as cub
from approach.criterions.ce import CE


def owner(pretrained=True, **options):
    obj = SimpleNamespace(pretrained=pretrained, lr=0.1, lr_backbone=0.01,
                          lr_adapter=0.01, wd=5e-4, model=nn.Linear(2, 3),
                          heads=nn.ModuleList([nn.Linear(3, 2)]))
    cub.configure(obj, options)
    return obj


class TestCub(unittest.TestCase):
    def test_parser(self):
        parser = argparse.ArgumentParser()
        cub.add_arguments(parser)
        defaults = owner(**vars(parser.parse_args([])))
        self.assertIsNone(defaults.pretrained_path)
        self.assertEqual(defaults.rho_ce, 0)
        args = parser.parse_args((
            "--rho-ce 0.5 --lambda-fp-ce 1 --fp-use-grad-norm --lambda-fp-gn 1 "
            "--DA-lr 0.05 --DA-wd 1e-4 --cutmix-alpha 0 --mixup-alpha 0 "
            "--pretrained-path weights.pth"
        ).split())
        obj = owner(**vars(args))
        self.assertEqual((obj.DA_lr, obj.DA_wd, obj.pretrained_path), (0.05, 1e-4, "weights.pth"))
        self.assertTrue(obj.fp_use_grad_norm)
        with self.assertRaises(TypeError):
            owner(rho_ce_typo=1.0)
        for key in ["cutmix_alpha", "mixup_alpha"]:
            with self.assertRaises(ValueError):
                owner(**{key: 0.1})

    def test_optimizer_groups(self):
        head, d, a = (nn.Linear(3, 3) for _ in range(3))
        obj = owner(DA_lr=0.05, DA_wd=1e-4)
        groups = cub.parameter_groups(obj, head, d, a)
        expected = [id(p) for m in [obj.model, head, d, a, obj.heads] for p in m.parameters()]
        self.assertCountEqual([id(p) for group in groups for p in group["params"]], expected)
        opt = torch.optim.SGD(groups, lr=obj.lr, weight_decay=obj.wd)
        self.assertEqual([(g["lr"], g["weight_decay"]) for g in opt.param_groups],
                         [(0.01, 5e-4), (0.1, 5e-4), (0.05, 1e-4), (0.05, 1e-4), (0.1, 5e-4)])
        self.assertIs(opt.param_groups[1]["params"][-1], obj.model.bias)
        scratch = owner(pretrained=False)
        flat = cub.parameter_groups(scratch, head, d, a)
        self.assertEqual([id(p) for p in flat],
                         [id(p) for m in [scratch.model, head, d, a, scratch.heads] for p in m.parameters()])
        original = cub.parameter_groups(owner(), head, d, a)
        self.assertNotIn("lr", original[2])
        self.assertEqual(original[3]["lr"], 0.01)

    def test_first_task_feature_perturbation(self):
        # Independent reference via the analytical feature gradient of mean CE.
        criterion = CE(2, 3, "cpu").double()
        with torch.no_grad():
            criterion.head.weight.copy_(torch.tensor([[1., -1., 0.], [-1., 0., 1.]]))
            criterion.head.bias.zero_()
        features = torch.tensor([[0.2, -0.3, 0.4], [1., 0.1, -0.5]],
                                dtype=torch.double, requires_grad=True)
        labels = torch.tensor([0, 1])
        base, _ = criterion(features, labels)
        obj = owner(rho_ce=0.5, lambda_fp_ce=1., fp_use_grad_norm=True, lambda_fp_gn=1.)
        self.assertIs(cub.add_perturbation(obj, base, 1, features, criterion, labels), base)
        self.assertIs(cub.add_perturbation(owner(), base, 0, features, criterion, labels), base)
        loss = cub.add_perturbation(obj, base, 0, features, criterion, labels)

        def ce_gradient(z):
            probs = criterion.head(z).softmax(1)
            return (probs - F.one_hot(labels, 2)) @ criterion.head.weight / len(labels)

        with torch.no_grad():
            g = ce_gradient(features)
            adv = features + 0.5 * g / (g.norm(dim=1, keepdim=True) + 1e-12)
        reference = base + criterion(adv, labels)[0] + ce_gradient(adv).norm(dim=1).mean()
        params = (features, criterion.head.weight, criterion.head.bias)
        torch.testing.assert_close(loss, reference)
        actual_grad = torch.autograd.grad(loss, params, retain_graph=True)
        expected_grad = torch.autograd.grad(reference, params)
        for actual, expected in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, expected)

    def test_local_weights_and_errors(self):
        # A tiny local fixture reproduces torchvision's key layout.
        model = nn.Module()
        model.conv1 = nn.Conv2d(3, 4, 1, bias=False)
        model.bottleneck = nn.Conv2d(4, 2, 1)
        initial = model.bottleneck.weight.detach().clone()
        state = {"conv1.weight": torch.ones_like(model.conv1.weight),
                 "fc.weight": torch.zeros(5, 4), "fc.bias": torch.zeros(5)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "resnet18-f37072fd.pth"
            torch.save(state, path)
            with patch.dict(os.environ, RESNET18_WEIGHTS=str(path)):
                self.assertEqual(cub.load_resnet18(model), path)
                with self.assertRaises(FileNotFoundError):
                    cub.load_resnet18(model, Path(temp) / "missing.pth")
            torch.testing.assert_close(initial, model.bottleneck.weight)
            torch.testing.assert_close(model.conv1.weight, state["conv1.weight"])
            torch.save({"wrong_network": torch.zeros(1)}, path)
            with self.assertRaises(ValueError):
                cub.load_resnet18(model, path)


if __name__ == "__main__":
    unittest.main()
