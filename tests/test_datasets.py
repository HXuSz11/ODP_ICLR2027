"""Offline ODP loader regression tests using synthetic images."""
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from datasets import data_loader as loader
from datasets.dataset_config import dataset_config


class TestDatasets(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def check_stream(self, name, classes, size):
        with patch.dict(dataset_config[name], path=str(self.root)):
            for tasks in (10, 20):
                width = classes // tasks
                random.seed(42)
                np.random.seed(42)
                train, val, test, spec = loader.get_loaders([name], tasks, width, 2, 0, False)
                self.assertEqual(spec, [(i, width) for i in range(tasks)])
                for groups, samples in ((train, 5), (val, 1), (test, 1)):
                    self.assertEqual(next(iter(groups[0]))[1].dtype, torch.long)
                    for i, group in enumerate(groups):
                        self.assertEqual(set(group.dataset.labels), set(range(i * width, (i + 1) * width)))
                        self.assertEqual(len(group.dataset), samples * width)
                    self.assertEqual(tuple(groups[0].dataset[0][0].shape), (3, size, size))
                expected = dataset_config[name]["class_order"] or np.random.RandomState(42).permutation(200).tolist()
                self.assertEqual(train[0].dataset.class_indices, expected)

    def test_cifar(self):
        def dummy(path, train, download):
            labels = np.repeat(np.arange(100), 6 if train else 1).tolist()
            return SimpleNamespace(targets=labels, data=np.zeros((len(labels), 32, 32, 3), dtype=np.uint8))

        with patch.object(loader, "TorchVisionCIFAR100", dummy):
            self.check_stream("cifar100_icarl", 100, 32)

    def test_tiny(self):
        image = Image.new("RGB", (64, 64))
        (self.root / "val/images").mkdir(parents=True)
        image.save(self.root / "val/images/val.png")
        with (self.root / "val/val_annotations.txt").open("w") as labels:
            for i in range(200):
                wnid = f"n{i:03}"
                folder = self.root / "train" / wnid / "images"
                folder.mkdir(parents=True)
                for j in range(6):
                    image.save(folder / f"{j}.png")
                labels.write(f"val.png\t{wnid}\n")
        self.check_stream("tiny", 200, 64)

    def test_imagenet_lists(self):
        Image.new("RGB", (64, 64)).save(self.root / "image sample.png")
        for split, repeats in (("train", 6), ("val", 1)):
            rows = "".join(f"image sample.png {i}\n" * repeats for i in range(100))
            (self.root / f"imagenet100_{split}.txt").write_text(rows)
        self.check_stream("imagenet_subset_kaggle", 100, 224)

    def test_cub_metadata(self):
        (self.root / "images").mkdir()
        Image.new("RGB", (64, 64)).save(self.root / "images/sample.png")
        for name, values in (
            ("images", ["sample.png"] * 1400),
            ("image_class_labels", np.repeat(np.arange(1, 201), 7)),
            ("train_test_split", [1, 1, 1, 1, 1, 1, 0] * 200),
        ):
            (self.root / f"{name}.txt").write_text("".join(f"{i} {v}\n" for i, v in enumerate(values, 1)))
        self.check_stream("cub200", 200, 224)


if __name__ == "__main__":
    unittest.main()
