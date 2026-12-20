"""Task loaders for the four ODP benchmarks."""

import os

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR100 as TorchVisionCIFAR100

from . import base_dataset, memory_dataset
from .base_dataset import read_list, split_tasks
from .dataset_config import dataset_config
from .tiny_loader import TinyImageNet200Folder


def get_loaders(datasets, num_tasks, nc_first_task, batch_size, num_workers, pin_memory,
                validation=.1, extra_aug=""):
    """Build chronological task streams, with globally unique labels across datasets."""
    options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    train_loaders, val_loaders, test_loaders, tasks = [], [], [], []
    offset = 0
    for name in datasets:
        config = dataset_config[name]
        train_tf, eval_tf = get_transforms(ds_name=name, extra_aug=extra_aug)
        train, val, test, spec = get_datasets(
            name, config["path"], num_tasks, nc_first_task, validation,
            train_tf, eval_tf, config["class_order"],
        )
        for task_id, width in spec:
            if offset:
                for dataset in (train[task_id], val[task_id], test[task_id]):
                    dataset.labels = [y + offset for y in dataset.labels]
            train_loaders.append(DataLoader(train[task_id], shuffle=True, **options))
            val_loaders.append(DataLoader(val[task_id], **options))
            test_loaders.append(DataLoader(test[task_id], **options))
            tasks.append((len(tasks), width))
        offset += sum(width for _, width in spec)
    return train_loaders, val_loaders, test_loaders, tasks


def _tiny_pixels(paths):
    """Load a single task split to avoid a second full copy of Tiny ImageNet."""
    pixels = []
    for path in paths:
        with Image.open(path) as image:
            pixels.append(np.asarray(image.convert("RGB")))
    return np.asarray(pixels)


def get_datasets(dataset, path, num_tasks, nc_first_task, validation, trn_transform,
                 tst_transform, class_order=None):
    """Partition each benchmark, then map task-local IDs to contiguous class IDs."""
    options = dict(num_tasks=num_tasks, nc_first_task=nc_first_task, validation=validation,
                   shuffle_classes=class_order is None, class_order=class_order)
    if dataset == "cifar100_icarl":
        def cifar(train):
            split = TorchVisionCIFAR100(path, train=train, download=True)
            return {"x": split.data, "y": split.targets}

        tasks, spec, order = memory_dataset.get_data(cifar(True), cifar(False), **options)
        dataset_type = memory_dataset.MemoryDataset
    elif dataset == "tiny":
        train = TinyImageNet200Folder(path, train=True)
        test = TinyImageNet200Folder(path, train=False)
        if class_order is None:
            options["class_order"] = range(len(train.classes))
        tasks, spec, order = split_tasks(train.samples, test.samples, **options)
        dataset_type = memory_dataset.MemoryDataset
    elif dataset in ("imagenet_subset_kaggle", "cub200"):
        splits = _cub200_splits(path) if dataset == "cub200" else _imagenet100_splits(path)
        tasks, spec, order = base_dataset.get_data(path, splits=splits, **options)
        dataset_type = base_dataset.BaseDataset
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    streams = {"trn": [], "val": [], "tst": []}
    offset = 0
    for task_id, width in spec:
        for split, stream in streams.items():
            samples = tasks[task_id][split]
            if dataset == "tiny":
                samples["x"] = _tiny_pixels(samples["x"])
            # Python integers collate to torch.long on every platform.
            samples["y"] = [int(label + offset) for label in samples["y"]]
            transform = trn_transform if split == "trn" else tst_transform
            stream.append(dataset_type(samples, transform, order))
        offset += width
    return streams["trn"], streams["val"], streams["tst"], spec


def get_transforms(resize=None, test_resize=None, pad=None, crop=None, flip=None, normalize=None,
                   extend_channel=None, extra_aug="", ds_name=""):
    """Select the fixed recipe by benchmark, accepting the original loader arguments."""
    if ds_name not in dataset_config:
        raise ValueError(f"Unsupported dataset: {ds_name}")
    config = dataset_config[ds_name]
    size = config["crop"]
    if ds_name in ("cifar100_icarl", "tiny"):
        train = [transforms.RandomCrop(size, padding=config["pad"]), transforms.RandomHorizontalFlip()]
        if ds_name == "cifar100_icarl":
            train.append(transforms.TrivialAugmentWide(interpolation=transforms.InterpolationMode.BILINEAR))
        test = []
    else:
        train = [transforms.RandomResizedCrop(size), transforms.RandomHorizontalFlip()]
        test = [transforms.Resize(config["test_resize"]), transforms.CenterCrop(size)]

    def compose(steps):
        return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(*config["normalize"])])

    return compose(train), compose(test)


def _check_splits(path, splits, count):
    for name, rows in zip(("training", "evaluation"), splits):
        if {label for _, label in rows} != set(range(count)):
            raise ValueError(f"Expected labels 0..{count - 1} in {name} split under {path}. See DATASETS.md.")
    return splits


def _imagenet100_splits(path):
    """Use the fixed subset order, without writing lists into a shared data tree."""
    order = dataset_config["imagenet_subset_kaggle"]["lbl_order"]
    lists = ("imagenet100_train.txt", "imagenet100_val.txt")
    present = [os.path.isfile(os.path.join(path, name)) for name in lists]
    if all(present):
        return _check_splits(path, tuple(read_list(path, name) for name in lists), len(order))
    if any(present):
        raise FileNotFoundError(f"Expected both {lists[0]} and {lists[1]} under {path}")

    def collect(candidates):
        root = next((os.path.join(path, rel) for rel in candidates if os.path.isdir(os.path.join(path, rel))), None)
        if root is None:
            raise FileNotFoundError(f"Missing {candidates[0]} or equivalent under {path}. See IMAGENET100_ROOT in DATASETS.md.")
        rows = []
        class_to_idx = {wnid: i for i, wnid in enumerate(order)}
        for wnid in os.listdir(root):
            if wnid not in class_to_idx:
                continue
            cls_dir = os.path.join(root, wnid)
            if not os.path.isdir(cls_dir):
                continue
            for name in os.listdir(cls_dir):
                image = os.path.join(cls_dir, name)
                if name.lower().endswith((".jpeg", ".jpg", ".png")) and os.path.isfile(image):
                    rows.append((os.path.relpath(image, path), class_to_idx[wnid]))
        return rows

    train = collect(("data/train", "train", "training"))
    val = collect(("data/val", "data/validation", "val", "validation", "valid"))
    return _check_splits(path, (train, val), len(order))


def _cub200_splits(path):
    """Preserve the official split, task order and zero-based labels in memory."""
    def metadata(name):
        with open(os.path.join(path, name), encoding="utf-8-sig") as f:
            return dict(line.strip().split(maxsplit=1) for line in f if line.strip())

    if not os.path.isfile(os.path.join(path, "images.txt")):
        raise FileNotFoundError(f"Expected CUB-200-2011 metadata at {path}. See CUB200_ROOT in DATASETS.md.")
    images = metadata("images.txt")
    labels = metadata("image_class_labels.txt")
    split = metadata("train_test_split.txt")
    if images.keys() != labels.keys() or images.keys() != split.keys():
        raise ValueError(f"Mismatched CUB image IDs across metadata files in {path}")

    train, test = [], []
    for image_id, training in split.items():
        if training not in {"0", "1"}:
            raise ValueError(f"Unexpected CUB split indicator for image {image_id}: {training}")
        rows = train if training == "1" else test
        rows.append((os.path.join("images", images[image_id]), int(labels[image_id]) - 1))
    return _check_splits(path, (train, test), 200)
