"""Create deterministic task streams from image paths or in-memory images."""

import os
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """Load images lazily while keeping paths, labels and class order accessible."""

    def __init__(self, data, transform, class_indices=None):
        self.images = data["x"]
        self.labels = data["y"]
        self.transform = transform
        self.class_indices = class_indices

    def __len__(self):
        return len(self.images)

    def _load_image(self, index):
        with Image.open(self.images[index]) as image:
            return image.convert("RGB")

    def __getitem__(self, index):
        return self.transform(self._load_image(index)), self.labels[index]


def read_list(path, name):
    """Read path-label pairs, allowing whitespace within image paths."""
    file_path = os.path.join(path, name)
    rows = []
    with open(file_path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                filename, label = line.strip().rsplit(maxsplit=1)
                rows.append((filename, int(label)))
            except ValueError as exc:
                raise ValueError(f"{file_path}:{number}: expected 'image_path integer_label'") from exc
    if not rows:
        raise ValueError(f"Empty image list: {file_path}")
    return rows


def task_widths(num_classes, num_tasks, nc_first_task=None):
    """Reserve an optional first task and distribute extra classes in order."""
    first = [] if nc_first_task is None else [nc_first_task]
    remaining = num_classes - sum(first)
    slots = num_tasks - len(first)
    if slots <= 0 or remaining < slots or (first and first[0] < 1):
        raise ValueError("Each task must contain at least one class")
    width, extra = divmod(remaining, slots)
    return first + [width + int(i < extra) for i in range(slots)]


def _hold_out(task, fraction):
    """Split by class while preserving example order and seeded sampling."""
    train, val = task["trn"], task["val"]
    indices = [[] for _ in range(task["ncla"])]
    for i, label in enumerate(train["y"]):
        indices[label].append(i)
    if not all(indices):
        raise ValueError(f"Missing training class in {task['name']}")
    if fraction <= 0:
        return

    # Visit classes in order and keep held-out images in descending index
    # order per class. Filtering once avoids repeatedly shifting long lists.
    held_out = set()
    for group in indices:
        chosen = random.sample(group, round(len(group) * fraction))
        held_out.update(chosen)
        for i in sorted(chosen, reverse=True):
            val["x"].append(train["x"][i])
            val["y"].append(train["y"][i])
    for key in ("x", "y"):
        train[key] = [v for i, v in enumerate(train[key]) if i not in held_out]


def split_tasks(train, test, num_tasks, nc_first_task, validation, shuffle_classes, class_order):
    """Assign each raw class one (task, local label) pair before scanning samples."""
    order = list(class_order)
    if shuffle_classes:
        np.random.shuffle(order)
    widths = task_widths(len(order), num_tasks, nc_first_task)
    tasks, lookup = {}, {}
    start = 0
    for task_id, width in enumerate(widths):
        task = {key: {"x": [], "y": []} for key in ("trn", "val", "tst")}
        task.update(name=f"task-{task_id}", ncla=width)
        tasks[task_id] = task
        for local_id, raw_id in enumerate(order[start:start + width]):
            lookup[raw_id] = (task_id, local_id)
        start += width

    for split, rows in (("trn", train), ("tst", test)):
        for image, label in rows:
            if label not in lookup:
                continue  # A class order may select just a subset of the dataset.
            task_id, local_id = lookup[label]
            target = tasks[task_id][split]
            target["x"].append(image)
            target["y"].append(local_id)

    for task in tasks.values():
        _hold_out(task, validation)
    tasks["ncla"] = len(order)
    return tasks, list(enumerate(widths)), order


def get_data(path, num_tasks, nc_first_task, validation, shuffle_classes, class_order=None,
             train_file="train.txt", test_file="test.txt", splits=None):
    """Partition precomputed splits or read relative paths from list files."""
    if splits is None:
        splits = read_list(path, train_file), read_list(path, test_file)
    train, test = splits
    if class_order is None:
        class_order = range(len({label for _, label in train}))

    def resolve(rows):
        for filename, label in rows:
            image = filename if os.path.isabs(filename) else os.path.join(path, filename)
            yield image, int(label)

    return split_tasks(resolve(train), resolve(test), num_tasks, nc_first_task,
                       validation, shuffle_classes, class_order)
