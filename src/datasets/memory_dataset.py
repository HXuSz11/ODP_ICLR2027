"""Array-backed task datasets for CIFAR-100 and Tiny ImageNet."""

import numpy as np
from PIL import Image

from .base_dataset import BaseDataset, split_tasks


class MemoryDataset(BaseDataset):
    """Decode one HWC array on demand before applying the task transform."""

    def _load_image(self, index):
        return Image.fromarray(self.images[index])


def get_data(trn_data, tst_data, num_tasks, nc_first_task, validation, shuffle_classes, class_order=None):
    """Use the shared split policy and retain NumPy indexing for class views."""
    if class_order is None:
        class_order = range(len(np.unique(trn_data["y"])))
    train = zip(trn_data["x"], trn_data["y"])
    test = zip(tst_data["x"], tst_data["y"])
    tasks, spec, order = split_tasks(train, test, num_tasks, nc_first_task,
                                     validation, shuffle_classes, class_order)
    for task_id, _ in spec:
        for split in ("trn", "val", "tst"):
            samples = tasks[task_id][split]
            samples["x"] = np.asarray(samples["x"])
    return tasks, spec, order
