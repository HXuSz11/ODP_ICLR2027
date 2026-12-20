import os
from typing import Callable, Optional, Tuple, Any
from PIL import Image
from torchvision.datasets.vision import VisionDataset


class TinyImageNet200Folder(VisionDataset):
    """Tiny ImageNet in the original archive layout or grouped by WNID."""

    base_folder = "tiny-imagenet-200"

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transform=transform, target_transform=target_transform)
        self.train = train
        # Support direct dataset paths as well as the original parent directory API.
        if not os.path.isdir(os.path.join(root, "train")) and os.path.isdir(os.path.join(root, self.base_folder)):
            root = os.path.join(root, self.base_folder)
        train_dir = os.path.join(root, "train")
        self.split_root = train_dir if train else os.path.join(root, "val")
        if not os.path.isdir(self.split_root):
            raise FileNotFoundError(f"Missing {self.split_root}. Set TINY_ROOT to the Tiny ImageNet directory.")

        # Derive a single label mapping from training folders for both splits.
        self.classes = sorted(
            d for d in os.listdir(train_dir)
            if not d.startswith(".") and os.path.isdir(os.path.join(train_dir, d))
        )
        if len(self.classes) != 200:
            raise ValueError(f"Expected 200 Tiny ImageNet class directories under {train_dir}, found {len(self.classes)}")
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.samples = self._gather_samples()
        self.targets = [lbl for _, lbl in self.samples]
        missing = set(self.class_to_idx.values()) - set(self.targets)
        if missing:
            raise ValueError(f"Missing images for {len(missing)} classes under {self.split_root}")

    def _gather_samples(self):
        samples = []
        annotations = os.path.join(self.split_root, "val_annotations.txt")
        if not self.train and not os.path.isdir(os.path.join(self.split_root, self.classes[0])):
            if not os.path.isfile(annotations):
                raise FileNotFoundError(f"Expected {annotations} or validation folders grouped by class")
            with open(annotations, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        name, wnid = line.split()[:2]
                        samples.append((os.path.join(self.split_root, "images", name), self.class_to_idx[wnid]))
            return samples

        for wnid in self.classes:
            cls_dir = os.path.join(self.split_root, wnid)
            if os.path.isdir(os.path.join(cls_dir, "images")):
                cls_dir = os.path.join(cls_dir, "images")
            # Preserve the original folder loader's sample enumeration order.
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    samples.append((os.path.join(cls_dir, fname), self.class_to_idx[wnid]))
        return samples

    # ---------------- Dataset API ----------------
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        img_path, target = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        if self.transform:         img = self.transform(img)
        if self.target_transform:  target = self.target_transform(target)
        return img, target

    def __len__(self) -> int:
        return len(self.samples)

    def extra_repr(self) -> str:
        split = "Train" if self.train else "Val"
        return f"Split: {split}, #class: {len(self.classes)}, #images: {len(self)}"
