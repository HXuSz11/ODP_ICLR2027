"""Single-class views for estimating statistics with evaluation transforms."""
from PIL import Image
from torch.utils.data import Dataset


class ClassMemoryDataset(Dataset):
    """Apply one transform to each image in a class-specific array."""

    def __init__(self, images, transform):
        self.images, self.transform = images, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index]))


class ClassDirectoryDataset(ClassMemoryDataset):
    """Load a class from file paths without retaining decoded images."""

    def __getitem__(self, index):
        with Image.open(self.images[index]) as image:
            return self.transform(image.convert("RGB"))
