"""Current-task classifier used for supervision and future distillation."""
from torch import nn
import torch.nn.functional as F


class CE(nn.Module):
    """Expose the linear head so it can be frozen at a task boundary."""

    def __init__(self, nb_classes, sz_embedding, device, smoothing=0.0):
        super().__init__()
        self.head = nn.Linear(sz_embedding, nb_classes, device=device)
        self.smoothing = smoothing

    def forward(self, features, targets):
        logits = self.head(features)
        return F.cross_entropy(logits, targets, label_smoothing=self.smoothing), logits
