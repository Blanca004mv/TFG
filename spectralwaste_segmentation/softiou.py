import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftIoULoss(nn.Module):
    """
    Computes 1 - Soft IoU (Jaccard) Loss alineada con la evaluación de SpectralWaste.
    """
    def __init__(self, eps: float = 1e-7, from_logits: bool = True, mode: str = 'multiclass', ignore_background: bool = False):
        super().__init__()
        self.eps = eps
        self.from_logits = from_logits
        self.mode = mode
        self.ignore_background = ignore_background

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.mode == 'binary':
            probs = torch.sigmoid(logits) if self.from_logits else logits
            probs = probs.view(-1)
            targets = targets.view(-1).float()
            intersection = (probs * targets).sum()
            union = probs.sum() + targets.sum() - intersection
            iou = (intersection + self.eps) / (union + self.eps)
            return 1.0 - iou

        elif self.mode == 'multiclass':
            probs = F.softmax(logits, dim=1) if self.from_logits else logits
            num_classes = probs.shape[1]

            # Convertir máscaras (B, H, W) a one-hot (B, C, H, W)
            if targets.ndim == probs.ndim - 1:
                targets = F.one_hot(targets.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()

            # Permutar a (C, B, H, W) ANTES de aplanar para no mezclar batch y clases
            probs = probs.permute(1, 0, 2, 3).reshape(num_classes, -1)
            targets = targets.permute(1, 0, 2, 3).reshape(num_classes, -1)

            intersection = (probs * targets).sum(dim=1)
            union = probs.sum(dim=1) + targets.sum(dim=1) - intersection
            iou = (intersection + self.eps) / (union + self.eps)

            # Excluir clase 0 (fondo) si se solicita, igual que en evaluate()
            if self.ignore_background and num_classes > 1:
                iou = iou[1:]

            return 1.0 - iou.mean()
        else:
            raise ValueError(f"Invalid mode: '{self.mode}'. Supported modes: 'binary', 'multiclass'")