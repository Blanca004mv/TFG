import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss adaptada para Segmentación Semántica (B, C, H, W)
    y Clasificación Estándar (N, C) o Binaria.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=None, gamma: float = 2.0, ignore_index: int = -100, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha  # float, list/tensor de pesos por clase (C,), o None
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, H, W) en segmentación o (N, C) en clasificación
        targets: (B, H, W) en segmentación o (N,) en clasificación
        """
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            # --- Binary Focal Loss ---
            logits = logits.view(-1)
            targets = targets.float().view(-1)
            bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1 - probs) * (1 - targets)
            
            if self.alpha is not None:
                if isinstance(self.alpha, (float, int)):
                    alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
                else:
                    alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets.long()]
                loss = alpha_t * ((1 - p_t) ** self.gamma) * bce_loss
            else:
                loss = ((1 - p_t) ** self.gamma) * bce_loss
                
        else:
            # --- Multi-Class Focal Loss (Segmentación 4D o Clasificación 2D) ---
            if logits.ndim == 4:
                # Reordenamos de (B, C, H, W) a (B, H, W, C) y aplanamos cada píxel como una muestra
                B, C, H, W = logits.shape
                logits = logits.permute(0, 2, 3, 1).reshape(-1, C)
                targets = targets.reshape(-1)

            targets = targets.long()

            # Filtrar píxeles marcados como ignore_index (si los hubiera en el dataset)
            valid_mask = targets != self.ignore_index
            logits = logits[valid_mask]
            targets = targets[valid_mask]

            # Ahora la dimensión de clases es dim=-1
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            
            log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            
            ce_loss = -log_pt
            focal_term = (1.0 - pt) ** self.gamma
            
            if self.alpha is not None:
                if isinstance(self.alpha, (float, int)):
                    alpha_t = torch.tensor(self.alpha, device=logits.device, dtype=logits.dtype)
                else:
                    if not isinstance(self.alpha, torch.Tensor):
                        self.alpha = torch.tensor(self.alpha)
                    alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets]
                loss = alpha_t * focal_term * ce_loss
            else:
                loss = focal_term * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")


class MultimodalFocalLoss(nn.Module):
    """
    Multimodal Focal Loss module.
    Computes focal loss across individual modality streams and joint fused output.
    """
    def __init__(
        self, 
        modality_weights: dict = None, 
        gamma: float = 2.0, 
        alpha=None, 
        dynamic_modulation: bool = False,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='none')
        self.modality_weights = modality_weights or {}
        self.dynamic_modulation = dynamic_modulation
        self.reduction = reduction

    def forward(self, modality_logits: dict, targets: torch.Tensor):
        total_loss = 0.0
        loss_breakdown = {}

        for name, logits in modality_logits.items():
            sample_losses = self.focal_loss(logits, targets)
            w = self.modality_weights.get(name, 1.0)
            
            if self.dynamic_modulation and name != 'fused':
                if logits.ndim == 4:
                    probs = F.softmax(logits, dim=1)
                    p_t = probs.gather(dim=1, index=targets.long().unsqueeze(1)).squeeze(1).reshape(-1)
                elif logits.ndim > 1 and logits.shape[1] > 1:
                    probs = F.softmax(logits, dim=-1)
                    p_t = probs.gather(dim=-1, index=targets.long().unsqueeze(-1)).squeeze(-1)
                else:
                    probs = torch.sigmoid(logits.view(-1))
                    t = targets.float().view(-1)
                    p_t = probs * t + (1 - probs) * (1 - t)
                
                dyn_factor = (1.0 - p_t.detach())
                sample_losses = sample_losses * dyn_factor

            if self.reduction == 'mean':
                mod_loss = (w * sample_losses).mean()
            elif self.reduction == 'sum':
                mod_loss = (w * sample_losses).sum()
            else:
                mod_loss = w * sample_losses
                
            loss_breakdown[name] = mod_loss
            total_loss = total_loss + mod_loss

        return total_loss, loss_breakdown