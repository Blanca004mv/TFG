import torch
from .dual_segformer import mit_b5, mit_b4, mit_b2, mit_b0
from .mlp_decoder import DecoderHead


class EncoderDecoder(torch.nn.Module):
    def __init__(self, extra_in_chans=3, num_classes=5, encoder='mit_b5', cfg=None):
        super().__init__()

        self.norm_layer = torch.nn.BatchNorm2d

        if encoder == 'mit_b0':
            self.channels = [32, 64, 160, 256]
            self.backbone = mit_b0(extra_in_chans=extra_in_chans, norm_fuse=self.norm_layer)
        elif encoder == 'mit_b5':
            self.channels = [64, 128, 320, 512]
            self.backbone = mit_b5(extra_in_chans=extra_in_chans, norm_fuse=self.norm_layer)

        # Decodificador principal (fusión multimodal)
        self.decoder = DecoderHead(
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=self.norm_layer,
            embed_dim=256
        )

        # Decodificadores auxiliares para MultimodalFocalLoss
        self.aux_decoder_rgb = DecoderHead(
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=self.norm_layer,
            embed_dim=128
        )
        self.aux_decoder_hsi = DecoderHead(
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=self.norm_layer,
            embed_dim=128
        )

    def forward(self, rgb, modal_x):
        orig_size = rgb.shape[2:]

        x_fused, x_rgb, x_hsi = self.backbone(rgb, modal_x)

        out_fused = self.decoder(x_fused)
        out_fused = torch.nn.functional.interpolate(out_fused, size=orig_size, mode='bilinear', align_corners=False)

        out_rgb = self.aux_decoder_rgb(x_rgb)
        out_rgb = torch.nn.functional.interpolate(out_rgb, size=orig_size, mode='bilinear', align_corners=False)

        out_hsi = self.aux_decoder_hsi(x_hsi)
        out_hsi = torch.nn.functional.interpolate(out_hsi, size=orig_size, mode='bilinear', align_corners=False)

        return {
            'rgb': out_rgb,
            'hsi': out_hsi,
            'fused': out_fused
        }

class CMXRotationModel(torch.nn.Module):
    """
    Implementación de RotNet (Gidaris et al., ICLR 2018 - arXiv:1803.07728)
    sobre el backbone multimodal de CMX (mit_b0 / mit_b5).
    """
    def __init__(self, extra_in_chans=3, num_rotations=4, encoder='mit_b0'):
        super().__init__()
        self.norm_layer = torch.nn.BatchNorm2d

        if encoder == 'mit_b0':
            self.channels = [32, 64, 160, 256]
            self.backbone = mit_b0(extra_in_chans=extra_in_chans, norm_fuse=self.norm_layer)
        elif encoder == 'mit_b5':
            self.channels = [64, 128, 320, 512]
            self.backbone = mit_b5(extra_in_chans=extra_in_chans, norm_fuse=self.norm_layer)
        else:
            raise ValueError(f"Encoder no soportado: {encoder}")

        # Cabeza de clasificación RotNet (GAP + 2 capas FC con BatchNorm y ReLU, según Sec. 3 del paper)
        deep_channels = self.channels[-1]  # 256 en mit_b0
        self.rotation_head = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(deep_channels, 256, bias=False),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(256, num_rotations)
        )

    def forward(self, rgb, modal_x):
        x_fused, _, _ = self.backbone(rgb, modal_x)
        logits = self.rotation_head(x_fused[-1])
        return logits