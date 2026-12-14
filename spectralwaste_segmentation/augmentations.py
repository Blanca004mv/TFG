import random
import torch
import torchvision.transforms.functional as TF


class MultimodalSegmentationAugment:
    """
    Aplica Data Augmentation sincronizado respetando la firma nativa de SpectralWaste:
        target, *inputs = self.transforms(target, *inputs)
    """
    def __init__(self, base_transform=None, aug_mode='none', p_flip=0.5, p_rot=0.5, p_photo=0.5):
        self.base_transform = base_transform
        self.aug_mode = aug_mode
        self.p_flip = p_flip
        self.p_rot = p_rot
        self.p_photo = p_photo

    def __call__(self, target, *inputs):
        # 1. Ejecutar primero las transformaciones base del repositorio
        if self.base_transform is not None:
            target, *inputs = self.base_transform(target, *inputs)

        if self.aug_mode == 'none':
            return (target, *inputs)

        img_list = list(inputs)

        # 2. Aumentación Geométrica (idéntica y sincronizada en entradas y máscara)
        if self.aug_mode in ['geometric', 'both']:
            # Volteo horizontal sincronizado
            if random.random() < self.p_flip:
                img_list = [TF.hflip(img) for img in img_list]
                target = TF.hflip(target)

            # Volteo vertical sincronizado
            if random.random() < self.p_flip:
                img_list = [TF.vflip(img) for img in img_list]
                target = TF.vflip(target)

            # Rotación ortogonal (90, 180, 270 grados) con Nearest Neighbor en la máscara
            if random.random() < self.p_rot:
                angle = random.choice([90, 180, 270])
                img_list = [
                    TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
                    for img in img_list
                ]
                if target.ndim == 2:
                    target = TF.rotate(
                        target.unsqueeze(0), angle, interpolation=TF.InterpolationMode.NEAREST
                    ).squeeze(0)
                else:
                    target = TF.rotate(
                        target, angle, interpolation=TF.InterpolationMode.NEAREST
                    )

        # 3. Aumentación Fotométrica (solo en entradas, compatible con tensores ya normalizados)
        if self.aug_mode in ['photometric', 'both']:
            if random.random() < self.p_photo:
                noise_std = 0.02
                aug_imgs = []
                for idx, img in enumerate(img_list):
                    if idx == 0:  # Rama RGB: variación afín suave de contraste y brillo
                        contrast_factor = random.uniform(0.85, 1.15)
                        brightness_shift = random.uniform(-0.10, 0.10)
                        img = img * contrast_factor + brightness_shift
                    else:  # Rama hiperespectral (PCA3): escalado global preservando ratios espectrales
                        spectral_gain = random.uniform(0.90, 1.10)
                        img = img * spectral_gain
                    img = img + torch.randn_like(img) * noise_std
                    aug_imgs.append(img)
                img_list = aug_imgs

        return (target, *img_list)