import argparse
import copy
import os
import uuid
import json

import torch
import torchmetrics

from torch.utils.data import Dataset, DataLoader

import wandb

from spectralwaste_segmentation.datasets import (
    SpectralWasteSegmentation,
    SemanticSegmentationTest,
    SemanticSegmentationTrain
)
from spectralwaste_segmentation import models
from spectralwaste_segmentation.datasets.hf_ssl_dataset import get_ssl_dataloader
from spectralwaste_segmentation.focal_loss import FocalLoss, MultimodalFocalLoss
from spectralwaste_segmentation.augmentations import MultimodalSegmentationAugment
from spectralwaste_segmentation.softiou import SoftIoULoss

torch.manual_seed(0)
torch.cuda.manual_seed(0)


def save_checkpoint(model, optimizer, lr_scheduler, epoch, args, suffix):
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'epoch': epoch,
        'args': args,
    }
    torch.save(checkpoint, os.path.join(args.results_path, f'{args.experiment_name}.{suffix}.pth'))


def align_ssl_inputs(rgb: torch.Tensor, hyper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mantiene RGB tal como lo entrega SpectralWasteSegmentation (ya normalizado con ImageNet)
    y aplica únicamente la normalización min-max por canal a [-1, 1] en HSI utilizada en RotNet (1a3e).
    """
    h_min = hyper.amin(dim=(2, 3), keepdim=True)
    h_max = hyper.amax(dim=(2, 3), keepdim=True)
    hyper = 2.0 * ((hyper - h_min) / (h_max - h_min + 1e-6)) - 1.0
    return rgb, hyper


def load_rotnet_backbone(model: torch.nn.Module, checkpoint_path: str, device: str):
    """
    Transfiere los pesos del codificador multimodal ('model.backbone.*') desde un
    checkpoint preentrenado con RotNet, descartando la cabeza de rotación e
    inicializando desde cero el decoder de segmentación semántica.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get('model', ckpt)

    backbone_weights = {
        k: v for k, v in state_dict.items()
        if k.startswith('model.backbone.') or k.startswith('backbone.')
    }

    missing, unexpected = model.load_state_dict(backbone_weights, strict=False)
    print(f"[SSL Transfer] Cargados {len(backbone_weights)} tensores del backbone desde: {checkpoint_path}")
    print(f"[SSL Transfer] Capas del decoder inicializadas desde cero: {len(missing)} | Claves ignoradas: {len(unexpected)}")


def median_frequency_exp(pixel_counts, soft):
    pixel_counts = torch.tensor(pixel_counts)
    zeros = pixel_counts == 0
    if zeros.sum() != 0:
        print("There are some classes not present in the training samples")
    result = pixel_counts.median() / pixel_counts
    result[zeros] = 0  # avoid inf values
    return result ** soft


def compute_loss(criterion, output, target):
    if isinstance(criterion, MultimodalFocalLoss):
        if not isinstance(output, dict):
            raise ValueError("MultimodalFocalLoss requiere un modelo multimodal que devuelva un diccionario.")
        total_loss, _ = criterion(output, target)
        return total_loss
    if isinstance(output, dict):
        return sum(criterion(logits, target) for logits in output.values())
    return criterion(output, target)


def get_main_prediction(output):
    """Extrae el tensor de predicción principal cuando el modelo devuelve un diccionario."""
    if isinstance(output, dict):
        return output['fused'] if 'fused' in output else list(output.values())[-1]
    return output


def train_epoch(model, dataloader, criterion, optimizer, lr_scheduler, device, ssl_weight=0.5, conf_thresh=0.90, use_ssl_norm=False):
    model.train()
    mean_loss = torchmetrics.MeanMetric().to(device)
    pseudo_criterion = torch.nn.CrossEntropyLoss(ignore_index=-1)

    for batch in dataloader:
        # 1. Compatibilidad dual: diccionario (Hugging Face SSL) vs tupla (Dataset local)
        if isinstance(batch, dict):
            input = [batch['rgb'].to(device), batch['hyper'].to(device)]
            target = batch['target'].to(device)
            is_labeled = batch['is_labeled'].to(device)
        else:
            input, target = batch
            input = [i.to(device) for i in input] if isinstance(input, list) else input.to(device)
            target = target.to(device)
            is_labeled = torch.ones(target.shape[0], dtype=torch.bool, device=device)

        if use_ssl_norm and isinstance(input, list) and len(input) > 1:
            input[0], input[1] = align_ssl_inputs(input[0], input[1])

        output = model(input)
        loss = torch.tensor(0.0, device=device)

        # 2. Pérdida supervisada sobre muestras anotadas (ignora target == -1)
        if is_labeled.any():
            loss = loss + compute_loss(criterion, output, target)

        # 3. Pérdida semi-supervisada (Pseudo-Labeling) sobre muestras NO anotadas
        unlabeled_mask = ~is_labeled
        if unlabeled_mask.any():
            with torch.no_grad():
                main_logits = get_main_prediction(output)[unlabeled_mask]
                probs = torch.softmax(main_logits, dim=1)
                max_probs, pseudo_labels = torch.max(probs, dim=1)
                pseudo_labels[max_probs < conf_thresh] = -1

            if (pseudo_labels != -1).any():
                pred_unlabeled = get_main_prediction(output)[unlabeled_mask]
                loss = loss + ssl_weight * pseudo_criterion(pred_unlabeled, pseudo_labels)

        if loss.requires_grad:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            mean_loss.update(loss)

    lr_scheduler.step()
    return mean_loss.compute().item()


def evaluate(model, dataloader, criterion, num_classes, device, use_ssl_norm=False):
    model.eval()
    mean_loss = torchmetrics.MeanMetric().to(device)
    class_iou = torchmetrics.JaccardIndex(num_classes=num_classes, task='multiclass', average='none').to(device)

    with torch.inference_mode():
        for input, target in dataloader:
            if isinstance(input, list):
                input = [i.to(device) for i in input]
                if use_ssl_norm and len(input) > 1:
                    input[0], input[1] = align_ssl_inputs(input[0], input[1])
            else:
                input = input.to(device)
            target = target.to(device)

            output = model(input)

            loss = compute_loss(criterion, output, target)
            main_output = get_main_prediction(output)

            mean_loss.update(loss)
            class_iou.update(main_output, target)

    mean_loss = mean_loss.compute()
    class_iou = class_iou.compute()
    iou_mean = class_iou[1:].mean()
    iou_std = class_iou[1:].std()
    return mean_loss.item(), class_iou, iou_mean.item(), iou_std.item()


def main(args):
    input_mode_str = args.input_mode if isinstance(args.input_mode, str) else ','.join(args.input_mode)

    if ',' in args.input_mode:
        # Use multimodal dataset
        args.input_mode = args.input_mode.split(',')

    train_transforms = MultimodalSegmentationAugment(
        base_transform=SemanticSegmentationTrain(),
        aug_mode=args.aug_mode
    )

    train_data = SpectralWasteSegmentation(args.data_path, split='train', input_mode=args.input_mode, target_mode=args.target_mode, transforms=train_transforms, target_type='')
    val_data = SpectralWasteSegmentation(args.data_path, split='val', input_mode=args.input_mode, target_mode=args.target_mode, transforms=SemanticSegmentationTest(), target_type='')
    test_data = SpectralWasteSegmentation(args.data_path, split='test', input_mode=args.input_mode, target_mode=args.target_mode, transforms=SemanticSegmentationTest(), target_type='')

    train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_dataloader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    test_dataloader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = models.create_model(args.model, train_data.num_channels, train_data.num_classes).to(args.device)

    use_ssl_norm = False
    if args.pretrained_backbone:
        load_rotnet_backbone(model, args.pretrained_backbone, args.device)
        use_ssl_norm = True

    if args.pretrained_backbone and args.backbone_lr_mult != 1.0:
        backbone_params = [p for n, p in model.named_parameters() if 'backbone' in n and p.requires_grad]
        decoder_params = [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad]
        base_lr = 1e-3
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': base_lr * args.backbone_lr_mult},
            {'params': decoder_params, 'lr': base_lr}
        ])
        lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, args.max_epoch, 0.9)
        print(f"[SSL Fine-Tuning] LR backbone: {base_lr * args.backbone_lr_mult} | LR decoder: {base_lr}")
    else:
        optimizer, lr_scheduler = models.create_optimizers(args.model, model, args.max_epoch)

    # Calculate loss weights and define loss
    loss_weights = median_frequency_exp(train_data.pixel_counts, args.loss_soft).to(args.device)

    # Etiqueta trazable del experimento
    if args.loss == 'ce':
        loss_tag = f"ce_soft{args.loss_soft}"
        criterion = torch.nn.CrossEntropyLoss(weight=loss_weights, ignore_index=-1)
    elif args.loss == 'focal':
        loss_tag = f"focal_soft{args.loss_soft}_g{args.focal_gamma}"
        criterion = FocalLoss(alpha=loss_weights, gamma=args.focal_gamma)
    elif args.loss == 'multifocal':
        dyn_tag = "_dyn" if args.dynamic_mod else ""
        loss_tag = f"multifocal_soft{args.loss_soft}_g{args.focal_gamma}_aux{args.aux_weight}{dyn_tag}"

        modality_weights = {'fused': 1.0}
        if isinstance(args.input_mode, list):
            for mod in args.input_mode:
                modality_weights[mod] = args.aux_weight

        criterion = MultimodalFocalLoss(
            modality_weights=modality_weights,
            gamma=args.focal_gamma,
            alpha=loss_weights,
            dynamic_modulation=args.dynamic_mod
        )
    elif args.loss == 'soft_iou':
        bg_tag = "_nobg" if args.ignore_bg_iou else ""
        loss_tag = f"softiou{bg_tag}"
        criterion = SoftIoULoss(mode='multiclass', ignore_background=args.ignore_bg_iou)
    elif args.loss == 'ce_softiou':
        bg_tag = "_nobg" if args.ignore_bg_iou else ""
        loss_tag = f"ce_soft{args.loss_soft}_softiou{bg_tag}"
        ce = torch.nn.CrossEntropyLoss(weight=loss_weights)
        siou = SoftIoULoss(mode='multiclass', ignore_background=args.ignore_bg_iou)
        criterion = lambda logits, target: ce(logits, target) + siou(logits, target)

    if args.use_hf_ssl:
        train_dataloader = get_ssl_dataloader(
            split="train",
            repo_id=args.hf_repo,
            batch_size=args.batch_size,
            labeled_only=False
        )

    aug_tag = f"_aug-{args.aug_mode}"
    ssl_tag = "_ssl-rotnet" if args.pretrained_backbone else ""
    args.experiment_name = f'{args.model}.{input_mode_str}.{args.target_mode}.{loss_tag}{aug_tag}{ssl_tag}.{str(uuid.uuid4())[:4]}'
    print(args.experiment_name)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        if not args.test_only:
            args.start_epoch = checkpoint['epoch'] + 1
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

    if args.test_only:
        test_loss, test_class_iou, test_miou, test_iou_std = evaluate(
            model, test_dataloader, criterion, train_data.num_classes, args.device, use_ssl_norm=use_ssl_norm
        )
        print(f'test/loss: {test_loss} | test/class_iou: {test_class_iou.tolist()} | test/miou: {test_miou}, test/iou_std: {test_iou_std}')
        return

    # Start logging
    if args.wandb:
        wandb.init(project=args.wandb, entity='spectralwaste', name=args.experiment_name, config=args)

    # Train
    os.makedirs(args.results_path, exist_ok=True)
    best_val_miou = 0
    best_model = copy.deepcopy(model)

    for epoch in range(args.start_epoch, args.max_epoch):
        train_loss = train_epoch(
            model, train_dataloader, criterion, optimizer, lr_scheduler, args.device,
            ssl_weight=args.ssl_weight, conf_thresh=args.ssl_thresh, use_ssl_norm=use_ssl_norm
        )
        val_loss, val_class_iou, val_miou, val_iou_std = evaluate(
            model, val_dataloader, criterion, train_data.num_classes, args.device, use_ssl_norm=use_ssl_norm
        )

        # 1. Guardar siempre el checkpoint más reciente ('last') al terminar cada época
        save_checkpoint(model, optimizer, lr_scheduler, epoch, args, 'last')

        # 2. Guardar 'best' únicamente cuando supere el mejor val_miou histórico
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            save_checkpoint(model, optimizer, lr_scheduler, epoch, args, 'best')
            best_model = copy.deepcopy(model)

        print(f'epoch: {epoch:04d} | train/loss: {train_loss:.4f} | val/loss: {val_loss:.4f} | val/miou: {val_miou:.4f}')

        if args.wandb:
            val_class_iou = {f'val/iou_{train_data.classes_names[i]}': val_class_iou[i] for i in range(train_data.num_classes)}
            wandb.log({
                "train/lr": lr_scheduler.get_last_lr()[0],
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/miou": val_miou,
                "val/iou_std": val_iou_std,
                **val_class_iou
            })

    # Evaluate the best model
    test_loss, test_class_iou, test_miou, test_iou_std = evaluate(
        best_model, test_dataloader, criterion, train_data.num_classes, args.device, use_ssl_norm=use_ssl_norm
    )
    print(f'test/loss: {test_loss} | test/miou: {test_miou}')

    if args.wandb:
        test_class_iou = {f'test/best_iou_{train_data.classes_names[i]}': test_class_iou[i] for i in range(train_data.num_classes)}
        wandb.log({
            "test/best_loss": test_loss,
            "test/best_miou": test_miou,
            "test/best_iou_std": test_iou_std,
            **test_class_iou
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # data paths
    parser.add_argument('--data-path', type=str, default='data')
    parser.add_argument('--results-path', type=str, default='checkpoints')
    parser.add_argument('--device', type=str, default='cuda')
    # setting
    parser.add_argument('--model', type=str, default='mininet')
    parser.add_argument('--input-mode', type=str, default='rgb')
    parser.add_argument('--target-mode', type=str, default='labels_rgb')
    # training
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--start-epoch', type=int, default=0)
    parser.add_argument('--max-epoch', type=int, default=200)
    parser.add_argument('--resume', type=str, default='', help='Path of a checkpoint')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--wandb', type=str, default='', help='W&B project name')

    # cost functions
    parser.add_argument('--loss', type=str, default='ce',
                        choices=['ce', 'focal', 'multifocal', 'soft_iou', 'ce_softiou'],
                        help='Función de coste: ce, focal, multifocal, soft_iou o ce_softiou')
    parser.add_argument('--ignore-bg-iou', action='store_true',
                        help='Excluye la clase 0 (fondo) al calcular SoftIoULoss')
    parser.add_argument('--loss-soft', type=float, default=0.12,
                        help='Exponente de suavizado para median frequency balancing')
    parser.add_argument('--focal-gamma', type=float, default=2.0,
                        help='Parámetro gamma de enfoque para Focal Loss')
    parser.add_argument('--aux-weight', type=float, default=0.5,
                        help='Peso asignado a las ramas unimodales auxiliares frente a fused (peso 1.0)')
    parser.add_argument('--dynamic-mod', action='store_true',
                        help='Activa la modulación dinámica en ramas auxiliares para MultimodalFocalLoss')

    # data augmentation
    parser.add_argument('--aug-mode', type=str, default='none',
                        choices=['none', 'geometric', 'photometric', 'both'],
                        help='Tipo de Data Augmentation multimodal: none, geometric, photometric o both')

    # Self-Supervised Pretraining Transfer (RotNet)
    parser.add_argument('--pretrained-backbone', type=str, default='',
                        help='Ruta al checkpoint .pth preentrenado con RotNet para inicializar el backbone')
    parser.add_argument('--backbone-lr-mult', type=float, default=1.0,
                        help='Multiplicador de learning rate para el backbone preentrenado (ej. 0.1 o 1.0)')

    # Hugging Face & Semi-Supervised Learning (SSL)
    parser.add_argument('--use-hf-ssl', action='store_true',
                        help='Usa todo el dataset de Hugging Face (anotadas + no anotadas SSL)')
    parser.add_argument('--hf-repo', type=str, default='ferpb/spectralwaste-segmentation',
                        help='ID del repositorio dataset en Hugging Face')
    parser.add_argument('--ssl-weight', type=float, default=0.5,
                        help='Peso de la pérdida semi-supervisada (pseudo-etiquetas)')
    parser.add_argument('--ssl-thresh', type=float, default=0.90,
                        help='Umbral de confianza para aceptar pseudo-etiquetas en imágenes sin anotar')

    args = parser.parse_args()
    main(args)