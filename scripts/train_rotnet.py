import argparse
import copy
import os
import time
import uuid

import torch
import torch.nn as nn
import torchmetrics
from torch.utils.data import DataLoader

from spectralwaste_segmentation import models
from spectralwaste_segmentation.datasets import (
    SpectralWasteSegmentation,
    SemanticSegmentationTest,
)
from spectralwaste_segmentation.datasets.hf_ssl_dataset import get_ssl_dataloader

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


def preprocess_pair(rgb: torch.Tensor, hyper: torch.Tensor, size: int = 256):
    """
    Pipeline 100% unificado para train (HF + local unlabeled) y val/test (local):
    - Tanto SemanticSegmentationTest() como hf_ssl_dataset ya entregan RGB normalizado
      con estadísticas ImageNet (NO volver a normalizar RGB para evitar doble escala).
    - Redimensionado consistente a (256, 256).
    - HSI normalizado por canal a [-1, 1] de forma idéntica en HF y local.
    """
    if rgb.shape[-2:] != (size, size):
        rgb = torch.nn.functional.interpolate(rgb, size=(size, size), mode='bilinear', align_corners=False)
    if hyper.shape[-2:] != (size, size):
        hyper = torch.nn.functional.interpolate(hyper, size=(size, size), mode='bilinear', align_corners=False)

    # Normalización min-max por canal a [-1, 1] idéntica en ambos dominios
    h_min = hyper.amin(dim=(2, 3), keepdim=True)
    h_max = hyper.amax(dim=(2, 3), keepdim=True)
    hyper = 2.0 * ((hyper - h_min) / (h_max - h_min + 1e-6)) - 1.0

    return rgb, hyper


def generate_rotated_batch(rgb: torch.Tensor, hyper: torch.Tensor):
    """
    Genera las 4 rotaciones geométricas (0°, 90°, 180°, 270°) sincronizadas
    para RGB y HSI (B -> 4B), siguiendo Gidaris et al. (arXiv:1803.07728).
    """
    rgb_list, hyper_list, labels_list = [], [], []
    batch_size = rgb.size(0)

    for k in range(4):
        rgb_list.append(torch.rot90(rgb, k=k, dims=(2, 3)))
        hyper_list.append(torch.rot90(hyper, k=k, dims=(2, 3)))
        labels_list.append(torch.full((batch_size,), k, dtype=torch.long, device=rgb.device))

    return (
        torch.cat(rgb_list, dim=0),
        torch.cat(hyper_list, dim=0),
        torch.cat(labels_list, dim=0),
    )


def fetch_hf_samples(train_dataloader, train_iter, num_batches, verbose=False):
    """Descarga un bloque de lotes remotos con reintento automático."""
    rgbs, hypers = [], []
    fetched = 0
    retries = 0
    while fetched < num_batches:
        try:
            batch = next(train_iter)
            retries = 0
        except StopIteration:
            train_iter = iter(train_dataloader)
            continue
        except Exception as e:
            retries += 1
            if retries > 10:
                raise RuntimeError(f"Error de red persistente en streaming HF: {e}")
            print(f"\n  [Aviso red] Corte en stream ({type(e).__name__}). Reintentando ({retries}/10)...", flush=True)
            time.sleep(2)
            train_iter = iter(train_dataloader)
            continue

        rgb, hyper = preprocess_pair(batch["rgb"], batch["hyper"])
        rgbs.append(rgb.cpu())
        hypers.append(hyper.cpu())
        fetched += 1
        if verbose:
            print(f"  Descargado lote {fetched}/{num_batches}", end="\r", flush=True)

    if verbose:
        print("", flush=True)
    return torch.cat(rgbs, dim=0), torch.cat(hypers, dim=0), train_iter


def train_epoch(model, pool_rgb, pool_hyper, batch_size, criterion, optimizer, lr_scheduler, device):
    model.train()
    mean_loss = torchmetrics.MeanMetric().to(device)
    num_samples = pool_rgb.size(0)
    perm = torch.randperm(num_samples)

    for start in range(0, num_samples, batch_size):
        idx = perm[start:start + batch_size]
        if idx.numel() < 2:
            continue
        rgb = pool_rgb[idx].to(device, non_blocking=True)
        hyper = pool_hyper[idx].to(device, non_blocking=True)

        # Flip horizontal aleatorio sincronizado
        if torch.rand(1).item() < 0.5:
            rgb = torch.flip(rgb, dims=[3])
            hyper = torch.flip(hyper, dims=[3])

        # Recorte local exigente (50% - 75% del tamaño: 128 a 192 px -> 256x256)
        # Evita atajos geométricos con los bordes de la cinta transportadora
        crop_size = int(torch.randint(128, 193, (1,)).item())
        top = int(torch.randint(0, 256 - crop_size + 1, (1,)).item())
        left = int(torch.randint(0, 256 - crop_size + 1, (1,)).item())
        rgb = torch.nn.functional.interpolate(
            rgb[:, :, top:top + crop_size, left:left + crop_size],
            size=(256, 256), mode='bilinear', align_corners=False
        )
        hyper = torch.nn.functional.interpolate(
            hyper[:, :, top:top + crop_size, left:left + crop_size],
            size=(256, 256), mode='bilinear', align_corners=False
        )

        rgb_rot, hyper_rot, rot_labels = generate_rotated_batch(rgb, hyper)

        optimizer.zero_grad(set_to_none=True)
        logits = model([rgb_rot, hyper_rot])
        loss = criterion(logits, rot_labels)
        loss.backward()
        optimizer.step()

        mean_loss.update(loss)

    lr_scheduler.step()
    return mean_loss.compute().item()


def evaluate(model, dataloader, criterion, num_classes, device):
    model.eval()
    mean_loss = torchmetrics.MeanMetric().to(device)
    class_acc = torchmetrics.Accuracy(num_classes=num_classes, task='multiclass', average='none').to(device)

    with torch.inference_mode():
        for input, _ in dataloader:
            rgb = input[0].to(device, non_blocking=True)
            hyper = input[1].to(device, non_blocking=True)
            rgb, hyper = preprocess_pair(rgb, hyper)

            rgb_rot, hyper_rot, rot_labels = generate_rotated_batch(rgb, hyper)
            logits = model([rgb_rot, hyper_rot])
            loss = criterion(logits, rot_labels)

            mean_loss.update(loss)
            class_acc.update(logits, rot_labels)

    mean_loss = mean_loss.compute()
    class_acc = class_acc.compute()
    return mean_loss.item(), class_acc, class_acc.mean().item(), class_acc.std().item()


def main(args):
    input_mode_str = args.input_mode if isinstance(args.input_mode, str) else ','.join(args.input_mode)
    input_mode_list = args.input_mode.split(',') if ',' in args.input_mode else args.input_mode

    # Cargamos train local SIN leer etiquetas (solo imágenes) + val y test
    train_local = SpectralWasteSegmentation(
        args.data_path, split='train', input_mode=input_mode_list,
        target_mode=args.target_mode, transforms=SemanticSegmentationTest(), target_type=''
    )
    val_data = SpectralWasteSegmentation(
        args.data_path, split='val', input_mode=input_mode_list,
        target_mode=args.target_mode, transforms=SemanticSegmentationTest(), target_type=''
    )
    test_data = SpectralWasteSegmentation(
        args.data_path, split='test', input_mode=input_mode_list,
        target_mode=args.target_mode, transforms=SemanticSegmentationTest(), target_type=''
    )

    local_loader = DataLoader(train_local, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    val_dataloader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    test_dataloader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    num_rot_classes = 4
    model = models.create_model(args.model, val_data.num_channels, num_rot_classes).to(args.device)

    optimizer = torch.optim.AdamW(model.model.parameters(), lr=args.lr, weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epoch, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    args.experiment_name = f'{args.model}.{input_mode_str}.rotnet.{str(uuid.uuid4())[:4]}'
    print(args.experiment_name, flush=True)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        if not args.test_only:
            args.start_epoch = checkpoint['epoch'] + 1
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

    if args.test_only:
        test_loss, test_class_acc, test_acc, test_acc_std = evaluate(model, test_dataloader, criterion, num_rot_classes, args.device)
        print(f'test/loss: {test_loss} | test/class_iou: {test_class_acc.tolist()} | test/miou: {test_acc}, test/iou_std: {test_acc_std}', flush=True)
        return

    os.makedirs(args.results_path, exist_ok=True)

    # 1. Pre-cargamos imágenes locales sin usar etiquetas (0% supervisión)
    local_rgbs, local_hypers = [], []
    for inp, _ in local_loader:
        r, h = preprocess_pair(inp[0], inp[1])
        local_rgbs.append(r)
        local_hypers.append(h)
    local_rgb = torch.cat(local_rgbs, dim=0)
    local_hyper = torch.cat(local_hypers, dim=0)
    print(f"Imágenes locales sin etiquetar cargadas: {local_rgb.size(0)}", flush=True)

    # 2. Pre-cargamos el buffer remoto de Hugging Face (unlabeled)
    train_dataloader = get_ssl_dataloader(
        split="unlabeled",
        repo_id=args.hf_repo,
        batch_size=args.batch_size,
        unlabeled_only=True
    )
    train_iter = iter(train_dataloader)

    print(f"Cargando buffer remoto HF ({args.max_batches} lotes = {args.max_batches * args.batch_size} imágenes)...", flush=True)
    hf_rgb, hf_hyper, train_iter = fetch_hf_samples(train_dataloader, train_iter, args.max_batches, verbose=True)

    best_val_acc = 0.0
    best_model = copy.deepcopy(model)

    for epoch in range(args.start_epoch, args.max_epoch):
        t0 = time.time()

        if epoch > args.start_epoch and args.refresh_batches > 0:
            new_rgb, new_hyper, train_iter = fetch_hf_samples(train_dataloader, train_iter, args.refresh_batches, verbose=False)
            n_new = new_rgb.size(0)
            hf_rgb = torch.cat([hf_rgb[n_new:], new_rgb], dim=0)
            hf_hyper = torch.cat([hf_hyper[n_new:], new_hyper], dim=0)

        # Combinamos dominio local + dominio remoto HF (ambos sin etiquetas)
        pool_rgb = torch.cat([local_rgb, hf_rgb], dim=0)
        pool_hyper = torch.cat([local_hyper, hf_hyper], dim=0)

        train_loss = train_epoch(model, pool_rgb, pool_hyper, args.batch_size, criterion, optimizer, lr_scheduler, args.device)
        save_checkpoint(model, optimizer, lr_scheduler, epoch, args, 'last')

        if (epoch + 1) % args.val_interval == 0 or (epoch + 1) == args.max_epoch:
            val_loss, val_class_acc, val_acc, val_acc_std = evaluate(model, val_dataloader, criterion, num_rot_classes, args.device)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(model, optimizer, lr_scheduler, epoch, args, 'best')
                best_model = copy.deepcopy(model)
            print(f'epoch: {epoch:04d} | train/loss: {train_loss:.4f} | val/loss: {val_loss:.4f} | val/acc: {val_acc:.4f} ({time.time() - t0:.1f}s)', flush=True)
        else:
            print(f'epoch: {epoch:04d} | train/loss: {train_loss:.4f} ({time.time() - t0:.1f}s)', flush=True)

    test_loss, test_class_acc, test_acc, test_acc_std = evaluate(best_model, test_dataloader, criterion, num_rot_classes, args.device)
    print(f'test/loss: {test_loss} | test/miou: {test_acc}', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='data')
    parser.add_argument('--results-path', type=str, default='checkpoints')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--model', type=str, default='cmx_b0_rotnet')
    parser.add_argument('--input-mode', type=str, default='rgb,hyper_pca3')
    parser.add_argument('--target-mode', type=str, default='labels_rgb')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--start-epoch', type=int, default=0)
    parser.add_argument('--max-epoch', type=int, default=50)
    parser.add_argument('--max-batches', type=int, default=24, help='Tamaño del pool HF en RAM (lotes)')
    parser.add_argument('--refresh-batches', type=int, default=2, help='Nuevos lotes HF descargados por época')
    parser.add_argument('--val-interval', type=int, default=1)
    parser.add_argument('--resume', type=str, default='', help='Path of a checkpoint')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--hf-repo', type=str, default='ferpb/spectralwaste-segmentation')
    args = parser.parse_args()
    main(args)