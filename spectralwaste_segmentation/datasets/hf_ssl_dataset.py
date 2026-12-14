import io
import tarfile
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import tifffile
from PIL import Image
from torch.utils.data import IterableDataset, DataLoader
from huggingface_hub import HfFileSystem, hf_hub_download

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def fast_pca3(hsi_arr: np.ndarray) -> np.ndarray:
    """
    Proyección PCA rápida a 3 componentes principales (< 10 ms por imagen)
    mediante submuestreo espacial para estimar los autovectores y proyección matricial.
    """
    H, W, C = hsi_arr.shape
    flat = hsi_arr.reshape(-1, C)
    mean = flat.mean(axis=0, keepdims=True)
    flat_centered = flat - mean

    # Submuestreamos cada 16 píxeles para estimar la matriz de covarianza (C x C, muy pequeña)
    sub = flat_centered[::16]
    cov = (sub.T @ sub) / max(1, sub.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh devuelve autovalores en orden ascendente; tomamos los 3 mayores
    top3 = eigvecs[:, -3:][:, ::-1]
    return (flat_centered @ top3).reshape(H, W, 3)


def process_sample(sample, img_size=(256, 256), pca_components=None):
    """
    Decodifica y alinea espacialmente muestras de Hugging Face (anotadas y no anotadas SSL).
    """
    rgb_bytes = sample.get("rgb.png", None)
    if rgb_bytes is None:
        return None

    # 1. Decodificar RGB -> Tensor (3, H, W) normalizado con ImageNet
    rgb_img = Image.open(io.BytesIO(rgb_bytes)).convert("RGB").resize(img_size, Image.BILINEAR)
    rgb_tensor = torch.from_numpy(np.array(rgb_img)).permute(2, 0, 1).float() / 255.0
    rgb_tensor = (rgb_tensor - IMAGENET_MEAN) / IMAGENET_STD

    # 2. Decodificar Hiperespectral (HSI) y proyectar rápidamente a 3 componentes principales
    hsi_bytes = sample.get("hsi.tiff", sample.get("hyper_pca3.tiff", None))
    if hsi_bytes is not None:
        hsi_arr = tifffile.imread(io.BytesIO(hsi_bytes)).astype(np.float32)
        if hsi_arr.ndim == 2:
            hsi_arr = np.repeat(hsi_arr[:, :, None], 3, axis=2)

        if hsi_arr.shape[2] > 3 and pca_components is not None:
            H, W, C = hsi_arr.shape
            hsi_arr = (hsi_arr.reshape(-1, C) @ pca_components).reshape(H, W, 3)
        elif hsi_arr.shape[2] > 3:
            hsi_arr = fast_pca3(hsi_arr)

        c_min = hsi_arr.min(axis=(0, 1), keepdims=True)
        c_max = hsi_arr.max(axis=(0, 1), keepdims=True)
        hsi_arr = (hsi_arr - c_min) / (c_max - c_min + 1e-7)

        hyper_tensor = torch.from_numpy(hsi_arr).permute(2, 0, 1).unsqueeze(0)
        hyper_tensor = F.interpolate(hyper_tensor, size=img_size, mode="bilinear", align_corners=False).squeeze(0)
    else:
        hyper_tensor = torch.zeros_like(rgb_tensor)

    # 3. Decodificar Etiqueta (Anotada vs No anotada para SSL)
    label_bytes = sample.get("label_rgb.png", sample.get("label_hsi_lt.png", None))
    is_labeled = label_bytes is not None

    if is_labeled:
        label_img = Image.open(io.BytesIO(label_bytes)).resize(img_size, Image.NEAREST)
        target_tensor = torch.from_numpy(np.array(label_img)).long()
    else:
        target_tensor = torch.full(img_size, -1, dtype=torch.long)

    return {
        "rgb": rgb_tensor,
        "hyper": hyper_tensor,
        "target": target_tensor,
        "is_labeled": torch.tensor(is_labeled, dtype=torch.bool)
    }


class LocalTarSSLDataset(IterableDataset):
    """Lee muestras en streaming secuencial desde .tar locales sin bloquear RAM ni CPU."""
    def __init__(self, tar_paths, img_size=(256, 256), pca_components=None, labeled_only=False, unlabeled_only=False):
        self.tar_paths = tar_paths
        self.img_size = img_size
        self.pca_components = pca_components
        self.labeled_only = labeled_only
        self.unlabeled_only = unlabeled_only

    def _emit_if_valid(self, sample):
        has_label = ("label_rgb.png" in sample) or ("label_hsi_lt.png" in sample)
        if self.labeled_only and not has_label:
            return None
        if self.unlabeled_only and has_label:
            return None
        return process_sample(sample, img_size=self.img_size, pca_components=self.pca_components)

    def __iter__(self):
        for tar_path in self.tar_paths:
            current_key = None
            current_sample = {}
            with tarfile.open(tar_path, "r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if "." not in name:
                        continue
                    sample_key, ext = name.split(".", 1)

                    if current_key is not None and sample_key != current_key:
                        out = self._emit_if_valid(current_sample)
                        if out is not None:
                            yield out
                        current_sample = {}

                    current_key = sample_key
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        current_sample[ext] = fobj.read()

                if current_sample:
                    out = self._emit_if_valid(current_sample)
                    if out is not None:
                        yield out


def get_ssl_dataloader(
    split="train",
    repo_id="ferpb/spectralwaste-segmentation",
    batch_size=8,
    img_size=(256, 256),
    pca_components=None,
    labeled_only=False,
    unlabeled_only=False,
    max_shards=1
):
    """
    Usa el primer fragmento .tar descargado en caché y procesa en streaming secuencial
    con PCA rápido (< 10 ms/imagen).
    """
    fs = HfFileSystem()
    pattern = f"datasets/{repo_id}/data/*.tar" if split == "all" else f"datasets/{repo_id}/data/*{split}*.tar"
    remote_files = sorted(fs.glob(pattern))

    if not remote_files:
        remote_files = sorted(fs.glob(f"datasets/{repo_id}/data/*.tar"))

    if not remote_files:
        raise FileNotFoundError(f"No se encontraron archivos .tar en {repo_id} con patrón {pattern}")

    if max_shards is not None and max_shards > 0:
        remote_files = remote_files[:max_shards]

    local_tar_paths = []
    for rf in remote_files:
        rel_path = rf.replace(f"datasets/{repo_id}/", "")
        print(f"  [HF Hub] Verificando/descargando fragmento: {rel_path}...", flush=True)
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset"
        )
        local_tar_paths.append(local_path)

    dataset = LocalTarSSLDataset(
        tar_paths=local_tar_paths,
        img_size=img_size,
        pca_components=pca_components,
        labeled_only=labeled_only,
        unlabeled_only=unlabeled_only
    )

    return DataLoader(dataset, batch_size=batch_size)