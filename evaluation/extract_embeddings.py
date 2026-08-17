from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.data import cifar_dataset


@torch.inference_mode()
def extract(model, config: dict, split: str, device: torch.device) -> dict:
    dataset = cifar_dataset(config, split, contrastive=False)
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    model.eval()
    hs, zs, labels, ids, indices = [], [], [], [], []
    for images, batch_labels, batch_ids, batch_indices in tqdm(loader, desc=f"extract {split}"):
        h, z = model.encode(images.to(device, non_blocking=True))
        hs.append(h.cpu().numpy())
        zs.append(z.cpu().numpy())
        labels.append(batch_labels.numpy())
        ids.extend(batch_ids)
        indices.extend(batch_indices.numpy().tolist())
    return {
        "h": np.concatenate(hs).astype(np.float32),
        "z": np.concatenate(zs).astype(np.float32),
        "labels": np.concatenate(labels).astype(np.int64),
        "sample_ids": ids,
        "indices": indices,
    }

