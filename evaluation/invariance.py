from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.decomposition import PCA
from torchvision.transforms import functional as TF

from training.data import CIFAR10_MEAN, CIFAR10_STD


def _controlled_transform(image: Image.Image, kind: str, intensity: float, repeat: int) -> tuple[Image.Image, dict]:
    rng = random.Random(f"{kind}:{intensity}:{repeat}")
    if kind == "crop":
        margin = round(intensity * 8)
        left = rng.randint(0, margin) if margin else 0
        top = rng.randint(0, margin) if margin else 0
        transformed = image.crop((left, top, 32 - (margin - left), 32 - (margin - top))).resize((32, 32), Image.Resampling.BILINEAR)
        return transformed, {"margin": margin, "left": left, "top": top}
    if kind == "flip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), {"horizontal": True}
    if kind == "blur":
        radius = 0.2 + intensity * 1.8
        return image.filter(ImageFilter.GaussianBlur(radius)), {"radius": radius}
    if kind == "color_jitter":
        brightness = 1 + rng.choice((-1, 1)) * intensity * 0.55
        saturation = 1 + rng.choice((-1, 1)) * intensity * 0.7
        transformed = ImageEnhance.Brightness(image).enhance(brightness)
        transformed = ImageEnhance.Color(transformed).enhance(saturation)
        return transformed, {"brightness": brightness, "saturation": saturation}
    if kind == "composite":
        cropped, crop_params = _controlled_transform(image, "crop", intensity, repeat)
        colored, color_params = _controlled_transform(cropped, "color_jitter", intensity, repeat)
        blurred, blur_params = _controlled_transform(colored, "blur", intensity, repeat)
        if repeat % 2:
            blurred = blurred.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return blurred, {"crop": crop_params, "color_jitter": color_params, "blur": blur_params, "flip": bool(repeat % 2)}
    raise ValueError(f"Unknown controlled transform: {kind}")


def _tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(image), CIFAR10_MEAN, CIFAR10_STD).unsqueeze(0).to(device)


@torch.inference_mode()
def evaluate_invariance(model, raw_dataset, selected_indices: list[int], sample_ids: list[str], output: Path, device: torch.device) -> dict:
    model.eval()
    records = []
    originals = {}
    kinds = ("crop", "flip", "blur", "color_jitter", "composite")
    for index in selected_indices:
        original = Image.fromarray(raw_dataset.data[index])
        original_h, original_z = model.encode(_tensor(original, device))
        originals[sample_ids[index]] = {
            "h": original_h.cpu().numpy()[0],
            "z": original_z.cpu().numpy()[0],
        }
        for kind in kinds:
            for intensity in (0.25, 0.5, 1.0):
                for repeat in range(2):
                    transformed, parameters = _controlled_transform(original, kind, intensity, repeat)
                    augmentation_id = f"{sample_ids[index].replace(':', '-')}-{kind}-{intensity:g}-{repeat}"
                    relative_path = Path("images") / "augmentations" / f"{augmentation_id}.png"
                    target = output / relative_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    transformed.save(target)
                    h, z = model.encode(_tensor(transformed, device))
                    records.append({
                        "sample_id": sample_ids[index], "augmentation_id": augmentation_id,
                        "transformation": kind, "intensity": intensity, "repeat": repeat,
                        "parameters": parameters, "image_path": str(relative_path),
                        "h_cosine_similarity": float(torch.nn.functional.cosine_similarity(original_h, h)),
                        "z_cosine_similarity": float(torch.nn.functional.cosine_similarity(original_z, z)),
                        "h_l2": float(torch.linalg.vector_norm(original_h - h)),
                        "z_l2": float(torch.linalg.vector_norm(original_z - z)),
                        "_h": h.cpu().numpy()[0],
                        "_z": z.cpu().numpy()[0],
                    })
    for sample in originals:
        group = [record for record in records if record["sample_id"] == sample]
        for space in ("h", "z"):
            matrix = np.stack([originals[sample][space], *[record[f"_{space}"] for record in group]])
            coordinates = PCA(n_components=2, random_state=0).fit_transform(matrix)
            for record, (x, y) in zip(group, coordinates[1:], strict=True):
                record[f"{space}_local_pca"] = {"x": float(x), "y": float(y)}
    for record in records:
        del record["_h"], record["_z"]
    summary = []
    for kind in kinds:
        for intensity in (0.25, 0.5, 1.0):
            group = [record for record in records if record["transformation"] == kind and record["intensity"] == intensity]
            summary.append({
                "transformation": kind, "intensity": intensity, "count": len(group),
                **{key: float(np.mean([record[key] for record in group])) for key in ("h_cosine_similarity", "z_cosine_similarity", "h_l2", "z_l2")},
            })
    return {"protocol": {"examples_per_class": 1, "intensities": [0.25, 0.5, 1.0], "repeats": 2}, "summary": summary, "samples": records}


def collapsed_invariance(source: dict) -> dict:
    result = {"protocol": source["protocol"], "summary": [], "samples": []}
    for record in source["samples"]:
        result["samples"].append({**record, "h_cosine_similarity": 1.0, "z_cosine_similarity": 1.0, "h_l2": 0.0, "z_l2": 0.0})
    for record in source["summary"]:
        result["summary"].append({**record, "h_cosine_similarity": 1.0, "z_cosine_similarity": 1.0, "h_l2": 0.0, "z_l2": 0.0})
    return result
