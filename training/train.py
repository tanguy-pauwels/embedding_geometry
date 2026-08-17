from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from training.data import training_loader
from training.losses import nt_xent
from training.model import build_model
from training.utils import (
    atomic_torch_save,
    default_run_id,
    load_config,
    provenance,
    resolve_device,
    seed_everything,
)


def checkpoint_payload(model, optimizer, scheduler, scaler, config, epoch, global_step):
    return {
        "schema_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "config": config,
        "epoch": epoch,
        "global_step": global_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device)
    seed_everything(int(config["seed"]), bool(config["training"]["deterministic"]))
    run_id = args.run_id or default_run_id(config)
    run_dir = args.runs_dir / run_id
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"Run already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(config).to(device)
    train_cfg = config["training"]
    optimizer = SGD(
        model.parameters(), lr=float(train_cfg["optimizer"]["learning_rate"]),
        momentum=float(train_cfg["optimizer"]["momentum"]),
        weight_decay=float(train_cfg["optimizer"]["weight_decay"]),
    )
    epochs = int(train_cfg["epochs"])
    warmup = int(train_cfg["scheduler"]["warmup_epochs"])
    scheduler = LambdaLR(optimizer, lambda epoch: (epoch + 1) / warmup if epoch < warmup else 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(train_cfg["amp"]))
    start_epoch = 0
    global_step = 0

    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch, global_step = int(state["epoch"]) + 1, int(state["global_step"])
    else:
        atomic_torch_save(checkpoint_payload(model, None, None, None, config, -1, 0), run_dir / "random_init.pt")
        (run_dir / "metadata.json").write_text(json.dumps(provenance(config, device), indent=2), encoding="utf-8")
        (run_dir / "config.resolved.yaml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")

    loader = training_loader(config, device)
    history = []
    for epoch in range(start_epoch, epochs):
        model.train()
        total = 0.0
        progress = tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}")
        for (view1, view2), _labels, _ids, _indices in progress:
            view1, view2 = view1.to(device, non_blocking=True), view2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                loss = nt_xent(model(view1), model(view2), float(train_cfg["temperature"]))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            global_step += 1
            progress.set_postfix(loss=f"{float(loss):.4f}")
        scheduler.step()
        history.append({"epoch": epoch, "loss": total / len(loader), "learning_rate": optimizer.param_groups[0]["lr"]})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        payload = checkpoint_payload(model, optimizer, scheduler, scaler, config, epoch, global_step)
        if (epoch + 1) % int(train_cfg["checkpoint_every"]) == 0:
            atomic_torch_save(payload, run_dir / f"epoch_{epoch + 1:04d}.pt")
        atomic_torch_save(payload, run_dir / "final.pt")


if __name__ == "__main__":
    main()
