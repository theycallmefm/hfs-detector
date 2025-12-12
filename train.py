# train.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import shutil

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report, f1_score

try:
    import wandb
except Exception:
    wandb = None


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def move_batch_to_device(imgs_dict: Dict[str, torch.Tensor], device):
    return {k: v.to(device, non_blocking=True) for k, v in imgs_dict.items()}


def add_loss_logs(log: Dict[str, float], prefix: str, meters: Dict[str, float]) -> None:
    for k, v in meters.items():
        log[f"{prefix}/{k}"] = float(v)


@torch.no_grad()
def run_eval_with_losses(cfg: Dict, model, loss_fn, loader, device):
    model.eval()
    all_y = []
    all_p = []
    correct = 0
    total = 0

    meters: Dict[str, float] = {}
    total_seen = 0

    use_amp = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")

    for imgs, labels, _patient_id in loader:
        imgs = move_batch_to_device(imgs, device)
        labels = labels.to(device, non_blocking=True)
        batch = {"labels": labels}

        if use_amp:
            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(imgs)
                losses = loss_fn(outputs, batch)
                logits = outputs["logits"]
        else:
            outputs = model(imgs)
            losses = loss_fn(outputs, batch)
            logits = outputs["logits"]

        preds = torch.argmax(logits, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.numel()

        all_y.append(labels.cpu().numpy())
        all_p.append(preds.cpu().numpy())

        bs = labels.size(0)
        total_seen += bs
        for k, v in losses.items():
            meters[k] = meters.get(k, 0.0) + float(v.item()) * bs

    if total == 0:
        return None, None, None, None

    for k in list(meters.keys()):
        meters[k] /= max(1, total_seen)

    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    acc = correct / max(1, total)
    return y, p, acc, meters


def train_one_epoch(cfg: Dict, model, loss_fn, loader, optimizer, scaler, device) -> Dict[str, float]:
    model.train()
    total_seen = 0
    meters: Dict[str, float] = {}

    use_amp = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    grad_clip = float(cfg["train"].get("grad_clip_norm", 0.0))

    for imgs, labels, _patient_id in loader:
        imgs = move_batch_to_device(imgs, device)
        labels = labels.to(device, non_blocking=True)
        batch = {"labels": labels}

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast(enabled=True):
                outputs = model(imgs)
                losses = loss_fn(outputs, batch)
                loss = losses["loss_total"]
            scaler.scale(loss).backward()

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            losses = loss_fn(outputs, batch)
            loss = losses["loss_total"]
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

        bs = labels.size(0)
        total_seen += bs
        for k, v in losses.items():
            meters[k] = meters.get(k, 0.0) + float(v.item()) * bs

    for k in list(meters.keys()):
        meters[k] /= max(1, total_seen)

    return meters


def train(cfg: Dict, device: torch.device, run_dir: Path, model, loss_fn,
          train_loader, val_loader, test_loader, label_to_id: Dict[str, int]):

    run_name = cfg.get("run_name", "run")
    best_path = Path(run_dir) / "best.pth"

    model = model.to(device)

    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    wd = float(cfg["train"]["weight_decay"])

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    use_amp = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    id_to_label = {v: k for k, v in label_to_id.items()}

    best_metric_name_cfg = cfg["train"].get("save_best_metric", "val_acc")
    best_metric = -1e9

    for epoch in range(1, epochs + 1):
        train_m = train_one_epoch(cfg, model, loss_fn, train_loader, optimizer, scaler, device)

        # --- VAL (optional) ---
        yv, pv, val_acc, val_m = run_eval_with_losses(cfg, model, loss_fn, val_loader, device)
        if yv is None:
            val_f1_macro = None
        else:
            val_f1_macro = f1_score(yv, pv, average="macro")

        # --- TEST (optional, used if val is missing) ---
        yt_epoch, pt_epoch, test_acc_epoch, test_m_epoch = (None, None, None, None)
        test_f1_macro_epoch = None
        if val_acc is None:
            # only compute test each epoch if we have no val split
            yt_epoch, pt_epoch, test_acc_epoch, test_m_epoch = run_eval_with_losses(cfg, model, loss_fn, test_loader, device)
            if yt_epoch is not None:
                test_f1_macro_epoch = f1_score(yt_epoch, pt_epoch, average="macro")

        # --- LOGGING (abstract) ---
        log: Dict[str, float] = {"epoch": epoch, "system/device": str(device)}
        add_loss_logs(log, "train", train_m)

        if val_m is not None:
            add_loss_logs(log, "val", val_m)
            log["val/acc"] = float(val_acc)
            log["val/f1_macro"] = float(val_f1_macro)

        if test_m_epoch is not None:
            add_loss_logs(log, "test_epoch", test_m_epoch)
            log["test_epoch/acc"] = float(test_acc_epoch)
            log["test_epoch/f1_macro"] = float(test_f1_macro_epoch)

        # --- PRINT ---
        if val_acc is None:
            if test_acc_epoch is None:
                print(f"Epoch {epoch:03d} | train_loss={log.get('train/loss_total', 0.0):.4f} | val=SKIPPED | test=SKIPPED | device={device}")
            else:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={log.get('train/loss_total', 0.0):.4f} | "
                    f"val=SKIPPED | "
                    f"test_acc={test_acc_epoch:.3f} | test_f1_macro={test_f1_macro_epoch:.3f} | "
                    f"device={device}"
                )
        else:
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={log.get('train/loss_total', 0.0):.4f} | "
                f"val_loss={log.get('val/loss_total', 0.0):.4f} | "
                f"val_acc={val_acc:.3f} | val_f1_macro={val_f1_macro:.3f} | "
                f"device={device}"
            )

        if wandb and cfg["wandb"]["enabled"]:
            wandb.log(log)

        # --- CHOOSE METRIC FOR "BEST" ---
        # If val exists -> use val metric
        # Else -> use test metric each epoch
        best_metric_name_cfg = cfg["train"].get("save_best_metric", "val_acc")

        if val_acc is None:
            # prefer test metrics
            if test_acc_epoch is None:
                # fallback if even test is empty: use -train loss
                current_metric = -float(log.get("train/loss_total", 0.0))
                metric_name_used = "train_neg_loss_total"
                metric_acc = None
                metric_f1 = None
                metric_prefix = "train"
            else:
                if best_metric_name_cfg in ["val_f1_macro", "test_f1_macro"]:
                    current_metric = float(test_f1_macro_epoch)
                    metric_name_used = "test_f1_macro"
                else:
                    current_metric = float(test_acc_epoch)
                    metric_name_used = "test_acc"
                metric_acc = test_acc_epoch
                metric_f1 = test_f1_macro_epoch
                metric_prefix = "test"
        else:
            if best_metric_name_cfg in ["val_f1_macro", "test_f1_macro"]:
                current_metric = float(val_f1_macro)
                metric_name_used = "val_f1_macro"
            else:
                current_metric = float(val_acc)
                metric_name_used = "val_acc"
            metric_acc = val_acc
            metric_f1 = val_f1_macro
            metric_prefix = "val"

        # --- SAVE ONLY BEST, NO DOTS, KEEP SINGLE CKPT ---
        if current_metric > best_metric:
            best_metric = current_metric

            def fmt(x):
                if x is None:
                    return "NA"
                return f"{x:.3f}".replace(".", "_")

            acc_str = fmt(metric_acc)
            f1_str = fmt(metric_f1)

            ckpt_name = (
                f"{run_name}_epoch_{epoch:03d}"
                f"_{metric_prefix}Acc_{acc_str}"
                f"_{metric_prefix}F1_{f1_str}.pth"
            )
            ckpt_epoch_path = Path(run_dir) / ckpt_name

            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "label_to_id": label_to_id,
                "best_metric_name": metric_name_used,
                "best_metric": best_metric,
                "run_name": run_name,
                "val_acc": val_acc,
                "val_f1_macro": val_f1_macro,
                "test_acc_epoch": test_acc_epoch,
                "test_f1_macro_epoch": test_f1_macro_epoch,
            }

            torch.save(ckpt, ckpt_epoch_path)

            # delete previous best checkpoints (keep only one)
            for p in Path(run_dir).glob(f"{run_name}_epoch_*.pth"):
                if p != ckpt_epoch_path:
                    p.unlink()

            best_path = Path(run_dir) / "best.pth"
            shutil.copyfile(ckpt_epoch_path, best_path)

            print(f"  ✅ saved BEST: {ckpt_name} ({metric_name_used}={best_metric:.4f})")

            if wandb and cfg["wandb"]["enabled"]:
                wandb.log({
                    "checkpoint/best_epoch": epoch,
                    "checkpoint/best_metric_name": metric_name_used,
                    "checkpoint/best_metric": float(best_metric),
                    "checkpoint/file": ckpt_name,
                })

    # Load best and TEST
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(
            f"\nLoaded best checkpoint: {best_path.name} "
            f"(epoch={ckpt.get('epoch')}, {ckpt.get('best_metric_name')}={ckpt.get('best_metric'):.4f})"
        )

    yt, pt, test_acc, test_m = run_eval_with_losses(cfg, model, loss_fn, test_loader, device)
    if yt is None:
        print("\nTEST skipped (empty test split).")
        return

    test_f1_macro = f1_score(yt, pt, average="macro")
    cm = confusion_matrix(yt, pt)
    target_names = [id_to_label[i] for i in range(len(id_to_label))]
    report = classification_report(yt, pt, target_names=target_names, digits=4)

    print(f"\nTEST acc={test_acc:.3f} f1_macro={test_f1_macro:.3f}")
    print("\nConfusion matrix (rows=true cols=pred):")
    print(cm)
    print("\nClassification report:")
    print(report)
    # ---- optional patient visualization ----
    try:
        from patient_vis import run_patient_vis
        run_patient_vis(cfg, device, Path(run_dir), model, test_loader)
    except Exception as e:
        print(f"[WARN] patient_vis failed: {e}")


    if wandb and cfg["wandb"]["enabled"]:
        test_log = {
            "test/acc": float(test_acc),
            "test/f1_macro": float(test_f1_macro),
        }
        if test_m is not None:
            add_loss_logs(test_log, "test", test_m)
        wandb.log(test_log)

        try:
            wandb.log({"test/confusion_matrix": wandb.plot.confusion_matrix(
                probs=None, y_true=yt, preds=pt, class_names=target_names
            )})
        except Exception:
            pass
