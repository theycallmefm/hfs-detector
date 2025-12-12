# patient_vis.py
from __future__ import annotations

from pathlib import Path
from typing import Dict
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset import discover_patients, MultiImagePatientDataset
from model import MultiImageClassifier


# ---------------- utils ----------------

def load_cfg(path: str = "config.yaml") -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_device(dev_cfg) -> torch.device:
    if isinstance(dev_cfg, int):
        return torch.device(f"cuda:{dev_cfg}" if torch.cuda.is_available() else "cpu")
    if isinstance(dev_cfg, str):
        s = dev_cfg.lower()
        if s == "cpu":
            return torch.device("cpu")
        if s == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if s.startswith("cuda:"):
            return torch.device(s if torch.cuda.is_available() else "cpu")
        if s.isdigit():
            return torch.device(f"cuda:{int(s)}" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def norm01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x -= x.min()
    return x / (x.max() - x.min() + 1e-8)


def make_activation_map(feat: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    act = torch.relu(feat.mean(dim=1)).squeeze(0)
    act = torch.nn.functional.interpolate(
        act[None, None],
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze().cpu().numpy()
    return norm01(act)


def save_tripanel(rgb: np.ndarray, act01: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    heat = plt.cm.magma(act01)[..., :3]
    overlay = 0.55 * (rgb / 255.0) + 0.45 * heat
    overlay = np.clip(overlay, 0, 1)

    fig = plt.figure(figsize=(12, 4))
    titles = ["Original", "Activation", "Overlay"]
    imgs = [rgb, act01, overlay]

    for i, (t, im) in enumerate(zip(titles, imgs)):
        ax = fig.add_subplot(1, 3, i + 1)
        ax.set_title(t)
        ax.imshow(im)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------- core function ----------------

@torch.no_grad()
def run_patient_vis(cfg: Dict, device: torch.device, run_dir: Path, model, test_loader):
    """
    Visualize per-branch features for test patients.
    Safe to call from train.py OR via CLI.
    """
    if not cfg.get("patient_vis", False):
        print("patient_vis disabled — skipping.")
        return

    print("Running patient feature visualization...")

    image_order = cfg["data"]["image_order"]
    img_size = int(cfg["data"]["img_size"])
    out_root = Path(run_dir) / "patient_vis"

    model.eval()

    for imgs, labels, patient_ids in test_loader:
        imgs = imgs.to(device)  # [B,V,3,H,W]
        B, V, _, H, W = imgs.shape

        # de-normalize for visualization
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
        rgb = (imgs * std + mean).clamp(0, 1)
        rgb_np = (rgb.permute(0, 1, 3, 4, 2).cpu().numpy() * 255).astype(np.uint8)

        for b in range(B):
            pid = patient_ids[b]
            cls_name, patient_id = pid.split("/")

            for view_idx in range(V):
                feats = {}

                def hook_fn(_m, _i, o):
                    feats["layer4"] = o

                handle = model.backbones[view_idx].layer4.register_forward_hook(hook_fn)
                _ = model(imgs[b:b+1])
                handle.remove()

                if "layer4" not in feats:
                    continue

                act01 = make_activation_map(feats["layer4"], img_size, img_size)
                view_name = Path(image_order[view_idx]).stem

                out_path = (
                    out_root /
                    cls_name /
                    patient_id /
                    f"{view_name}_features.png"
                )

                save_tripanel(rgb_np[b, view_idx], act01, out_path)

    print("Patient visualization finished.")


# ---------------- CLI entry ----------------

if __name__ == "__main__":
    cfg = load_cfg("config.yaml")
    if not cfg.get("patient_vis", False):
        print("patient_vis is false in config.yaml — exiting.")
        exit(0)

    device = resolve_device(cfg.get("device", "cuda"))
    run_name = cfg["run_name"]
    run_dir = Path(cfg["train"].get("save_dir", "checkpoints")) / run_name

    ckpt_path = run_dir / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {ckpt_path}")

    # Dataset (test only)
    data_root = Path(cfg["data"]["root"])
    classes = cfg["data"]["classes"]
    image_order = cfg["data"]["image_order"]
    img_size = int(cfg["data"]["img_size"])

    samples, label_to_id = discover_patients(data_root, classes, image_order)
    pid_to_sample = {s.patient_id: s for s in samples}

    split_path = Path(cfg["data"].get("split_file", run_dir / "split.txt"))
    test_ids = []
    section = None
    for line in split_path.read_text().splitlines():
        if line.lower() == "[test]":
            section = "test"; continue
        if line.startswith("["):
            section = None; continue
        if section == "test" and line.strip():
            test_ids.append(line.strip())

    test_samples = [pid_to_sample[pid] for pid in test_ids]

    test_ds = MultiImagePatientDataset(
        test_samples,
        image_order=image_order,
        img_size=img_size,
        split="test",
        allow_missing=False,
    )

    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = MultiImageClassifier(cfg, num_classes=len(label_to_id)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    run_patient_vis(cfg, device, run_dir, model, test_loader)
