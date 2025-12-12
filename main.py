# main.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Tuple
import shutil
import yaml
import torch
from torch.utils.data import DataLoader

from dataset import discover_patients, split_patients, stratified_split_patients, MultiImagePatientDataset
from model import MultiImageClassifier
from losses import LossManager
from train import train, set_seed

try:
    import wandb
except Exception:
    wandb = None


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_device(dev_cfg) -> torch.device:
    """
    dev_cfg can be: "cpu", "cuda", "cuda:1", 0/1/2, "0"/"1"/"2"
    """
    if isinstance(dev_cfg, int):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(f"cuda:{dev_cfg}")

    if isinstance(dev_cfg, str):
        s = dev_cfg.strip().lower()
        if s == "cpu":
            return torch.device("cpu")
        if s == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if s.startswith("cuda:"):
            if not torch.cuda.is_available():
                return torch.device("cpu")
            return torch.device(s)
        if s.isdigit():
            if not torch.cuda.is_available():
                return torch.device("cpu")
            return torch.device(f"cuda:{int(s)}")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_run_dir(cfg: Dict[str, Any]) -> Path:
    run_name = cfg.get("run_name") or "run"
    save_root = Path(cfg["train"].get("save_dir", "checkpoints"))
    run_dir = save_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # save config.yaml (exact used config)
    cfg_path = run_dir / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # snapshot important code files for reproducibility
    for fname in ["main.py", "train.py", "model.py", "dataset.py", "losses.py"]:
        src = Path(fname)
        if src.exists():
            shutil.copyfile(src, run_dir / fname)

    return run_dir


def write_split_files(run_dir: Path, train_ids: List[str], val_ids: List[str], test_ids: List[str]) -> Path:
    """
    Saves:
      - train_ids.txt / val_ids.txt / test_ids.txt
      - split.txt (single file containing all lists)
    """

    split_txt = run_dir / "split.txt"
    with open(split_txt, "w") as f:
        f.write("[train]\n")
        for pid in train_ids:
            f.write(pid + "\n")
        f.write("\n[val]\n")
        for pid in val_ids:
            f.write(pid + "\n")
        f.write("\n[test]\n")
        for pid in test_ids:
            f.write(pid + "\n")
    return split_txt


def load_split_txt(path: Path) -> Tuple[List[str], List[str], List[str]]:
    """
    Reads split.txt format:
      [train]
      Healthy/1
      ...
      [val]
      ...
      [test]
      ...
    """
    if not path.exists():
        raise FileNotFoundError(f"split file not found: {path}")

    train_ids, val_ids, test_ids = [], [], []
    section = None

    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower() == "[train]":
            section = "train"
            continue
        if s.lower() == "[val]":
            section = "val"
            continue
        if s.lower() == "[test]":
            section = "test"
            continue

        if section == "train":
            train_ids.append(s)
        elif section == "val":
            val_ids.append(s)
        elif section == "test":
            test_ids.append(s)

    return train_ids, val_ids, test_ids


def main():
    cfg = load_cfg("config.yaml")
    if "run_name" not in cfg or cfg["run_name"] is None:
        cfg["run_name"] = "run"

    set_seed(int(cfg.get("seed", 42)))

    device = resolve_device(cfg.get("device", "cuda"))
    cfg["resolved_device"] = str(device)

    # Create run folder, save config + code snapshots
    run_dir = ensure_run_dir(cfg)
    cfg["run_dir"] = str(run_dir)

    # W&B
    if cfg["wandb"]["enabled"]:
        if wandb is None:
            raise RuntimeError("wandb enabled but not installed: pip install wandb")
        wandb.init(
            project=cfg["wandb"].get("project", cfg.get("project_name", "hfs-detector")),
            entity=cfg["wandb"].get("entity", None),
            name=cfg.get("run_name", None),
            config=cfg,
            tags=cfg["wandb"].get("tags", None),
            notes=cfg["wandb"].get("notes", None),
        )

    data_root = Path(cfg["data"]["root"])
    classes = cfg["data"]["classes"]
    image_order = cfg["data"]["image_order"]
    img_size = int(cfg["data"]["img_size"])

    samples, label_to_id = discover_patients(data_root, classes, image_order)

    # ---- SPLIT: load from split.txt OR create + save ----
    # Option: user can set cfg["data"]["split_file"] to reproduce split exactly
    split_file_cfg = cfg["data"].get("split_file", None)
    if split_file_cfg:
        split_path = Path(split_file_cfg)
        # If they give relative path, interpret relative to project
        if not split_path.is_absolute():
            split_path = Path.cwd() / split_path
        train_ids, val_ids, test_ids = load_split_txt(split_path)
    else:
        sp = cfg["data"]["split"]
        train_s, val_s, test_s = split_patients(
            samples=samples,
            seed=int(cfg["seed"]),
            train_ratio=float(sp["train"]),
            val_ratio=float(sp["val"]),
            test_ratio=float(sp["test"]),
        )
        #from dataset import stratified_split_patients

        train_s, val_s, test_s = stratified_split_patients(
            samples=samples,
            seed=int(cfg["seed"]),
            train_ratio=float(sp["train"]),
            val_ratio=float(sp["val"]),
            test_ratio=float(sp["test"]),
        )

        train_ids = [s.patient_id for s in train_s]
        val_ids = [s.patient_id for s in val_s]
        test_ids = [s.patient_id for s in test_s]

        # save split into run folder and also put path back into cfg
        split_path = write_split_files(run_dir, train_ids, val_ids, test_ids)
        cfg["data"]["split_file"] = str(split_path)

        # also overwrite config.yaml with updated split_file
        with open(run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    # Build lookup: patient_id -> sample
    pid_to_sample = {s.patient_id: s for s in samples}

    def ids_to_samples(ids: List[str]) -> List:
        missing = [pid for pid in ids if pid not in pid_to_sample]
        if missing:
            raise ValueError(f"Split file contains unknown patient_ids (not found in dataset): {missing[:10]}")
        return [pid_to_sample[pid] for pid in ids]

    train_s = ids_to_samples(train_ids)
    val_s = ids_to_samples(val_ids)
    test_s = ids_to_samples(test_ids)

    train_ds = MultiImagePatientDataset(train_s, image_order, img_size, split="train", allow_missing=False)
    val_ds   = MultiImagePatientDataset(val_s, image_order, img_size, split="val", allow_missing=False)
    test_ds  = MultiImagePatientDataset(test_s, image_order, img_size, split="test", allow_missing=False)

    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 4))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    model = MultiImageClassifier(cfg, num_classes=len(label_to_id))
    loss_fn = LossManager(cfg)

    train(cfg, device, run_dir, model, loss_fn, train_loader, val_loader, test_loader, label_to_id)

    if wandb and cfg["wandb"]["enabled"]:
        wandb.finish()


if __name__ == "__main__":
    main()
