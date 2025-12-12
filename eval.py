#!/usr/bin/env python
from pathlib import Path
from collections import defaultdict, Counter

import torch
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

from data.dataset import get_transforms, LABEL_TO_ID
from train import build_model  # reuse your model builder

ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def load_test_list(test_txt_path: Path):
    samples = []
    with open(test_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            path_str, label_str = line.rsplit(" ", 1)
            path = Path(path_str)
            label_id = LABEL_TO_ID[label_str]
            samples.append((path, label_id))
    return samples


def get_patient_key(path: Path):
    # path: .../patient-dataset-224/<Class>/<PatientID>/<pose>.jpg
    patient_id = path.parent.name          # e.g. "5"
    class_name = path.parent.parent.name   # e.g. "Blefarospazm_HFS"
    # Use combined key so we can also track true class
    return f"{class_name}/{patient_id}"


def main():
    data_dir = Path("/fm/Projects/hfs-detector/data")
    test_txt = data_dir / "test.txt"
    ckpt_path = Path("best_hfs_model.pth")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1) Load model
    model = build_model(num_classes=len(LABEL_TO_ID))
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    # 2) Load test samples from txt
    samples = load_test_list(test_txt)
    print(f"Loaded {len(samples)} test images")

    # 3) Group by patient
    patient_to_imgs = defaultdict(list)
    patient_true_label = {}

    for path, label in samples:
        key = get_patient_key(path)
        patient_to_imgs[key].append((path, label))
        # All images for a patient have same label
        patient_true_label[key] = label

    print(f"Number of test patients: {len(patient_to_imgs)}")

    # 4) Prepare transform (same as val/test)
    transform = get_transforms("test")

    # 5) For each patient: run all images, majority vote
    patient_y_true = []
    patient_y_pred = []

    for patient_key, img_list in patient_to_imgs.items():
        preds = []

        for path, label in img_list:
            from PIL import Image
            img = Image.open(path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(x)
                pred = logits.argmax(dim=1).item()
            preds.append(pred)

        # majority vote
        votes = Counter(preds)
        majority_pred = votes.most_common(1)[0][0]

        patient_y_true.append(patient_true_label[patient_key])
        patient_y_pred.append(majority_pred)

    patient_y_true = np.array(patient_y_true)
    patient_y_pred = np.array(patient_y_pred)

    # 6) Metrics
    cm = confusion_matrix(patient_y_true, patient_y_pred)
    print("\nPatient-level confusion matrix (rows = true, cols = pred):")
    print(cm)

    target_names = [ID_TO_LABEL[i] for i in range(len(ID_TO_LABEL))]
    print("\nPatient-level classification report:")
    print(classification_report(patient_y_true, patient_y_pred,
                                target_names=target_names))


if __name__ == "__main__":
    main()
