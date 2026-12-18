"""Train a banana-leaf classifier with the local DINOv2 Small backbone."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from transformers import AutoModel, BitImageProcessor

from banana_deficiency.model import DINOv3Classifier


def extract_features(model, dataset, split, seen):
    unique = []
    for path, label in dataset.samples:
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
        if digest not in seen:
            seen.add(digest)
            unique.append((path, label))
    dataset.samples = unique
    features, labels = [], []
    with torch.no_grad():
        for index, (images, targets) in enumerate(DataLoader(dataset, batch_size=32)):
            features.append(model._features(images))
            labels.append(targets)
            if index % 20 == 0:
                print(f"{split}: {min((index + 1) * 32, len(unique))}/{len(unique)}", flush=True)
    return torch.cat(features), torch.cat(labels)


def evaluate(head, features, labels, classes):
    head.eval()
    with torch.no_grad():
        predictions = head(features).argmax(dim=1)
    size = len(classes)
    matrix = torch.bincount(size * labels + predictions, minlength=size * size).reshape(size, size)
    support = matrix.sum(dim=1)
    f1 = 2 * matrix.diag() / (support + matrix.sum(dim=0)).clamp_min(1)
    return {
        "images": len(labels),
        "accuracy": matrix.diag().sum().item() / len(labels),
        "macro_f1": f1.mean().item(),
        "per_class": {
            name: {"support": int(support[i]), "f1": float(f1[i])}
            for i, name in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/best"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    resolution = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    processor = BitImageProcessor(
        size={"height": resolution, "width": resolution},
        do_center_crop=False, image_mean=mean, image_std=std,
        resample=Image.Resampling.BILINEAR,
    )
    transform = Compose([Resize((resolution, resolution)), ToTensor(), Normalize(mean, std)])
    splits = ("train", "val", "test")
    datasets = {split: ImageFolder(args.dataset / split, transform=transform) for split in splits}
    classes = datasets["train"].classes
    if any(dataset.classes != classes for dataset in datasets.values()):
        parser.error("Class directories must match across splits")

    backbone = AutoModel.from_pretrained(args.backbone, local_files_only=True)
    model = DINOv3Classifier(backbone, len(classes), dropout=0.2).eval()
    seen = set()
    train_x, train_y = extract_features(model, datasets["train"], "train", seen)
    val_x, val_y = extract_features(model, datasets["val"], "val", seen)
    test_x, test_y = extract_features(model, datasets["test"], "test", seen)

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.001)
    weights = torch.bincount(train_y, minlength=len(classes)).float().clamp_min(1).rsqrt()
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_f1 = -1.0
    for epoch in range(1, 21):
        model.head.train()
        for rows in torch.randperm(len(train_y)).split(64):
            optimizer.zero_grad()
            criterion(model.head(train_x[rows]), train_y[rows]).backward()
            optimizer.step()
        validation = evaluate(model.head, val_x, val_y, classes)
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            best_epoch = epoch
            best_validation = validation
            best_head = {key: value.clone() for key, value in model.head.state_dict().items()}
        print(f"Epoch {epoch:2d} validation macro F1 {validation['macro_f1']:.4f}", flush=True)

    model.head.load_state_dict(best_head)
    test = evaluate(model.head, test_x, test_y, classes)
    args.output.mkdir(parents=True)
    processor.save_pretrained(args.output / "processor")
    backbone.config.save_pretrained(args.output / "backbone_config")
    torch.save(model.state_dict(), args.output / "model.pt")
    metadata = {
        "classes": classes, "dropout": 0.2, "model_name": "facebook/dinov2-small",
        "epoch": best_epoch, "phase": "frozen backbone", "val_f1_macro": best_f1,
    }
    (args.output / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results = {
        "classes": classes, "train_images": len(train_y), "best_epoch": best_epoch,
        "validation": best_validation, "test": test,
    }
    (args.output / "training_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy {test['accuracy']:.4f}, macro F1 {test['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
