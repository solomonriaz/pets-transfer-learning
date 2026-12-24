"""Oxford-IIIT Pets, 37 breeds: what transfer learning buys you.

    python train.py              # downloads data via torchvision, writes metrics.json

Three models on the official trainval/test split (3,680 / 3,669 images):
1. A small CNN trained from scratch: the baseline.
2. A frozen ImageNet ResNet-50 with only a new linear head ("linear probe").
3. The same ResNet-50 fine-tuned end to end.

Every number in the README comes from metrics.json.
"""

import json
import pathlib
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 0
BATCH = 32


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
TEST_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def small_cnn(classes: int) -> nn.Module:
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(256, classes))


def resnet(classes: int, freeze: bool) -> nn.Module:
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
    net.fc = nn.Linear(net.fc.in_features, classes)
    return net


@torch.no_grad()
def evaluate(net, loader, dev) -> tuple[float, float, np.ndarray]:
    net.eval()
    correct = top5 = total = 0
    preds = []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        logits = net(x)
        correct += (logits.argmax(1) == y).sum().item()
        top5 += (logits.topk(5, 1).indices == y[:, None]).any(1).sum().item()
        total += len(y)
        preds.append(logits.argmax(1).cpu().numpy())
    return correct / total, top5 / total, np.concatenate(preds)


def fit(net, train_loader, test_loader, dev, epochs, lr_head, lr_body=None) -> dict:
    head = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("fc.")]
    body = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    groups = [{"params": head, "lr": lr_head}]
    if body:
        groups.append({"params": body, "lr": lr_body or lr_head})
    if not head:  # the small CNN has no "fc." prefix
        groups = [{"params": [p for p in net.parameters() if p.requires_grad], "lr": lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    start = time.perf_counter()
    frozen = bool(head) and not body
    for epoch in range(epochs):
        # In train mode a frozen ResNet would still update its BatchNorm statistics.
        net.train(not frozen)
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss_fn(net(x), y).backward()
            opt.step()
            sched.step()
        print(f"  epoch {epoch + 1}/{epochs}", flush=True)
    took = time.perf_counter() - start
    top1, top5, preds = evaluate(net, test_loader, dev)
    return {"top1": round(top1, 4), "top5": round(top5, 4), "epochs": epochs,
            "train_minutes": round(took / 60, 1),
            "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
            "_preds": preds}


def main() -> None:
    seed_all(SEED)
    dev = device()
    data = ROOT / "data"
    train_set = datasets.OxfordIIITPet(data, split="trainval", transform=TRAIN_TF, download=True)
    test_set = datasets.OxfordIIITPet(data, split="test", transform=TEST_TF, download=True)
    classes = train_set.classes
    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_set, BATCH, shuffle=True, num_workers=4, generator=gen,
                              persistent_workers=True)
    test_loader = DataLoader(test_set, 64, num_workers=4)
    labels = np.array(test_set._labels)

    results = {"setup": {"device": dev, "train_images": len(train_set),
                         "test_images": len(test_set), "classes": len(classes), "seed": SEED},
               "majority_baseline_top1": round(float(np.bincount(labels).max() / len(labels)), 4)}

    runs = {
        "small_cnn_from_scratch": lambda: fit(small_cnn(len(classes)).to(dev), train_loader,
                                              test_loader, dev, epochs=30, lr_head=3e-3),
        "resnet50_linear_probe": lambda: fit(resnet(len(classes), True).to(dev), train_loader,
                                             test_loader, dev, epochs=8, lr_head=3e-3),
        "resnet50_fine_tuned": lambda: fit(resnet(len(classes), False).to(dev), train_loader,
                                           test_loader, dev, epochs=8, lr_head=3e-3, lr_body=3e-4),
    }
    for name, run in runs.items():
        seed_all(SEED)
        print(name, flush=True)
        r = run()
        preds = r.pop("_preds")
        results[name] = r
        if name == "resnet50_fine_tuned":
            # Per-breed accuracy and the most confused pairs, for the README.
            per = {classes[c]: round(float((preds[labels == c] == c).mean()), 3)
                   for c in range(len(classes))}
            results["fine_tuned_worst_breeds"] = dict(sorted(per.items(), key=lambda kv: kv[1])[:5])
            pairs: dict[str, int] = {}
            for t, p in zip(labels, preds):
                if t != p:
                    key = f"{classes[t]} -> {classes[p]}"
                    pairs[key] = pairs.get(key, 0) + 1
            results["fine_tuned_top_confusions"] = dict(
                sorted(pairs.items(), key=lambda kv: -kv[1])[:5])
        print(name, r, flush=True)

    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
