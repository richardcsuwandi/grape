"""Train the CIFAR-10 target classifier (ResNet-18) for black-box attacks.

SGD + cosine annealing, 200 epochs by default.

Run: python train_cifar10.py
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from benchmark import ResNet18_CIFAR
from utils import get_device


def main():
    project_dir = Path(__file__).resolve().parent

    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument(
        "--num-workers", type=int, default=0,
        help="DataLoader workers; use 0 to avoid multiprocessing hangs",
    )
    p.add_argument("--data-dir", type=Path, default=project_dir / "data")
    p.add_argument("--out", type=Path, default=project_dir / "checkpoints/cifar10_resnet18.pt")
    p.add_argument(
        "--resume", action="store_true",
        help="resume from the training-state sidecar, if present",
    )
    args = p.parse_args()

    device = torch.device(get_device())
    print(f"using device: {device}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    training_state_path = args.out.with_name(f"{args.out.stem}_training{args.out.suffix}")

    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_tfm = transforms.ToTensor()
    train_ds = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_tfm)
    test_ds = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=test_tfm)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs
    )
    test_loader = DataLoader(test_ds, batch_size=256, **loader_kwargs)

    model = ResNet18_CIFAR().to(device)
    opt = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    start_epoch = 0
    if args.resume and training_state_path.exists():
        state = torch.load(training_state_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"]
        print(f"resumed from epoch {start_epoch}: {training_state_path}")

    def atomic_save(state, path):
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)

    for epoch in range(start_epoch, args.epochs):
        print(f"epoch {epoch + 1}/{args.epochs}  training...", flush=True)
        model.train()
        running_loss = 0.0
        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            running_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"epoch {epoch + 1}/{args.epochs}  "
                    f"batch {batch_idx + 1}/{len(train_loader)}  "
                    f"loss={running_loss / (batch_idx + 1):.4f}",
                    flush=True,
                )
        sched.step()

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    pred = model(x).argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)
            print(
                f"epoch {epoch + 1}/{args.epochs}  "
                f"loss={running_loss / len(train_loader):.4f}  "
                f"test_acc={correct / total:.4f}",
                flush=True,
            )

        atomic_save(model.state_dict(), args.out)
        atomic_save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
        }, training_state_path)

    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
