import os
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score

from dataset import CIFAR10Dataset, get_transforms, load_data
from utils import set_seed, count_parameters, Timer
from models.cnn import SimpleCNN
from models.resnet import SmallResNet
from models.vit import SmallViT


def build_model(name):
    if name == "cnn":
        return SimpleCNN()
    elif name == "resnet":
        return SmallResNet()
    elif name == "vit":
        return SmallViT()
    raise ValueError(name)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
    return acc, macro_f1, np.array(all_preds), np.array(all_labels)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet", "vit"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--use-augment", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="", help="实验标签，用于区分基线和优化实验")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_imgs, train_labels, val_imgs, val_labels, _ = load_data(args.data_dir)
    if args.max_train_samples is not None:
        train_imgs = train_imgs[:args.max_train_samples]
        train_labels = train_labels[:args.max_train_samples]

    train_set = CIFAR10Dataset(train_imgs, train_labels,
                               get_transforms(train=True, use_augment=args.use_augment))
    val_set = CIFAR10Dataset(val_imgs, val_labels, get_transforms(train=False))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model).to(device)
    n_params = count_parameters(model)
    print(f"model: {args.model}, params: {n_params:,}, optimizer: {args.optimizer}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs) if args.scheduler == "cosine" else None

    os.makedirs(f"{args.output_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{args.output_dir}/logs", exist_ok=True)

    run_name = f"{args.model}{('_' + args.tag) if args.tag else ''}"
    ckpt_path = f"{args.output_dir}/checkpoints/{run_name}_best.pth"
    history_path = f"{args.output_dir}/logs/{run_name}_history.csv"

    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_acc", "val_macro_f1", "lr"])

    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None

    with Timer() as timer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)

            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()

            train_loss = running_loss / total
            train_acc = correct / total
            val_acc, val_f1, _, _ = evaluate(model, val_loader, device)

            print(f"epoch {epoch:3d} | loss {train_loss:.4f} | train_acc {train_acc:.4f} "
                  f"| val_acc {val_acc:.4f} | val_f1 {val_f1:.4f} | lr {current_lr:.2e}")

            with open(history_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}",
                                 f"{val_acc:.6f}", f"{val_f1:.6f}", f"{current_lr:.8f}"])

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                best_metrics = (val_acc, val_f1)
                torch.save(model.state_dict(), ckpt_path)

    print(f"best epoch: {best_epoch}, best val acc: {best_metrics[0]:.4f}, best val macro F1: {best_metrics[1]:.4f}")
    print(f"training time: {timer.elapsed:.1f}s")
    print(f"checkpoint: {ckpt_path}")

    # 用最优权重在验证集上保存预测和标签，供画混淆矩阵
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_acc, val_f1, val_preds, val_labels_arr = evaluate(model, val_loader, device)
    np.save(f"{args.output_dir}/logs/{run_name}_val_pred.npy", val_preds)
    np.save(f"{args.output_dir}/logs/{run_name}_val_label.npy", val_labels_arr)

    # 汇总信息写一个 summary，报告直接用
    summary_path = f"{args.output_dir}/logs/{run_name}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"model: {args.model}\n")
        f.write(f"run_name: {run_name}\n")
        f.write(f"params: {n_params}\n")
        f.write(f"best_epoch: {best_epoch}\n")
        f.write(f"best_val_acc: {best_metrics[0]:.6f}\n")
        f.write(f"best_val_macro_f1: {best_metrics[1]:.6f}\n")
        f.write(f"train_time_sec: {timer.elapsed:.2f}\n")
        f.write(f"use_augment: {args.use_augment}\n")
        f.write(f"label_smoothing: {args.label_smoothing}\n")
        f.write(f"scheduler: {args.scheduler}\n")
        f.write(f"optimizer: {args.optimizer}\n")
        f.write(f"lr: {args.lr}\n")
        f.write(f"weight_decay: {args.weight_decay}\n")
        f.write(f"batch_size: {args.batch_size}\n")
        f.write(f"epochs: {args.epochs}\n")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()