import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import CIFAR10Dataset, get_transforms, load_data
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, choices=["cnn", "resnet", "vit"])
    p.add_argument("--ckpt", type=str, required=True, help="最优权重路径")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="outputs/predictions")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, _, _, test_imgs = load_data(args.data_dir)
    test_set = CIFAR10Dataset(test_imgs, labels=None, transform=get_transforms(train=False))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    all_preds = []
    with torch.no_grad():
        for imgs, _ in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.model.upper()}.csv")
    df = pd.DataFrame({"id": range(len(all_preds)), "label": all_preds})
    df.to_csv(out_path, index=False)
    print(f"saved {out_path}, {len(df)} rows")


if __name__ == "__main__":
    main()