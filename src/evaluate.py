import os
import argparse
import numpy as np
import pandas as pd
import torch
import time
from torch.utils.data import DataLoader
from tqdm import tqdm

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
    raise ValueError(f"Unknown model: {name}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, choices=["cnn", "resnet", "vit"])
    p.add_argument("--ckpt", type=str, required=True, help="最优权重路径")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="outputs/predictions")
    p.add_argument("--out-name", type=str, default=None, help="自定义输出文件名(不带.csv后缀)，默认使用模型名大写")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 加载数据
    _, _, _, _, test_imgs = load_data(args.data_dir)
    # 注意：测试集不能加任何数据增强，只能做 ToTensor 和 Normalize
    test_set = CIFAR10Dataset(test_imgs, labels=None, transform=get_transforms(train=False))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # 2. 初始化模型并加载权重
    model = build_model(args.model).to(device)
    # 增加 map_location，防止在 GPU 训的模型在 CPU 上跑报错
    state_dict = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. 推理并计时
    all_preds = []
    start_time = time.time()

    print("Starting inference...")
    with torch.no_grad():
        # 加上 tqdm 进度条
        for imgs, _ in tqdm(test_loader, desc="Testing"):
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())

    inference_time = time.time() - start_time
    print(f"Inference completed in {inference_time:.2f} seconds.")

    # 4. 生成并保存 CSV
    os.makedirs(args.output_dir, exist_ok=True)
    file_name = args.out_name if args.out_name else args.model.upper()
    out_path = os.path.join(args.output_dir, f"{file_name}.csv")

    df = pd.DataFrame({"id": range(len(all_preds)), "label": all_preds})

    # 5. 严谨性校验（防止提交格式错误）
    assert len(df) == 8000, f"预测结果数量错误！应有 8000 条，实际有 {len(df)} 条。"
    assert df["label"].min() >= 0 and df["label"].max() <= 9, "预测标签越界！"
    assert list(df.columns) == ["id", "label"], "列名必须严格为 'id' 和 'label'！"

    df.to_csv(out_path, index=False)
    print(f"Successfully saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()