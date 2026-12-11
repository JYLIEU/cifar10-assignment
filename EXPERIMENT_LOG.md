# CIFAR-10 实验日志与数据汇总

## 一、实验环境（对应报告第四节）
- **硬件**：Kaggle GPU (Tesla T4 x2)，显存 16GB x 2，CPU 13GB RAM
- **软件**：Python 3.x, PyTorch (根据实际填，Kaggle 默认), torchvision
- **数据标准化**：mean=[0.4880, 0.4783, 0.4412], std=[0.2426, 0.2387, 0.2560]（基于训练集统计）

---

## 二、统一基线配置（对应报告第四节）
- **训练参数**：Batch size = 128, Epochs = 30, 无数据增强, 无学习率调度, Label Smoothing = 0
- **模型特定配置**：
  - CNN: 优化器 AdamW, LR = 0.001, WD = 5e-4
  - ViT: 优化器 AdamW, LR = 0.001, WD = 5e-4
  - ResNet: 优化器 SGD (Momentum 0.9), LR = 0.1, WD = 5e-4

---

## 三、三个模型基线对比（对应报告第六节）

| 模型 | Accuracy | Macro F1 | 参数量 (params) | 训练时间 (s) |
|---|---|---|---|---|
| **CNN** | 74.75% | 75.07% | 620,810 | 113.34 |
| **ResNet** | 72.38% | 72.56% | 2,797,610 | 376.05 |
| **ViT** | 61.08% | 60.90% | 809,354 | 186.44 |

*分析要点：CNN 表现最好，ResNet 因无正则无增强发生严重过拟合，ViT 因缺乏归纳偏置和预训练在小数据上表现垫底。*

---

## 四、优化实验记录（针对 ResNet 优化，对应报告第五节、第七节）

| 实验 | 具体改动 | 保持不变的条件 | Acc | Macro F1 | 耗时 | 相对基线变化 |
|---|---|---|---|---|---|---|
| **基线** | 原始配置 | - | 72.38% | 72.56% | 376.05s | - |
| **改进 A** | 数据增强(裁剪+翻转+Erasing) | 模型/优化器/LR/Epoch | *待填* | *待填* | *待填* | *待填* |
| **改进 B** | Cosine调度 + Label Smoothing 0.1 | 模型/优化器/LR/Epoch/无增强 | *待填* | *待填* | *待填* | *待填* |
| **组合(可选)** | A + B | 模型/优化器/LR/Epoch | *待填* | *待填* | *待填* | *待填* |

---

## 五、需留存的图表产物清单（对应报告第六节）
- [x] cnn_history.csv
- [x] cnn_val_pred.npy & cnn_val_label.npy
- [x] cnn_summary.txt & cnn_best.pth
- [x] resnet_history.csv
- [x] resnet_val_pred.npy & resnet_val_label.npy
- [x] resnet_summary.txt & resnet_best.pth
- [x] vit_history.csv
- [x] vit_val_pred.npy & vit_val_label.npy
- [x] vit_summary.txt & vit_best.pth
- [ ] resnet_optA_summary.txt & resnet_optA_best.pth
- [ ] resnet_optB_summary.txt & resnet_optB_best.pth
- [ ] resnet_optAB_summary.txt & resnet_optAB_best.pth