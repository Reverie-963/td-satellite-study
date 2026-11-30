# Task 1–3 · YOLO11l 单帧迁移基线

拯救者在 NVIDIA GeForce RTX 4070 Laptop GPU 上完成训练。2024 年验证集共 99 景、105 个热带低压目标。两项 AP 均在第 2 轮达到最佳值。每图至多 1 个误报时，模型检出 73/105 个目标（69.52%），产生 98 个误报。

| 2024 年验证指标 | 第 2 轮结果 |
|---|---:|
| 中心 AP@3° | 0.596194 |
| 水平框 AP@0.2 | 0.595448 |
| 水平框 AP@0.5 | 0.485011 |
| 工作点分数阈值 | 0.131157 |
| 命中 / 漏检 / 误报 | 73 / 32 / 98 |
| 每图平均误报数 | 0.9899 |
| 73 个命中目标的平均 / 中位 / P90 定位误差 | 94.40 / 75.23 / 176.37 km |

定位误差按 YOLO11l 自身命中的目标计算。三模型共同命中目标上的误差由三机收集程序另行计算。[24 轮训练损失与验证指标 CSV](实验/结果/yolo11l_transfer/validation.csv)

## 训练与校验

运行源代码为 [`04ddfb7`](https://github.com/Reverie-963/td-satellite-study/commit/04ddfb7409f836c1f13518450e51204ba7f3d838)。从官方 YOLO11l COCO 权重迁移到单类 TD，使用 640×640 单帧红外原图，每轮训练 863 景、919 个目标。FP32、AdamW、有效批量 24、微批量配置 2，种子 20261129。从第 3 轮断点恢复后训练至第 24 轮，满足最少 24 轮及双指标连续 12 轮未刷新的早停条件。环境为 Python 3.11.9、PyTorch 2.7.1+cu126、torchvision 0.22.1+cu126 和 Ultralytics 8.3.200。

`yolo11l_transfer.zip` 共 204092500 字节。原始验证标注与两组逐景预测复算一致，包内 7 个载荷的 SHA-256 均已核对。整包 SHA-256 为 `b1f9efde2cf3a67c23090c634cb87e88075e686bc55c5bbba19037649368923c`。

## Mac 对接

登录项目 GitHub 账号后，下载[完整结果包](https://github.com/Reverie-963/td-satellite-study/releases/download/task123-yolo11l-04ddfb7/yolo11l_transfer.zip)，保留文件名 `yolo11l_transfer.zip`，放入 `~/Library/Application Support/TD-Satellite/task123-inbox/`。使用已登录的 GitHub CLI 可以直接下载并验算。

```zsh
inbox="$HOME/Library/Application Support/TD-Satellite/task123-inbox"
mkdir -p "$inbox"
gh release download task123-yolo11l-04ddfb7 --repo Reverie-963/td-satellite-study --pattern yolo11l_transfer.zip --dir "$inbox" --skip-existing
(cd "$inbox" && printf '%s  %s\n' b1f9efde2cf3a67c23090c634cb87e88075e686bc55c5bbba19037649368923c yolo11l_transfer.zip | shasum -a 256 -c -)
```

三机结果包齐备后，运行[三机指南](07_Task123三机基线.md)中的 `collect` 命令。
