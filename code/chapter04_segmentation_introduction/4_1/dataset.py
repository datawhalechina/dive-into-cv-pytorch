import random
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


def generate_one_image(image_size=256, rng=None):
    """
    生成一张RGB图片及其二值分割Mask。

    图片中包含一个圆形和一个正方形：
      - 原始图片：背景、圆形、正方形使用不同颜色
      - Mask：背景为0，圆形和正方形均为1
    返回：
      image: float32 numpy array, [3, H, W], 值域[0, 1]
      mask:  float32 numpy array, [1, H, W], 值为0或1
    """
    if rng is None:
        rng = np.random.default_rng()

    # 按原来64×64图像的比例缩放几何图形尺寸
    scale = image_size / 64.0

    # 随机背景色与前景色，避免模型只记住固定颜色
    bg_color = tuple(int(x) for x in rng.integers(20, 90, size=3))
    circle_color = tuple(int(x) for x in rng.integers(150, 256, size=3))
    square_color = tuple(int(x) for x in rng.integers(150, 256, size=3))

    image = Image.new("RGB", (image_size, image_size), bg_color)
    mask = Image.new("L", (image_size, image_size), 0)

    draw_image = ImageDraw.Draw(image)
    draw_mask = ImageDraw.Draw(mask)

    # 圆形放在图片左侧
    radius_min = max(1, int(round(6 * scale)))
    radius_max = max(radius_min + 1, int(round(10 * scale)))
    radius = int(rng.integers(radius_min, radius_max))
    circle_cx = int(rng.integers(radius + 2, image_size // 2 - radius))
    circle_cy = int(rng.integers(radius + 2, image_size - radius - 2))
    circle_box = (
        circle_cx - radius, circle_cy - radius,
        circle_cx + radius, circle_cy + radius
    )
    draw_image.ellipse(circle_box, fill=circle_color)
    draw_mask.ellipse(circle_box, fill=255)

    # 正方形放在图片右侧，与圆形保持分离
    square_min = max(1, int(round(12 * scale)))
    square_max = max(square_min + 1, int(round(19 * scale)))
    square_size = int(rng.integers(square_min, square_max))
    square_x = int(rng.integers(image_size // 2 + 2, image_size - square_size - 2))
    square_y = int(rng.integers(2, image_size - square_size - 2))
    square_box = (
        square_x, square_y,
        square_x + square_size, square_y + square_size
    )
    draw_image.rectangle(square_box, fill=square_color)
    draw_mask.rectangle(square_box, fill=255)

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    mask_array = np.asarray(mask, dtype=np.float32) / 255.0

    # HWC -> CHW；给Mask增加通道维度
    image_array = np.transpose(image_array, (2, 0, 1))
    mask_array = np.expand_dims(mask_array, axis=0)

    return image_array, mask_array


class GeometryDataset(Dataset):
    """预先生成几何图形数据，训练集和测试集使用不同随机种子。"""

    def __init__(self, num_samples, image_size=64, seed=42):
        self.images = []
        self.masks = []

        rng = np.random.default_rng(seed)
        for _ in range(num_samples):
            image, mask = generate_one_image(image_size=image_size, rng=rng)
            self.images.append(torch.from_numpy(image))
            self.masks.append(torch.from_numpy(mask))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.masks[index]


"""数据集、训练曲线和预测结果的可视化函数。"""

import os
import matplotlib.pyplot as plt
import numpy as np
import torch


def visualize_dataset(dataset, save_path, num_samples=4):
    """展示原图、真实Mask以及叠加效果。"""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    num_samples = min(num_samples, len(dataset))

    fig, axes = plt.subplots(num_samples, 3, figsize=(9, 3 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(num_samples):
        image, mask = dataset[i]
        image_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze(0).numpy()

        axes[i, 0].imshow(image_np)
        axes[i, 0].set_title("Original image")
        axes[i, 1].imshow(mask_np, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground-truth mask")

        axes[i, 2].imshow(image_np)
        axes[i, 2].imshow(mask_np, cmap="Reds", alpha=0.4, vmin=0, vmax=1)
        axes[i, 2].set_title("Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_loss(loss_history, save_path):
    """绘制每个Epoch的平均训练损失。"""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("Training loss")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def visualize_predictions(model, dataset, device, save_path, best_index, worst_index):
    """并排展示测试集中IoU最高和最低的样本。"""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.eval()

    selected = [
        ("Best prediction", best_index),
        ("Worst prediction", worst_index),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    with torch.no_grad():
        for row, (title, index) in enumerate(selected):
            image, mask = dataset[index]
            logits = model(image.unsqueeze(0).to(device))
            prediction = (torch.sigmoid(logits)[0, 0] >= 0.5).cpu().numpy()

            image_np = image.permute(1, 2, 0).numpy()
            mask_np = mask.squeeze(0).numpy()

            axes[row, 0].imshow(image_np)
            axes[row, 0].set_title(f"{title}: image")
            axes[row, 1].imshow(mask_np, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title("Ground truth")
            axes[row, 2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
            axes[row, 2].set_title("Prediction")

            for ax in axes[row]:
                ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
