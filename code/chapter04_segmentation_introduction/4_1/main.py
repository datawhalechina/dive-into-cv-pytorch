import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (
    IMAGE_SIZE, TRAIN_SAMPLES, TEST_SAMPLES,
    TRAIN_SEED, TEST_SEED, BATCH_SIZE, EPOCHS,
    LEARNING_RATE, NUM_WORKERS, DEVICE, OUTPUT_DIR,
    MODEL_PATH, DATASET_FIGURE_PATH, LOSS_FIGURE_PATH,
    PREDICTION_FIGURE_PATH,
)
from dataset import GeometryDataset
from dataset import visualize_dataset
from model import MiniUNet
from train import test_metrics, train_model, evaluate_model


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    # 0. 初始化
    set_random_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device(DEVICE)
    print(f"使用设备：{device}")

    # 1. 生成训练集和测试集
    print("\n[步骤1] 生成几何图形数据集")
    train_dataset = GeometryDataset(
        num_samples=TRAIN_SAMPLES,
        image_size=IMAGE_SIZE,
        seed=TRAIN_SEED,
    )
    test_dataset = GeometryDataset(
        num_samples=TEST_SAMPLES,
        image_size=IMAGE_SIZE,
        seed=TEST_SEED,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS,
    )

    # 检查单个样本的形状与Mask取值
    sample_image, sample_mask = train_dataset[0]
    print(f"图片形状：{tuple(sample_image.shape)}")
    print(f"Mask形状：{tuple(sample_mask.shape)}")
    print(f"Mask取值：{torch.unique(sample_mask).tolist()}")

    # 2. 可视化数据
    print("\n[步骤2] 可视化原始图片和真实Mask")
    visualize_dataset(train_dataset, DATASET_FIGURE_PATH)

    # 3. 创建模型
    print("\n[步骤3] 创建MiniUNet模型")
    model = MiniUNet().to(device)
    with torch.no_grad():
        output = model(sample_image.unsqueeze(0).to(device))
    print(f"模型输入形状：{tuple(sample_image.unsqueeze(0).shape)}")
    print(f"模型输出形状：{tuple(output.shape)}")

    # 4. 指标函数手算测试
    print("\n[步骤4] 测试IoU和Dice实现")
    test_metrics()

    # 5. 训练模型
    print("\n[步骤5] 开始训练")
    train_model(
        model=model,
        train_loader=train_loader,
        device=device,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        loss_figure_path=LOSS_FIGURE_PATH,
    )

    # 保存模型参数
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"模型已保存至：{MODEL_PATH}")

    # 6. 测试与可视化预测
    print("\n[步骤6] 测试模型")
    evaluate_model(
        model=model,
        test_loader=test_loader,
        test_dataset=test_dataset,
        device=device,
        prediction_figure_path=PREDICTION_FIGURE_PATH,
    )

    print("\n实验完成！请查看 outputs/ 文件夹。")


if __name__ == "__main__":
    main()
