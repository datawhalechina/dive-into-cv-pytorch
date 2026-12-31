import torch

def calculate_iou(prediction, target, threshold=0.5):
    """
    prediction可以是概率图或0/1掩码；target为0/1掩码。
    对单张图片计算IoU。
    """
    prediction = prediction >= threshold
    target = target >= 0.5

    tp = torch.logical_and(prediction, target).sum().float()
    fp = torch.logical_and(prediction, ~target).sum().float()
    fn = torch.logical_and(~prediction, target).sum().float()

    denominator = tp + fp + fn
    if denominator.item() == 0:
        return 1.0
    return (tp / denominator).item()

def calculate_dice(prediction, target, threshold=0.5):
    """对单张图片计算Dice。"""
    prediction = prediction >= threshold
    target = target >= 0.5

    tp = torch.logical_and(prediction, target).sum().float()
    fp = torch.logical_and(prediction, ~target).sum().float()
    fn = torch.logical_and(~prediction, target).sum().float()

    denominator = 2 * tp + fp + fn
    if denominator.item() == 0:
        return 1.0
    return (2 * tp / denominator).item()

def test_metrics():
    """用一个可手算的小例子验证指标实现。"""
    prediction = torch.tensor([1, 1, 0, 0], dtype=torch.float32)
    target = torch.tensor([1, 0, 1, 0], dtype=torch.float32)

    # TP=1, FP=1, FN=1
    iou = calculate_iou(prediction, target)
    dice = calculate_dice(prediction, target)

    assert abs(iou - 1 / 3) < 1e-6, f"IoU测试失败：{iou}"
    assert abs(dice - 0.5) < 1e-6, f"Dice测试失败：{dice}"

    # 两个掩码均为空时，约定IoU和Dice均为1
    empty = torch.zeros(4)
    assert calculate_iou(empty, empty) == 1.0
    assert calculate_dice(empty, empty) == 1.0

    print("IoU和Dice手算测试通过。")

import torch
from dataset import plot_training_loss

def train_model(model, train_loader, device, epochs, learning_rate, loss_figure_path):
    """使用BCEWithLogitsLoss和Adam训练模型。"""
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    loss_history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            # 前向传播：模型输出logits，形状[B, 1, H, W]
            logits = model(images)

            # BCEWithLogitsLoss内部会处理Sigmoid，不要提前手动Sigmoid
            loss = criterion(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        loss_history.append(average_loss)
        print(f"Epoch [{epoch + 1:02d}/{epochs}], loss: {average_loss:.4f}")

    plot_training_loss(loss_history, loss_figure_path)
    return loss_history

import torch
from dataset import visualize_predictions


def evaluate_model(model, test_loader, test_dataset, device, prediction_figure_path):
    model.eval()

    # Micro：先累计所有图片的TP/FP/FN，再计算总体指标
    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Macro：先逐图片计算，再对图片指标求平均
    image_ious = []
    image_dices = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.sigmoid(logits)
            predictions = probabilities >= 0.5
            targets = masks.to(device) >= 0.5

            total_tp += torch.logical_and(predictions, targets).sum().item()
            total_fp += torch.logical_and(predictions, ~targets).sum().item()
            total_fn += torch.logical_and(~predictions, targets).sum().item()

            for pred, target in zip(predictions, targets):
                image_ious.append(calculate_iou(pred, target))
                image_dices.append(calculate_dice(pred, target))

    micro_iou_denominator = total_tp + total_fp + total_fn
    micro_dice_denominator = 2 * total_tp + total_fp + total_fn

    micro_iou = (
        total_tp / micro_iou_denominator if micro_iou_denominator > 0 else 1.0
    )
    micro_dice = (
        2 * total_tp / micro_dice_denominator if micro_dice_denominator > 0 else 1.0
    )

    macro_iou = sum(image_ious) / len(image_ious)
    macro_dice = sum(image_dices) / len(image_dices)

    print("\n========== Test Results ==========")
    print(f"Micro IoU : {micro_iou:.4f}")
    print(f"Micro Dice: {micro_dice:.4f}")
    print(f"Macro IoU : {macro_iou:.4f}")
    print(f"Macro Dice: {macro_dice:.4f}")

    best_index = max(range(len(image_ious)), key=lambda i: image_ious[i])
    worst_index = min(range(len(image_ious)), key=lambda i: image_ious[i])

    print(f"Best sample IoU : {image_ious[best_index]:.4f} (index={best_index})")
    print(f"Worst sample IoU: {image_ious[worst_index]:.4f} (index={worst_index})")

    visualize_predictions(
        model=model,
        dataset=test_dataset,
        device=device,
        save_path=prediction_figure_path,
        best_index=best_index,
        worst_index=worst_index,
    )

    return {
        "micro_iou": micro_iou,
        "micro_dice": micro_dice,
        "macro_iou": macro_iou,
        "macro_dice": macro_dice,
        "best_index": best_index,
        "worst_index": worst_index,
    }
