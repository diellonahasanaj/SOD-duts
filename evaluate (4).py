import torch
import numpy as np
import matplotlib.pyplot as plt

from sod_model import SODModel
from data_loader import get_dataloaders

def calculate_metrics(pred, target):

    pred = (pred > 0.5).float()

    intersection = (pred * target).sum()

    union = pred.sum() + target.sum() - intersection

    iou = intersection / (union + 1e-6)

    precision = intersection / (pred.sum() + 1e-6)

    recall = intersection / (target.sum() + 1e-6)

    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

    return (
        iou.item(),
        precision.item(),
        recall.item(),
        f1.item()
    )

def visualize_results(image, gt_mask, pred_mask):

    image = image.cpu().permute(1, 2, 0).numpy()

    gt_mask = gt_mask.cpu().squeeze().numpy()

    pred_mask = (pred_mask > 0.5).float()
    pred_mask = pred_mask.cpu().squeeze().numpy()

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(image)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(gt_mask, cmap="gray")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(pred_mask, cmap="gray")
    plt.title("Prediction")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(image)
    plt.imshow(pred_mask, cmap="jet", alpha=0.5)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()

def run_evaluation():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    model = SODModel().to(device)

    model.load_state_dict(
        torch.load(
            "sod_model_weights.pth",
            map_location=device
        )
    )

    model.eval()

    _, _, test_loader = get_dataloaders(
        "/content",
        batch_size=1
    )

    metrics = []

    with torch.no_grad():

        for idx, (images, masks) in enumerate(test_loader):

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            iou, precision, recall, f1 = calculate_metrics(
                outputs,
                masks
            )

            metrics.append([
                iou,
                precision,
                recall,
                f1
            ])

            if idx < 3:

                visualize_results(
                    images[0],
                    masks[0],
                    outputs[0]
                )

    metrics = np.mean(metrics, axis=0)

    print("\n===== FINAL RESULTS =====")

    print(f"Mean IoU: {metrics[0]:.4f}")

    print(f"Mean Precision: {metrics[1]:.4f}")

    print(f"Mean Recall: {metrics[2]:.4f}")

    print(f"Mean F1-Score: {metrics[3]:.4f}")

if __name__ == "__main__":

    run_evaluation()