import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_dataloaders
from sod_model import SODModel


def iou_loss(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return 1 - iou.mean()

def train_model(base_path, epochs=20, lr=0.001, batch_size=16):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_loader, val_loader, _ = get_dataloaders(base_path, batch_size=batch_size)

    model = SODModel().to(device)

    bce = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")

    for epoch in range(epochs):

        # ---------------- TRAIN ----------------
        model.train()
        train_loss = 0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)

            loss_bce = bce(outputs, masks)
            loss_iou = iou_loss(outputs, masks)
            loss = loss_bce + 0.5 * loss_iou

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)

                outputs = model(images)

                loss_bce = bce(outputs, masks)
                loss_iou = iou_loss(outputs, masks)
                loss = loss_bce + 0.5 * loss_iou

                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "sod_model_weights.pth")
            print("Saved best model ✔")

    print("Training complete. Model saved as sod_model_weights.pth")

if __name__ == "__main__":
    train_model(base_path="/content/", epochs=20)