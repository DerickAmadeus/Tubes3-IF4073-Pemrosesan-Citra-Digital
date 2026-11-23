import os
import sys
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from dataset import get_camvid_dataloaders
from model import build_camvid_model

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def calculate_pixel_accuracy(pred_masks, target_masks, ignore_index=255):
    valid = target_masks != ignore_index
    correct = (pred_masks[valid] == target_masks[valid]).sum().item()
    total = valid.sum().item()
    return correct / (total + 1e-8)


def save_training_curves(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("DeepLabV3+ (ResNet34) - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    axes[1].set_title("DeepLabV3+ (ResNet34) - Pixel Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train():
    EPOCHS = 35
    BATCH_SIZE = 4
    IMAGE_SIZE = (368, 480)  # Kelipatan 16 untuk DeepLabV3+
    SAVE_DIR = "../../models"
    PLOT_DIR = "../../results_dl"
    MODEL_PATH = os.path.join(SAVE_DIR, "camvid_deeplab_resnet34.pth")
    PLOT_PATH = os.path.join(PLOT_DIR, "curve_deeplab_resnet34.png")

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Model 1: DeepLabV3+ (ResNet34) | Device: {device}")

    train_loader, val_loader, _ = get_camvid_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
    )

    model = build_camvid_model(
        architecture="DeepLabV3Plus",
        backbone="resnet34",
        num_classes=11,
    ).to(device)

    # Hybrid Loss: menyeimbangkan akurasi global dan overlap kelas objek kecil
    ce_loss = nn.CrossEntropyLoss(ignore_index=255)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True, ignore_index=255)

    def criterion(outputs, masks):
        return 0.5 * ce_loss(outputs, masks) + 0.5 * dice_loss(outputs, masks)

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-4},
        {"params": model.decoder.parameters(), "lr": 1e-3},
        {"params": model.segmentation_head.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_acc = 0.0, 0.0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_acc += calculate_pixel_accuracy(preds, masks)

        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = train_acc / len(train_loader)

        model.eval()
        val_loss, val_acc = 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)

                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_acc += calculate_pixel_accuracy(preds, masks)

        avg_val_loss = val_loss / len(val_loader)
        avg_val_acc = val_acc / len(val_loader)
        scheduler.step()

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_acc"].append(avg_train_acc)
        history["val_acc"].append(avg_val_acc)

        print(
            f"[DeepLabV3+] Epoch [{epoch+1:02d}/{EPOCHS:02d}] | "
            f"Train Loss: {avg_train_loss:.4f} (Acc: {avg_train_acc*100:.2f}%) | "
            f"Val Loss: {avg_val_loss:.4f} (Acc: {avg_val_acc*100:.2f}%)"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  --> [SAVED] Best model updated: {MODEL_PATH}")

    save_training_curves(history, PLOT_PATH)
    print(f"\n[DONE] Model tersimpan di {MODEL_PATH} | Grafik di {PLOT_PATH}")


if __name__ == "__main__":
    train()