import os
import sys
import torch
import torch.nn as nn
from dataset import get_camvid_dataloaders
from model import build_camvid_model

# Paksa encoding stdout ke UTF-8 (untuk terminal Windows)
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def calculate_pixel_accuracy(pred_masks, target_masks, ignore_index=255):
    valid_pixels = target_masks != ignore_index
    correct_pixels = (pred_masks[valid_pixels] == target_masks[valid_pixels]).sum().item()
    total_pixels = valid_pixels.sum().item()
    return correct_pixels / (total_pixels + 1e-8)


def train():
    EPOCHS = 35
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-3
    DATA_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../datasets/CamVid")
    )
    SAVE_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../models")
    )
    MODEL_PATH = os.path.join(SAVE_DIR, "camvid_best_model.pth")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Menggunakan Hardware Acceleration: {device}")
    if device.type == 'cuda':
        print(f"[INFO] GPU Name: {torch.cuda.get_device_name(0)}")

    print("\n[INFO] Me-load dataset CamVid (Split 60/20/20)...")
    train_loader, val_loader, test_loader = get_camvid_dataloaders(
        root_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        image_size=(368, 480),
        num_workers=0
    )
    print(f"[OK] Dataset Siap: {len(train_loader)} batch train, {len(val_loader)} batch val.")

    print("\n[INFO] Membangun arsitektur CNN (DeepLabV3+ MobileNetV2)...")
    model = build_camvid_model(
        architecture="DeepLabV3Plus",
        backbone="mobilenet_v2",
        num_classes=11
    ).to(device)

    # Loss Function (ignore_index=255 untuk mengabaikan piksel tanpa label)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_val_loss = float('inf')

    print("\n" + "="*50)
    print("      MULAI PROCESS TRAINING MODEL DEEP LEARNING      ")
    print("="*50)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_acc = 0.0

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

        # --- PHASE VALIDATION ---
        model.eval()
        val_loss = 0.0
        val_acc = 0.0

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

        scheduler.step(avg_val_loss)

        # Print Progres Epoch
        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | "
              f"Train Loss: {avg_train_loss:.4f} - Acc: {avg_train_acc*100:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} - Acc: {avg_val_acc*100:.2f}%")

        # Simpan Checkpoint Model Terbaik
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  --> [SAVED] Weight terbaik diperbarui -> {MODEL_PATH}")

    print("\n" + "="*50)
    print(f"[SUCCESS] Training Selesai!")
    print(f"Weight model terbaik tersimpan di: {os.path.abspath(MODEL_PATH)}")
    print("="*50)


if __name__ == '__main__':
    train()