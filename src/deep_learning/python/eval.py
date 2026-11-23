import os
import sys
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataset import get_camvid_dataloaders, CamVidDataset, CAMVID_CLASSES
from model import build_camvid_model

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

MODEL_CONFIGS = {
    "deeplab": {
        "label": "DeepLabV3+ (ResNet34)",
        "path": "../../models/camvid_deeplab_resnet34.pth",
        "architecture": "DeepLabV3Plus",
        "backbone": "resnet34",
        "image_size": (368, 480),
        "sample_dir": "test_samples_deeplab",
    },
    "unetpp": {
        "label": "U-Net++ (ResNet34)",
        "path": "../../models/camvid_unetpp_resnet34.pth",
        "architecture": "UnetPlusPlus",
        "backbone": "resnet34",
        "image_size": (384, 480),
        "sample_dir": "test_samples_unetpp",
    }
}


def mask_to_rgb(mask):
    """Konversi mask kelas (0-10, 255=Void) ke citra RGB."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = (mask >= 0) & (mask < 11)
    rgb[valid] = CamVidDataset.LABEL_COLORS[mask[valid]]
    return rgb


def denormalize_image(tensor_img):
    """Mengembalikan gambar dari normalisasi ImageNet ke RGB [0, 255] untuk visualisasi."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor_img.cpu().permute(1, 2, 0).numpy()
    img = (img * std) + mean
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def compute_metrics(conf_matrix):
    """Hitung Pixel Accuracy, IoU per kelas, dan mIoU dari confusion matrix."""
    pixel_acc = np.diag(conf_matrix).sum() / (conf_matrix.sum() + 1e-8)
    intersection = np.diag(conf_matrix)
    union = conf_matrix.sum(axis=1) + conf_matrix.sum(axis=0) - intersection
    iou_per_class = intersection / (union + 1e-8)
    miou = np.nanmean(iou_per_class)
    return pixel_acc, iou_per_class, miou


def evaluate_single(cfg, device, out_dir):
    samples_dir = os.path.join(out_dir, cfg["sample_dir"])
    os.makedirs(samples_dir, exist_ok=True)

    _, _, test_loader = get_camvid_dataloaders(
        batch_size=4,
        image_size=cfg["image_size"],
        num_workers=0,
    )

    model = build_camvid_model(
        architecture=cfg["architecture"],
        backbone=cfg["backbone"],
        num_classes=11,
    ).to(device)
    model.load_state_dict(torch.load(cfg["path"], map_location=device))
    model.eval()

    num_classes = 11
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    saved_samples = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            targets = masks.numpy()

            for p, t in zip(preds, targets):
                valid = (t >= 0) & (t < num_classes)
                hist = np.bincount(
                    num_classes * t[valid].astype(int) + p[valid].astype(int),
                    minlength=num_classes ** 2,
                ).reshape(num_classes, num_classes)
                conf_matrix += hist

            if saved_samples < 5:
                for i in range(images.size(0)):
                    if saved_samples >= 5:
                        break
                    img_np = denormalize_image(images[i])
                    gt_rgb = mask_to_rgb(targets[i])
                    pred_rgb = mask_to_rgb(preds[i])

                    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
                    axes[0].imshow(img_np)
                    axes[0].set_title("Citra Asli (Test)")
                    axes[1].imshow(gt_rgb)
                    axes[1].set_title("Ground Truth (11 Kelas)")
                    axes[2].imshow(pred_rgb)
                    axes[2].set_title(f"Prediksi {cfg['label']}")
                    for ax in axes:
                        ax.axis("off")

                    plt.tight_layout()
                    plt.savefig(os.path.join(samples_dir, f"test_sample_{saved_samples+1}.png"), dpi=150)
                    plt.close(fig)
                    saved_samples += 1

    pixel_acc, iou_per_class, miou = compute_metrics(conf_matrix)

    print("\n" + "=" * 48)
    print(f"  HASIL EVALUASI: {cfg['label']}")
    print("=" * 48)
    print(f"Global Pixel Accuracy : {pixel_acc*100:.2f}%")
    print(f"Mean IoU (mIoU)       : {miou*100:.2f}%")
    print("-" * 48)
    for idx, cls_name in enumerate(CAMVID_CLASSES):
        print(f"  {cls_name:<12} : {iou_per_class[idx]*100:.2f}%")
    print("=" * 48)
    print(f"[OK] Sampel visual disimpan di: {os.path.abspath(samples_dir)}")

    return {
        "label": cfg["label"],
        "pixel_acc": pixel_acc,
        "miou": miou,
        "iou_per_class": iou_per_class,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluasi model segmentasi CamVid")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "deeplab", "unetpp"],
        help="Pilih model yang akan dievaluasi (default: all)",
    )
    args = parser.parse_args()

    OUT_DIR = "../../results_dl"
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = ["deeplab", "unetpp"] if args.model == "all" else [args.model]
    results = []

    for key in targets:
        cfg = MODEL_CONFIGS[key]
        if not os.path.exists(cfg["path"]):
            if args.model != "all":
                raise FileNotFoundError(f"File model tidak ditemukan: {cfg['path']}")
            print(f"[SKIP] {cfg['label']} belum tersedia ({cfg['path']})")
            continue
        results.append(evaluate_single(cfg, device, OUT_DIR))

    # Tampilkan ringkasan perbandingan jika lebih dari 1 model dievaluasi
    if len(results) > 1:
        print("\n" + "=" * 68)
        print("               RINGKASAN PERBANDINGAN MODEL (TEST SET)              ")
        print("=" * 68)
        header = f"{'Kelas / Metrik':<18} | " + " | ".join(f"{r['label']:<21}" for r in results)
        print(header)
        print("-" * len(header))
        print(f"{'Pixel Accuracy':<18} | " + " | ".join(f"{r['pixel_acc']*100:>20.2f}%" for r in results))
        print(f"{'Mean IoU (mIoU)':<18} | " + " | ".join(f"{r['miou']*100:>20.2f}%" for r in results))
        print("-" * len(header))
        for idx, cls_name in enumerate(CAMVID_CLASSES):
            row = f"{cls_name:<18} | " + " | ".join(f"{r['iou_per_class'][idx]*100:>20.2f}%" for r in results)
            print(row)
        print("=" * len(header))


if __name__ == "__main__":
    main()