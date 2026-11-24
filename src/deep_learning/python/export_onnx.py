import os
import sys
import argparse
import torch
from model import build_camvid_model

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

EXPORT_CONFIGS = {
    "deeplab": {
        "label": "DeepLabV3+ (ResNet34)",
        "pth_path": "../../models/camvid_deeplab_resnet34.pth",
        "onnx_path": "../../models/camvid_deeplab_resnet34.onnx",
        "architecture": "DeepLabV3Plus",
        "backbone": "resnet34",
        "image_size": (368, 480),
    },
    "unetpp": {
        "label": "U-Net++ (ResNet34)",
        "pth_path": "../../models/camvid_unetpp_resnet34.pth",
        "onnx_path": "../../models/camvid_unetpp_resnet34.onnx",
        "architecture": "UnetPlusPlus",
        "backbone": "resnet34",
        "image_size": (384, 480),
    },
}


def export_single(cfg):
    model = build_camvid_model(
        architecture=cfg["architecture"],
        backbone=cfg["backbone"],
        num_classes=11,
    )
    model.load_state_dict(torch.load(cfg["pth_path"], map_location="cpu"))
    model.eval()

    h, w = cfg["image_size"]
    dummy_input = torch.randn(1, 3, h, w)

    # Model diekspor apa adanya (upsampling bilinear tetap bilinear) agar hasil di MATLAB
    # identik dengan PyTorch. Upsampling bilinear align_corners=True pada DeepLabV3+
    # menjadi operator Resize yang tidak didukung importer MATLAB; operator tersebut
    # diimplementasikan di src/deep_learning/matlab/onnx_patches/onnxResize.m dan
    # dipasang otomatis oleh setup_onnx_model.m.
    torch.onnx.export(
        model,
        dummy_input,
        cfg["onnx_path"],
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["output_mask"],
    )

    size_mb = os.path.getsize(cfg["onnx_path"]) / (1024 * 1024)
    print(f"[OK] {cfg['label']} -> {os.path.abspath(cfg['onnx_path'])} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Ekspor model CamVid ke ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "deeplab", "unetpp"],
        help="Pilih model yang akan diekspor (default: all)",
    )
    args = parser.parse_args()

    targets = ["deeplab", "unetpp"] if args.model == "all" else [args.model]

    for key in targets:
        cfg = EXPORT_CONFIGS[key]
        if not os.path.exists(cfg["pth_path"]):
            if args.model != "all":
                raise FileNotFoundError(f"File bobot tidak ditemukan: {cfg['pth_path']}")
            print(f"[SKIP] {cfg['label']} belum tersedia ({cfg['pth_path']})")
            continue
        export_single(cfg)


if __name__ == "__main__":
    main()