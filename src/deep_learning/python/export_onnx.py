import os
import sys
import argparse
import torch
import torch.nn.functional as F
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

    # Intercept F.interpolate selama ekspor agar Resize menggunakan mode='nearest'
    # (menghindari warning unsupported Resize mode='linear' di importer ONNX MATLAB)
    orig_interpolate = F.interpolate

    def matlab_safe_interpolate(input, size=None, scale_factor=None, mode="nearest",
                                align_corners=None, recompute_scale_factor=None, antialias=False):
        if mode == "bilinear":
            mode = "nearest"
            align_corners = None
        return orig_interpolate(
            input, size=size, scale_factor=scale_factor, mode=mode,
            align_corners=align_corners, recompute_scale_factor=recompute_scale_factor,
            antialias=antialias,
        )

    F.interpolate = matlab_safe_interpolate
    try:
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
    finally:
        F.interpolate = orig_interpolate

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