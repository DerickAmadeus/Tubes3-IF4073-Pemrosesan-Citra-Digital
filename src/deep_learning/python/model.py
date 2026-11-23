import torch.nn as nn
import segmentation_models_pytorch as smp

def build_camvid_model(architecture="DeepLabV3Plus", backbone="resnet34", num_classes=11):
    arch_map = {
        "DeepLabV3Plus": smp.DeepLabV3Plus,
        "Unet": smp.Unet,
        "UnetPlusPlus": smp.UnetPlusPlus,
        "FPN": smp.FPN,
    }
    if architecture not in arch_map:
        raise ValueError(f"Arsitektur '{architecture}' tidak didukung. Pilih: {list(arch_map.keys())}")

    return arch_map[architecture](
        encoder_name=backbone,
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes,
    )

if __name__ == "__main__":
    # Test instansiasi model lokal (Sanity Check)
    import torch
    
    test_model = build_camvid_model()
    dummy_x = torch.randn(2, 3, 360, 480) # [Batch, Channel, Height, Width]
    output = test_model(dummy_x)
    
    print("Model berhasil dibuat!")
    print("Output Shape:", output.shape) # Harus torch.Size([2, 11, 360, 480])