import torch.nn as nn
import segmentation_models_pytorch as smp

def build_camvid_model(architecture="DeepLabV3Plus", backbone="mobilenet_v2", num_classes=11):
    if architecture == "DeepLabV3Plus":
        model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,     
        )
    elif architecture == "Unet":
        model = smp.Unet(
            encoder_name=backbone,
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )
    else:
        raise ValueError(f"Arsitektur '{architecture}' belum didukung.")
        
    return model

if __name__ == "__main__":
    # Test instansiasi model lokal (Sanity Check)
    import torch
    
    test_model = build_camvid_model()
    dummy_x = torch.randn(2, 3, 360, 480) # [Batch, Channel, Height, Width]
    output = test_model(dummy_x)
    
    print("Model berhasil dibuat!")
    print("Output Shape:", output.shape) # Harus torch.Size([2, 11, 360, 480])