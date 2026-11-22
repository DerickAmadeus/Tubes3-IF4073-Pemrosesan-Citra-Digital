import torch
import segmentation_models_pytorch as smp
import os

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../models")
)

# Load Arsitektur & Weight Model
model = smp.DeepLabV3Plus(
    encoder_name='mobilenet_v2', in_channels=3, classes=11
)
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'camvid_best_model.pth')))
model.eval()

# Tinggi input harus habis dibagi 16 untuk encoder MobileNetV2.
dummy_input = torch.randn(1, 3, 368, 480)
onnx_path = os.path.join(MODEL_DIR, 'camvid_model.onnx')

# Export Ke Format ONNX
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input_image'],
    output_names=['output_mask'],
    dynamic_axes={
        'input_image': {0: 'batch_size'},
        'output_mask': {0: 'batch_size'},
    },
)

print(f'Konversi sukses! File ONNX tersimpan di: {onnx_path}')