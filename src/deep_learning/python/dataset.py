import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms import functional as TF


class CamVidDataset(Dataset):
    """CamVid image/segmentation-mask dataset."""

    LABEL_COLORS = np.array([
        [128, 128, 128],  # Sky
        [128, 0, 0],      # Building
        [192, 192, 128],  # Pole
        [128, 64, 128],   # Road
        [60, 40, 222],    # Pavement
        [128, 128, 0],    # Tree
        [192, 128, 128],  # SignSymbol
        [64, 64, 128],    # Fence
        [64, 0, 128],     # Car
        [64, 64, 0],      # Pedestrian
        [0, 128, 192],    # Bicyclist
    ], dtype=np.uint8)

    def __init__(self, root_dir, image_size=(368, 480)):
        self.image_dir = os.path.join(root_dir, "CamVid_RGB")
        self.label_dir = os.path.join(root_dir, "CamVid_Label")
        self.image_size = image_size

        self.image_paths = {
            os.path.splitext(name)[0]: os.path.join(self.image_dir, name)
            for name in os.listdir(self.image_dir)
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        self.samples = []
        for label_name in os.listdir(self.label_dir):
            if not label_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            stem = os.path.splitext(label_name)[0].removesuffix("_L")
            if stem in self.image_paths:
                self.samples.append((stem, label_name))
        self.samples.sort()

        if not self.samples:
            raise FileNotFoundError(
                f"Tidak ada pasangan image/label CamVid di {self.image_dir} dan {self.label_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_stem, label_name = self.samples[index]
        image_path = self.image_paths[image_stem]
        image = Image.open(image_path).convert("RGB")
        label = Image.open(os.path.join(self.label_dir, label_name)).convert("RGB")

        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        label = TF.resize(label, self.image_size, interpolation=TF.InterpolationMode.NEAREST)
        image = TF.to_tensor(image)
        image = TF.normalize(image, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        label_rgb = np.asarray(label).astype(np.int16)
        label_colors = self.LABEL_COLORS.astype(np.int16)
        distances = ((label_rgb[:, :, None, :] - label_colors[None, None, :, :]) ** 2).sum(axis=3)
        mask = torch.from_numpy(np.argmin(distances, axis=2).astype(np.int64))
        return image, mask

def get_camvid_dataloaders(
    root_dir=None, 
    batch_size=4, 
    image_size=(368, 480),
    val_split=0.20,
    test_split=0.20,
    num_workers=0
):
    """
    Fungsi penyiapan DataLoaders untuk train, validation, dan test split.
    """
    # Auto-detect absolute path ke data/CamVid
    if root_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.abspath(os.path.join(current_dir, "../../../data/CamVid"))
    
    rgb_dir = os.path.join(root_dir, "CamVid_RGB")
    label_dir = os.path.join(root_dir, "CamVid_Label")

    # Verifikasi keberadaan direktori
    if not os.path.exists(rgb_dir) or not os.path.exists(label_dir):
        raise FileNotFoundError(
            f"\n[ERROR] Folder tidak ditemukan!\n"
            f"Direktori dicari pada:\n"
            f" - RGB  : {rgb_dir}\n"
            f" - Label: {label_dir}"
        )

    # Inisialisasi dataset utama
    dataset = CamVidDataset(root_dir=root_dir, image_size=image_size)
    total_len = len(dataset)

    # Hitung jumlah pembagian sampel
    val_len = int(total_len * val_split)
    test_len = int(total_len * test_split)
    train_len = total_len - val_len - test_len

    # Split dataset secara acak tetapi reproduktif
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len], generator=generator
    )

    # Buat DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"[DataLoaders] Berhasil dibagi -> Train: {train_len} | Val: {val_len} | Test: {test_len}")

    return train_loader, val_loader, test_loader