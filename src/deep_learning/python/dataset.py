import os
import json
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision.transforms import functional as TF

CAMVID_CLASSES = [
    'Sky', 'Building', 'Pole', 'Road', 'Pavement',
    'Tree', 'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist'
]

# Pemetaan lengkap 32 kelas asli CamVid -> 11 kelas standar (0-10), Void = 255
CAMVID_32_TO_11 = {
    # 0: Sky
    (128, 128, 128): 0,   # Sky

    # 1: Building
    (128, 0, 0): 1,       # Building
    (0, 128, 64): 1,      # Bridge
    (192, 0, 192): 1,     # Archway
    (64, 192, 0): 1,      # Wall
    (64, 0, 64): 1,       # Tunnel

    # 2: Pole
    (192, 192, 128): 2,   # Column_Pole / Pole
    (0, 0, 64): 2,        # TrafficCone

    # 3: Road
    (128, 64, 128): 3,    # Road
    (128, 0, 192): 3,     # LaneMkgsDriv
    (192, 0, 64): 3,      # LaneMkgsNonDriv
    (128, 128, 192): 3,   # RoadShoulder

    # 4: Pavement
    (0, 0, 192): 4,       # Sidewalk
    (64, 192, 128): 4,    # ParkingBlock

    # 5: Tree
    (128, 128, 0): 5,     # Tree
    (192, 192, 0): 5,     # VegetationMisc

    # 6: SignSymbol
    (192, 128, 128): 6,   # SignSymbol
    (128, 128, 64): 6,    # Misc_Text
    (0, 64, 64): 6,       # TrafficLight

    # 7: Fence
    (64, 64, 128): 7,     # Fence

    # 8: Car
    (64, 0, 128): 8,      # Car
    (64, 128, 192): 8,    # SUVPickupTruck
    (192, 128, 192): 8,   # Truck_Bus
    (192, 64, 128): 8,    # Train
    (128, 64, 64): 8,     # OtherMoving

    # 9: Pedestrian
    (64, 64, 0): 9,       # Pedestrian
    (192, 128, 64): 9,    # Child
    (64, 0, 192): 9,      # CartLuggagePram
    (64, 128, 64): 9,     # Animal

    # 10: Bicyclist
    (0, 128, 192): 10,    # Bicyclist
    (192, 0, 128): 10,    # MotorcycleScooter

    # 255: Void / Unlabeled (diabaikan oleh CrossEntropyLoss & evaluasi mIoU)
    (0, 0, 0): 255,       # Void
}


class CamVidDataset(Dataset):
    """CamVid dataset dengan pengelompokan 32 kelas asli menjadi 11 kelas."""

    # Warna visualisasi untuk 11 kelas output (dipakai oleh eval.py)
    LABEL_COLORS = np.array([
        [128, 128, 128],  # 0. Sky
        [128, 0, 0],      # 1. Building
        [192, 192, 128],  # 2. Pole
        [128, 64, 128],   # 3. Road
        [0, 0, 192],      # 4. Pavement
        [128, 128, 0],    # 5. Tree
        [192, 128, 128],  # 6. SignSymbol
        [64, 64, 128],    # 7. Fence
        [64, 0, 128],     # 8. Car
        [64, 64, 0],      # 9. Pedestrian
        [0, 128, 192],    # 10. Bicyclist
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

        # Bangun 3D Lookup Table [256, 256, 256] untuk mapping instan O(1)
        self.rgb_lut = self._build_lut()

    def _build_lut(self):
        lut = np.full((256, 256, 256), fill_value=255, dtype=np.uint8)

        # Cek sampel pertama apakah channel warna label menggunakan RGB atau BGR
        sample_label = np.asarray(
            Image.open(os.path.join(self.label_dir, self.samples[0][1])).convert("RGB")
        )
        rgb_set = set(CAMVID_32_TO_11.keys())
        bgr_set = {(b, g, r) for (r, g, b) in rgb_set}

        flat_pixels = sample_label.reshape(-1, 3)
        sample_tuples = [tuple(p) for p in flat_pixels[::50]]
        rgb_hits = sum(1 for p in sample_tuples if p in rgb_set)
        bgr_hits = sum(1 for p in sample_tuples if p in bgr_set)

        use_bgr = bgr_hits > rgb_hits
        for (r, g, b), cls_id in CAMVID_32_TO_11.items():
            if use_bgr:
                lut[b, g, r] = cls_id
            else:
                lut[r, g, b] = cls_id

        return lut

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

        label_rgb = np.asarray(label)
        mask_np = self.rgb_lut[label_rgb[:, :, 0], label_rgb[:, :, 1], label_rgb[:, :, 2]]
        mask = torch.from_numpy(mask_np.astype(np.int64))
        return image, mask


def get_camvid_dataloaders(
    root_dir=None,
    batch_size=4,
    image_size=(368, 480),
    val_split=0.20,
    test_split=0.20,
    num_workers=0
):
    if root_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.abspath(os.path.join(current_dir, "../../../datasets/CamVid"))

    rgb_dir = os.path.join(root_dir, "CamVid_RGB")
    label_dir = os.path.join(root_dir, "CamVid_Label")

    if not os.path.exists(rgb_dir) or not os.path.exists(label_dir):
        raise FileNotFoundError(
            f"\n[ERROR] Folder tidak ditemukan!\n"
            f" - RGB  : {rgb_dir}\n"
            f" - Label: {label_dir}"
        )

    dataset = CamVidDataset(root_dir=root_dir, image_size=image_size)
    split_file = os.path.join(root_dir, "split_60_20_20.json")
    stem_to_idx = {stem: idx for idx, (stem, _) in enumerate(dataset.samples)}

    if os.path.exists(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            split_data = json.load(f)

        train_indices = [stem_to_idx[s] for s in split_data["train"] if s in stem_to_idx]
        val_indices = [stem_to_idx[s] for s in split_data["val"] if s in stem_to_idx]
        test_indices = [stem_to_idx[s] for s in split_data["test"] if s in stem_to_idx]

        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)
        test_dataset = Subset(dataset, test_indices)
        source_info = f"Loaded dari {os.path.basename(split_file)}"
    else:
        total_len = len(dataset)
        val_len = int(total_len * val_split)
        test_len = int(total_len * test_split)
        train_len = total_len - val_len - test_len

        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_len, val_len, test_len], generator=generator
        )

        split_data = {
            "train": [dataset.samples[i][0] for i in train_dataset.indices],
            "val": [dataset.samples[i][0] for i in val_dataset.indices],
            "test": [dataset.samples[i][0] for i in test_dataset.indices],
        }
        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(split_data, f, indent=2)
        source_info = f"Generated & saved ke {os.path.basename(split_file)}"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(
        f"[DataLoaders] ({source_info}) -> "
        f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_camvid_dataloaders(batch_size=4)
    imgs, masks = next(iter(test_loader))
    unique_ids = torch.unique(masks).tolist()
    present_names = [CAMVID_CLASSES[i] if i < 11 else "Void(255)" for i in unique_ids]
    print(f"Unique IDs   : {unique_ids}")
    print(f"Kelas terbaca: {present_names}")