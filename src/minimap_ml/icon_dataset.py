import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset


class IconDataset(Dataset):
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir

        self.image_files = sorted([
            f for f in os.listdir(dataset_dir)
            if f.lower().endswith(".bmp")
        ])

        if len(self.image_files) == 0:
            raise ValueError(f"Aucune image BMP trouvée dans : {dataset_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_filename = self.image_files[idx]

        image_path = os.path.join(self.dataset_dir, image_filename)

        # txt associé
        txt_filename = os.path.splitext(image_filename)[0] + ".txt"
        txt_path = os.path.join(self.dataset_dir, txt_filename)

        # =========================
        # IMAGE
        # =========================
        image_bgr = cv2.imread(image_path)

        if image_bgr is None:
            raise ValueError(f"Image non lisible : {image_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        image_norm = image_rgb.astype(np.float32) / 255.0

        image_tensor = torch.tensor(
            np.transpose(image_norm, (2, 0, 1)),
            dtype=torch.float32
        )

        # =========================
        # LABEL
        # =========================
        with open(txt_path, "r", encoding="utf-8") as f:
            label_str = f.read().strip()

        label = 1.0 if label_str == "True" else 0.0

        label_tensor = torch.tensor([label], dtype=torch.float32)

        return image_tensor, label_tensor


# =========================
# TEST
# =========================

if __name__ == "__main__":
    from minimap_ml.paths import champion_dataset_dir

    dataset = IconDataset(champion_dataset_dir("ahri"))

    print("Nombre de samples :", len(dataset))

    image, label = dataset[0]

    print("Image shape :", image.shape)
    print("Label :", label)
