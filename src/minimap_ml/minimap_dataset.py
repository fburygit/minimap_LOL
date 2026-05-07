import os
import json
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class MinimapDataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        self.images_dir = images_dir
        self.labels_dir = labels_dir

        # On récupère toutes les images
        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".bmp", ".png", ".jpg", ".jpeg"))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]

        # ========================
        # 1. CHARGEMENT IMAGE
        # ========================
        img_path = os.path.join(self.images_dir, img_name)
        image = cv2.imread(img_path)

        if image is None:
            raise ValueError(f"Image non lisible : {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        H, W, _ = image.shape

        # Normalisation [0,1]
        image = image.astype(np.float32) / 255.0

        # (H, W, C) → (C, H, W)
        image = np.transpose(image, (2, 0, 1))

        image_tensor = torch.tensor(image, dtype=torch.float32)

        # ========================
        # 2. CHARGEMENT LABEL
        # ========================
        label_name = os.path.splitext(img_name)[0] + ".json"
        label_path = os.path.join(self.labels_dir, label_name)

        if not os.path.exists(label_path):
            raise ValueError(f"Label introuvable : {label_path}")

        with open(label_path, "r") as f:
            data = json.load(f)

        # ========================
        # 3. CREATION HEATMAP
        # ========================
        heatmap = np.zeros((2, H, W), dtype=np.float32)

        for obj in data["objects"]:
            x = int(obj["x"])
            y = int(obj["y"])
            team = obj["team"]

            # Vérification sécurité
            if not (0 <= x < W and 0 <= y < H):
                continue

            # Canal 0 = BLUE
            if team == "blue":
                self.draw_gaussian(heatmap[0], x, y)

            # Canal 1 = RED
            elif team == "red":
                self.draw_gaussian(heatmap[1], x, y)

        heatmap_tensor = torch.tensor(heatmap, dtype=torch.float32)

        return image_tensor, heatmap_tensor

    # ========================
    # 4. GAUSSIENNE (IMPORTANT)
    # ========================
    def draw_gaussian(self, channel, x, y, sigma=3):
        H, W = channel.shape

        size = int(6 * sigma + 1)
        center = size // 2

        gaussian = np.zeros((size, size), dtype=np.float32)

        for i in range(size):
            for j in range(size):
                gaussian[i, j] = np.exp(
                    -((i - center) ** 2 + (j - center) ** 2) / (2 * sigma ** 2)
                )

        # Définition des zones
        x1 = max(0, x - center)
        y1 = max(0, y - center)
        x2 = min(W, x + center + 1)
        y2 = min(H, y + center + 1)

        g_x1 = max(0, center - x)
        g_y1 = max(0, center - y)
        g_x2 = g_x1 + (x2 - x1)
        g_y2 = g_y1 + (y2 - y1)

        channel[y1:y2, x1:x2] = np.maximum(
            channel[y1:y2, x1:x2],
            gaussian[g_y1:g_y2, g_x1:g_x2]
        )
        
if __name__ == "__main__":
    from minimap_ml.paths import TRAINING_IMAGES_DIR, TRAINING_LABELS_DIR

    dataset = MinimapDataset(TRAINING_IMAGES_DIR, TRAINING_LABELS_DIR)

    img, heatmap = dataset[0]

    print("Image shape :", img.shape)
    print("Heatmap shape :", heatmap.shape)
