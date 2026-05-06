import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam

from SmallMapNet import SmallMapNet
from MinimapDataset import MinimapDataset


# =========================
# CONFIGURATION
# =========================

IMAGES_DIR = "training_images"
LABELS_DIR = "training_labels"

BATCH_SIZE = 4
LEARNING_RATE = 0.001
EPOCHS = 20

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print(f"Device utilisé : {DEVICE}")

    # 1. Chargement du dataset
    dataset = MinimapDataset(
        images_dir=IMAGES_DIR,
        labels_dir=LABELS_DIR
    )

    print(f"Nombre total d'images : {len(dataset)}")

    # 2. Découpage train / validation
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    print(f"Images entraînement : {len(train_dataset)}")
    print(f"Images validation : {len(val_dataset)}")

    # 3. DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # 4. Modèle
    model = SmallMapNet().to(DEVICE)

    # 5. Loss + Optimizer
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    # 6. Boucle d'entraînement
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0

        for images, heatmaps in train_loader:
            images = images.to(DEVICE)
            heatmaps = heatmaps.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, heatmaps)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # 7. Validation
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for images, heatmaps in val_loader:
                images = images.to(DEVICE)
                heatmaps = heatmaps.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, heatmaps)

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"- Train Loss: {avg_train_loss:.4f} "
            f"- Val Loss: {avg_val_loss:.4f}"
        )

    # 8. Sauvegarde du modèle
    torch.save(model.state_dict(), "minimap_icons_detector.pth")
    print("Modèle sauvegardé : minimap_icons_detector.pth")


if __name__ == "__main__":
    main()