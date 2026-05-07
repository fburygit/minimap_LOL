import os
import argparse
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from tqdm import tqdm

from _bootstrap import bootstrap_project

bootstrap_project()

from minimap_ml.icon_dataset import IconDataset
from minimap_ml.paths import champion_dataset_dir, champion_model_path
from minimap_ml.small_icon_cnn import SmallIconCNN


# =========================
# CONFIGURATION
# =========================

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

VAL_RATIO = 0.20
TARGET_VAL_ACC = 0.90
MAX_OVERFIT_RATIO = 2.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_attempt(champion_name, dataset_path, attempt_id):
    print(f"\n==============================")
    print(f"Tentative {attempt_id}")
    print(f"Champion : {champion_name}")
    print(f"Dataset  : {dataset_path}")
    print(f"Device   : {DEVICE}")
    print(f"==============================")

    dataset = IconDataset(dataset_path)

    val_size = int(len(dataset) * VAL_RATIO)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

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

    model = SmallIconCNN(input_size=48).to(DEVICE)

    criterion = nn.BCELoss()

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_acc = 0.0
    best_epoch = 0
    best_model_path = champion_model_path(champion_name)
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):
        # =========================
        # TRAIN
        # =========================
        model.train()
        train_loss = 0.0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]",
            leave=False
        )

        for images, labels in train_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).float()

            if labels.ndim == 1:
                labels = labels.unsqueeze(1)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            train_bar.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)

        # =========================
        # VALIDATION
        # =========================
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        val_bar = tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]",
            leave=False
        )

        with torch.no_grad():
            for images, labels in val_bar:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE).float()

                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)

                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = (outputs >= 0.5).float()

                correct += (preds == labels).sum().item()
                total += labels.numel()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total

        overfit_ratio = avg_val_loss / avg_train_loss if avg_train_loss > 0 else float("inf")

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"- Train Loss: {avg_train_loss:.4f} "
            f"- Val Loss: {avg_val_loss:.4f} "
            f"- Val Acc: {val_acc:.4f} "
            f"- Ratio Val/Train: {overfit_ratio:.2f}"
        )

        # =========================
        # SAUVEGARDE DU MEILLEUR MODELE
        # =========================
        if val_acc > best_val_acc and overfit_ratio < MAX_OVERFIT_RATIO:
            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(model.state_dict(), best_model_path)

            print(
                f"✅ Nouveau meilleur modèle sauvegardé : "
                f"{best_model_path} | Val Acc: {best_val_acc:.4f}"
            )

    print("\nRésultat tentative :")
    print(f"Meilleure Val Acc : {best_val_acc:.4f}")
    print(f"Meilleure epoch   : {best_epoch}")

    return best_val_acc, best_epoch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "champion",
        type=str,
        help="Nom du champion, ex: ahri"
    )

    args = parser.parse_args()

    champion_name = args.champion.lower()
    dataset_path = champion_dataset_dir(champion_name)

    if not os.path.exists(dataset_path):
        raise ValueError(f"Dataset introuvable : {dataset_path}")

    attempt = 1
    best_acc = 0.0

    while best_acc < TARGET_VAL_ACC:
        best_acc, best_epoch = train_one_attempt(
            champion_name,
            dataset_path,
            attempt
        )

        if best_acc < TARGET_VAL_ACC:
            print(
                f"⚠️ Accuracy insuffisante : {best_acc:.4f} "
                f"< {TARGET_VAL_ACC}. Nouvelle tentative from scratch..."
            )
            attempt += 1

    print("\n🎯 Critère atteint !")
    print(f"Champion : {champion_name}")
    print(f"Best Val Acc : {best_acc:.4f}")
    print(f"Modèle sauvegardé : {champion_model_path(champion_name)}")


if __name__ == "__main__":
    main()
