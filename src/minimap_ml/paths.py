from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
GENERATED_DATA_DIR = DATA_DIR / "generated"
MODELS_DIR = ROOT_DIR / "models"

TRAINING_IMAGES_DIR = RAW_DATA_DIR / "training_images"
TRAINING_LABELS_DIR = RAW_DATA_DIR / "training_labels"
MINIMAP_ICONS_DIR = RAW_DATA_DIR / "minimap_icons"
ICON_LABELS_DIR = RAW_DATA_DIR / "icon_labels"

HEATMAP_MODEL_PATH = MODELS_DIR / "minimap_icons_detector.pth"


def champion_dataset_dir(champion_name):
    return GENERATED_DATA_DIR / f"dataset_{champion_name}"


def champion_model_path(champion_name):
    return MODELS_DIR / f"{champion_name}_icon_classifier_best.pth"

