import os
import cv2
import json
import random
import argparse
import numpy as np

from _bootstrap import bootstrap_project

bootstrap_project()

from minimap_ml.paths import (
    GENERATED_DATA_DIR,
    ICON_LABELS_DIR,
    MINIMAP_ICONS_DIR,
    TRAINING_IMAGES_DIR,
)


# =========================
# CONFIGURATION
# =========================

ICONS_DIR = MINIMAP_ICONS_DIR
LABELS_DIR = ICON_LABELS_DIR

SQUARE_SIZE = 48

SAMPLES_TOTAL = 3000

SIMPLE_RATIO = 0.45
OVERLAP_RATIO = 0.45
EMPTY_RATIO = 0.10

TRUE_RATIO = 0.60
FALSE_RATIO = 0.40

RANDOM_SEED = 42


SIMPLE_LABEL_FILES = [
    "centered_alone.json",
    "uncentered_alone_labels.json",
    "side_cut.json",
    "corner_cut.json"
]

OVERLAP_LABEL_FILES = [
    "covered_overlap_10-30.json",
    "covered_overlap_30-50.json",
    "covered_overlap_50-80.json"
]

EMPTY_LABEL_FILES = [
    "empties.json"
]


RESIZE_METHODS = [
    cv2.INTER_NEAREST,
    cv2.INTER_LINEAR,
    cv2.INTER_CUBIC,
    cv2.INTER_LANCZOS4
]


# =========================
# OUTILS
# =========================

def normalize_name(name):
    return (
        name.lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace("'", "")
    )


def load_json_list(filepath):
    if not os.path.exists(filepath):
        print(f"⚠️ JSON introuvable : {filepath}")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_labels(label_files):
    all_labels = []

    for filename in label_files:
        path = os.path.join(LABELS_DIR, filename)
        labels = load_json_list(path)
        all_labels.extend(labels)

    return all_labels


def resolve_image_path(label_image_path):
    """
    Le JSON peut contenir un chemin complet ou ancien.
    On récupère donc surtout le nom du fichier image.
    """
    image_name = os.path.basename(label_image_path.replace("\\", "/"))
    return str(TRAINING_IMAGES_DIR / image_name)


def load_champion_icons():
    icons = {}

    for filename in os.listdir(ICONS_DIR):
        if not filename.lower().endswith(".png"):
            continue

        path = str(ICONS_DIR / filename)
        icon = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if icon is None:
            print(f"⚠️ Icône non lisible : {path}")
            continue

        champion_name = os.path.splitext(filename)[0]
        icons[normalize_name(champion_name)] = {
            "name": champion_name,
            "image": icon
        }

    return icons


def find_target_champion(champion_arg, icons):
    normalized = normalize_name(champion_arg)

    if normalized not in icons:
        available = [v["name"] for v in icons.values()]
        raise ValueError(
            f"Champion introuvable : {champion_arg}\n"
            f"Exemples disponibles : {available[:20]}"
        )

    return normalized


def crop_48_from_minimap(label):
    image_path = resolve_image_path(label["image"])
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Image introuvable ou non lisible : {image_path}")

    x = int(label["x"])
    y = int(label["y"])

    crop = image[y:y + SQUARE_SIZE, x:x + SQUARE_SIZE].copy()

    if crop.shape[0] != SQUARE_SIZE or crop.shape[1] != SQUARE_SIZE:
        fixed = np.zeros((SQUARE_SIZE, SQUARE_SIZE, 3), dtype=np.uint8)
        h, w = crop.shape[:2]
        fixed[:h, :w] = crop
        crop = fixed

    return crop


def alpha_blend_icon(background, icon_rgba, center_x, center_y, icon_size):
    """
    Colle une icône PNG avec transparence dans un crop 48x48.
    icon_size correspond à la taille finale approximative de l'icône.
    """
    icon_size = max(4, int(icon_size))

    resize_method = random.choice(RESIZE_METHODS)

    icon_resized = cv2.resize(
        icon_rgba,
        (icon_size, icon_size),
        interpolation=resize_method
    )

    if icon_resized.shape[2] == 4:
        icon_rgb = icon_resized[:, :, :3]
        alpha = icon_resized[:, :, 3] / 255.0
    else:
        icon_rgb = icon_resized[:, :, :3]
        alpha = np.ones((icon_size, icon_size), dtype=np.float32)

    x1 = int(center_x - icon_size // 2)
    y1 = int(center_y - icon_size // 2)
    x2 = x1 + icon_size
    y2 = y1 + icon_size

    bg_h, bg_w = background.shape[:2]

    bx1 = max(0, x1)
    by1 = max(0, y1)
    bx2 = min(bg_w, x2)
    by2 = min(bg_h, y2)

    if bx1 >= bx2 or by1 >= by2:
        return background

    ix1 = bx1 - x1
    iy1 = by1 - y1
    ix2 = ix1 + (bx2 - bx1)
    iy2 = iy1 + (by2 - by1)

    roi = background[by1:by2, bx1:bx2]
    icon_part = icon_rgb[iy1:iy2, ix1:ix2]
    alpha_part = alpha[iy1:iy2, ix1:ix2]

    alpha_part = alpha_part[:, :, None]

    blended = roi * (1 - alpha_part) + icon_part * alpha_part
    background[by1:by2, bx1:bx2] = blended.astype(np.uint8)

    return background


# =========================
# AUGMENTATIONS
# =========================

def apply_random_augmentations(image):
    output = image.copy()
    h, w = output.shape[:2]

    # 50% de chance de ne rien appliquer
    if random.random() < 0.50:
        return output

    # 25% ligne blanche épaisse verticale ou horizontale
    if random.random() < 0.25:
        thickness = random.randint(2, 4)
        if random.random() < 0.5:
            x = random.randint(0, w - 1)
            cv2.line(output, (x, 0), (x, h), (255, 255, 255), thickness)
        else:
            y = random.randint(0, h - 1)
            cv2.line(output, (0, y), (w, y), (255, 255, 255), thickness)

    # 25% ligne blanche fine depuis le centre
    if random.random() < 0.25:
        center = (w // 2, h // 2)
        end = (random.randint(0, w - 1), random.randint(0, h - 1))
        cv2.line(output, center, end, (255, 255, 255), 1)

    # 25% ligne bleue fine depuis le centre
    if random.random() < 0.25:
        center = (w // 2, h // 2)
        end = (random.randint(0, w - 1), random.randint(0, h - 1))
        cv2.line(output, center, end, (255, 0, 0), 1)

    # 25% filtre couleur semi-transparent
    if random.random() < 0.25:
        colors = [
            (0, 255, 255),   # jaune en BGR
            (0, 255, 0),     # vert
            (0, 0, 255),     # rouge
            (255, 0, 0)      # bleu
        ]

        color = random.choice(colors)
        overlay = np.full_like(output, color, dtype=np.uint8)
        output = cv2.addWeighted(output, 0.75, overlay, 0.25, 0)

    return output


# =========================
# GENERATION DES SAMPLES
# =========================

def choose_icon_for_label(target_key, icons, make_true):
    if make_true:
        return target_key, icons[target_key]["image"]

    other_keys = [k for k in icons.keys() if k != target_key]

    if not other_keys:
        raise ValueError("Il faut au moins une autre icône pour générer des labels False.")

    chosen_key = random.choice(other_keys)
    return chosen_key, icons[chosen_key]["image"]


def generate_simple_sample(label, target_key, icons, make_true):
    crop = crop_48_from_minimap(label)

    _, icon = choose_icon_for_label(target_key, icons, make_true)

    icon_x = int(label.get("icon_x", SQUARE_SIZE // 2))
    icon_y = int(label.get("icon_y", SQUARE_SIZE // 2))
    icon_size = int(label.get("radius", 38)*0.75)

    crop = alpha_blend_icon(
        crop,
        icon,
        icon_x,
        icon_y,
        icon_size
    )

    crop = apply_random_augmentations(crop)

    return crop, make_true


def generate_overlap_sample(label, target_key, icons, make_true):
    crop = crop_48_from_minimap(label)

    if make_true:
        # Une des deux icônes est le champion ciblé
        target_position = random.choice([1, 2])

        if target_position == 1:
            icon1_key, icon1 = target_key, icons[target_key]["image"]
            icon2_key, icon2 = choose_icon_for_label(target_key, icons, False)
        else:
            icon1_key, icon1 = choose_icon_for_label(target_key, icons, False)
            icon2_key, icon2 = target_key, icons[target_key]["image"]
    else:
        # Aucune des deux icônes n'est le champion ciblé
        icon1_key, icon1 = choose_icon_for_label(target_key, icons, False)
        icon2_key, icon2 = choose_icon_for_label(target_key, icons, False)

    # Important : icon1 = dessous, icon2 = dessus
    crop = alpha_blend_icon(
        crop,
        icon1,
        int(label["icon_1_x"]),
        int(label["icon_1_y"]),
        int(label.get("icon_1_radius", 38) * 0.75)
    )

    crop = alpha_blend_icon(
        crop,
        icon2,
        int(label["icon_2_x"]),
        int(label["icon_2_y"]),
        int(label.get("icon_2_radius", 38) * 0.75)
    )

    crop = apply_random_augmentations(crop)

    return crop, make_true


def generate_empty_sample(label):
    crop = crop_48_from_minimap(label)
    crop = apply_random_augmentations(crop)
    return crop, False


def save_sample(output_dir, index, image, label):
    img_name = f"sample_{index:06d}.bmp"
    txt_name = f"sample_{index:06d}.txt"

    img_path = os.path.join(output_dir, img_name)
    txt_path = os.path.join(output_dir, txt_name)

    cv2.imwrite(img_path, image)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("True" if label else "False")


# =========================
# MAIN
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "champion",
        type=str,
        help="Nom du champion ciblé, ex: ahri, yasuo, jinx"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=SAMPLES_TOTAL,
        help="Nombre total de samples à générer"
    )

    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    icons = load_champion_icons()
    target_key = find_target_champion(args.champion, icons)

    target_name = icons[target_key]["name"]
    output_dir = GENERATED_DATA_DIR / f"dataset_{normalize_name(target_name)}"

    os.makedirs(output_dir, exist_ok=True)

    simple_labels = load_all_labels(SIMPLE_LABEL_FILES)
    overlap_labels = load_all_labels(OVERLAP_LABEL_FILES)
    empty_labels = load_all_labels(EMPTY_LABEL_FILES)

    if not simple_labels:
        raise ValueError("Aucun label simple chargé.")
    if not overlap_labels:
        raise ValueError("Aucun label overlap chargé.")
    if not empty_labels:
        raise ValueError("Aucun label empty chargé.")

    total_samples = args.samples

    simple_count = int(total_samples * SIMPLE_RATIO)
    overlap_count = int(total_samples * OVERLAP_RATIO)
    empty_count = total_samples - simple_count - overlap_count

    print("===================================")
    print(f"Champion ciblé : {target_name}")
    print(f"Dossier sortie  : {output_dir}")
    print(f"Samples total   : {total_samples}")
    print(f"Simple          : {simple_count}")
    print(f"Overlap         : {overlap_count}")
    print(f"Empty           : {empty_count}")
    print("===================================")

    sample_index = 0

    # -------- SIMPLE 45% --------
    for _ in range(simple_count):
        label = random.choice(simple_labels)
        make_true = random.random() < TRUE_RATIO

        image, binary_label = generate_simple_sample(
            label,
            target_key,
            icons,
            make_true
        )

        save_sample(output_dir, sample_index, image, binary_label)
        sample_index += 1

    # -------- OVERLAP 45% --------
    for _ in range(overlap_count):
        label = random.choice(overlap_labels)
        make_true = random.random() < TRUE_RATIO

        image, binary_label = generate_overlap_sample(
            label,
            target_key,
            icons,
            make_true
        )

        save_sample(output_dir, sample_index, image, binary_label)
        sample_index += 1

    # -------- EMPTY 10% --------
    for _ in range(empty_count):
        label = random.choice(empty_labels)

        image, binary_label = generate_empty_sample(label)

        save_sample(output_dir, sample_index, image, binary_label)
        sample_index += 1

    print("✅ Dataset généré avec succès.")
    print(f"📁 Dossier : {output_dir}")
    print(f"🧪 Nombre de samples : {sample_index}")


if __name__ == "__main__":
    main()
