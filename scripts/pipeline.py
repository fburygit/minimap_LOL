import os
import cv2
import torch
import numpy as np

from _bootstrap import bootstrap_project

bootstrap_project()

from minimap_ml.paths import HEATMAP_MODEL_PATH, TRAINING_IMAGES_DIR, champion_model_path
from minimap_ml.small_icon_cnn import SmallIconCNN
from minimap_ml.small_map_net import SmallMapNet


# =========================
# CONFIGURATION
# =========================

IMAGES_DIR = TRAINING_IMAGES_DIR

CHAMPIONS = [
    "garen",
    "yone",
    "lux",
    "caitlyn",
    "senna",
    "sion",
    "twitch",
    "aurelionsol",
    "kindred"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

THRESHOLD = 0.10
CONFIDENCE_THRESHOLD = 0.50
CROP_SIZE = 48
DISPLAY_SCALE = 2.8

WINDOW_NAME = "Pipeline Detection"


# =========================
# 1. CHARGEMENT DES MODELES
# =========================

def load_heatmap_model():
    model = SmallMapNet().to(DEVICE)
    model.load_state_dict(torch.load(HEATMAP_MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def load_icon_models():
    models = {}

    for champion in CHAMPIONS:
        model_path = champion_model_path(champion)

        if not os.path.exists(model_path):
            print(f"⚠️ Modèle manquant : {model_path}")
            continue

        model = SmallIconCNN(input_size=48).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        models[champion] = model

    if not models:
        raise ValueError("Aucun modèle de reconnaissance d’icône chargé.")

    return models


# =========================
# 2. SCREENSHOT / MINIMAP
# =========================

def get_minimap_image_from_file(image_path):
    """
    Version actuelle TP :
    on charge directement une image BMP déjà cropée.

    Version future :
    remplacer cette fonction par :
    screenshot.py -> crop_minimap.py -> image minimap.
    """
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise ValueError(f"Image introuvable : {image_path}")

    return image_bgr


# =========================
# 3. PREPROCESSING
# =========================

def preprocess_minimap(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0

    tensor = np.transpose(image_norm, (2, 0, 1))
    tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0)

    return tensor


def preprocess_crop(crop_bgr):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_norm = crop_rgb.astype(np.float32) / 255.0

    tensor = np.transpose(crop_norm, (2, 0, 1))
    tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0)

    return tensor


# =========================
# 4. INFERENCE HEATMAP
# =========================

def run_heatmap_inference(model, minimap_bgr):
    input_tensor = preprocess_minimap(minimap_bgr).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)

    heatmaps = output.squeeze(0).cpu().numpy()

    blue_heatmap = heatmaps[0]
    red_heatmap = heatmaps[1]

    return blue_heatmap, red_heatmap


# =========================
# 5. INTERPRETATION HEATMAP
# =========================

def extract_detections_from_heatmap(heatmap, threshold=0.10, min_area=8, max_area=700):
    mask = (heatmap > threshold).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cx = x + w // 2
        cy = y + h // 2

        score = float(np.max(heatmap[y:y + h, x:x + w]))

        detections.append({
            "x": int(cx),
            "y": int(cy),
            "heatmap_score": score,
            "bbox": [int(x), int(y), int(w), int(h)]
        })

    return sorted(detections, key=lambda d: d["heatmap_score"], reverse=True)


def get_icon_detections(blue_heatmap, red_heatmap):
    blue_detections = extract_detections_from_heatmap(blue_heatmap, THRESHOLD)
    red_detections = extract_detections_from_heatmap(red_heatmap, THRESHOLD)

    detections = []

    for det in blue_detections:
        det["team"] = "blue"
        detections.append(det)

    for det in red_detections:
        det["team"] = "red"
        detections.append(det)

    return detections


# =========================
# 6. CROP AUTOUR DES ICONES
# =========================

def crop_around_point(image_bgr, cx, cy, crop_size=48):
    h, w = image_bgr.shape[:2]
    half = crop_size // 2

    x1 = cx - half
    y1 = cy - half
    x2 = cx + half
    y2 = cy + half

    crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    crop[dst_y1:dst_y2, dst_x1:dst_x2] = image_bgr[src_y1:src_y2, src_x1:src_x2]

    return crop


# =========================
# 7. RECONNAISSANCE CHAMPIONS
# =========================

def classify_crop_with_all_models(crop_bgr, icon_models):
    crop_tensor = preprocess_crop(crop_bgr).to(DEVICE)

    scores = {}

    with torch.no_grad():
        for champion, model in icon_models.items():
            output = model(crop_tensor)
            scores[champion] = float(output.item())

    return scores


def build_probability_matrix(minimap_bgr, detections, icon_models):
    """
    Matrice :
    lignes = icônes détectées
    colonnes = champions
    valeurs = probabilité de présence du champion dans le crop
    """
    matrix = []

    for i, det in enumerate(detections):
        x, y = det["x"], det["y"]

        crop = crop_around_point(minimap_bgr, x, y, CROP_SIZE)
        scores = classify_crop_with_all_models(crop, icon_models)

        best_champion = max(scores, key=scores.get)
        best_score = scores[best_champion]

        h, w = minimap_bgr.shape[:2]

        u = x / w
        v = y / h

        row = {
            "detection_id": i,
            "team": det["team"],
            "x": x,
            "y": y,
            "u": u,
            "v": v,
            "best_champion": best_champion,
            "best_score": best_score,
            "scores": scores
        }

        matrix.append(row)

    return matrix


# =========================
# 8. DETERMINATION ALGORITHMIQUE
# =========================

def assign_champions_from_probability_matrix(probability_matrix):
    """
    Version simple actuelle :
    pour chaque détection, on prend le champion avec la proba max.

    Version future :
    intégrer les données temps réel du jeu :
    - champions réellement présents dans la partie
    - historique temporel
    - positions précédentes
    - rôle/lane
    - tracking
    """
    assigned = []

    already_used = set()

    sorted_rows = sorted(
        probability_matrix,
        key=lambda r: r["best_score"],
        reverse=True
    )

    for row in sorted_rows:
        champion = row["best_champion"]

        # Évite d’attribuer deux fois le même champion si possible
        if champion in already_used:
            sorted_scores = sorted(
                row["scores"].items(),
                key=lambda item: item[1],
                reverse=True
            )

            chosen_champion = champion
            chosen_score = row["best_score"]

            for candidate, score in sorted_scores:
                if candidate not in already_used:
                    chosen_champion = candidate
                    chosen_score = score
                    break

            champion = chosen_champion
            score = chosen_score
        else:
            score = row["best_score"]

        already_used.add(champion)

        assigned.append({
            "team": row["team"],
            "champion": champion,
            "score": score,
            "x": row["x"],
            "y": row["y"],
            "u": row["u"],
            "v": row["v"]
        })

    return assigned


# =========================
# 9. AFFICHAGE MATRICE PROBABILITES
# =========================

def print_probability_matrix(probability_matrix):
    print("\nMatrice de probabilité de présence :")

    header = "Detection | Team | Position | " + " | ".join(CHAMPIONS)
    print(header)
    print("-" * len(header))

    for row in probability_matrix:
        values = []

        for champion in CHAMPIONS:
            score = row["scores"].get(champion, 0.0)
            values.append(f"{score:.2f}")

        line = (
            f"{row['detection_id']:>9} | "
            f"{row['team']:<4} | "
            f"({row['x']},{row['y']}) | "
            + " | ".join(values)
        )

        print(line)


# =========================
# 10. VISUALISATION OVERLAY
# =========================

def draw_text_with_outline(img, text, pos, font_scale, color, thickness=1):
    x, y = pos

    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA
    )

    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_label_box(img, text, x, y, color):
    font_scale = 0.42
    thickness = 1
    pad = 4

    (tw, th), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness
    )

    x1 = max(0, x)
    y1 = max(0, y - th - baseline - pad * 2)
    x2 = min(img.shape[1], x + tw + pad * 2)
    y2 = min(img.shape[0], y + pad)

    overlay = img.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (20, 20, 20),
        -1
    )

    img[:] = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        color,
        1
    )

    draw_text_with_outline(
        img,
        text,
        (x1 + pad, y2 - pad - baseline),
        font_scale,
        color,
        thickness
    )


def draw_final_overlay(minimap_bgr, assigned_champions, image_name, index, total):
    output = minimap_bgr.copy()

    for item in assigned_champions:
        x = item["x"]
        y = item["y"]
        team = item["team"]
        champion = item["champion"]
        score = item["score"]
        u = item["u"]
        v = item["v"]

        color = (255, 80, 40) if team == "blue" else (40, 40, 255)

        cv2.circle(output, (x, y), 8, (0, 0, 0), 3)
        cv2.circle(output, (x, y), 8, color, 2)

        if score < CONFIDENCE_THRESHOLD:
            label = f"unknown {score * 100:.0f}%"
        else:
            label = f"{champion} {score * 100:.0f}%"

        uv_text = f"UV({u:.2f},{v:.2f})"

        draw_label_box(output, label, x + 8, y - 10, color)

        draw_text_with_outline(
            output,
            uv_text,
            (x + 8, y + 12),
            0.35,
            color,
            1
        )

    draw_text_with_outline(
        output,
        f"{index + 1}/{total} - {image_name}",
        (10, 22),
        0.55,
        (255, 255, 255),
        1
    )

    return output


# =========================
# 11. BOUCLE PRINCIPALE
# =========================

def main():
    print(f"Device utilisé : {DEVICE}")

    heatmap_model = load_heatmap_model()
    icon_models = load_icon_models()

    print(f"Modèles champions chargés : {list(icon_models.keys())}")

    image_files = [
        f"{i}.bmp"
        for i in range(1, 97)
        if os.path.exists(os.path.join(IMAGES_DIR, f"{i}.bmp"))
    ]

    if not image_files:
        raise ValueError("Aucune image 1.bmp à 96.bmp trouvée.")

    total = len(image_files)
    index = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        image_name = image_files[index]
        image_path = os.path.join(IMAGES_DIR, image_name)

        print("\n==============================")
        print(f"Image : {image_name}")
        print("==============================")

        # 1. Prise screenshot / crop minimap
        minimap_bgr = get_minimap_image_from_file(image_path)

        # 2. Inférence heatmap
        blue_heatmap, red_heatmap = run_heatmap_inference(
            heatmap_model,
            minimap_bgr
        )

        # 3. Interprétation heatmap en liste d’icônes
        detections = get_icon_detections(
            blue_heatmap,
            red_heatmap
        )

        # 4. Inférence modèles champions + matrice proba
        probability_matrix = build_probability_matrix(
            minimap_bgr,
            detections,
            icon_models
        )

        # 5. Affichage matrice de probabilité
        print_probability_matrix(probability_matrix)

        # 6. Détermination algorithmique finale
        assigned_champions = assign_champions_from_probability_matrix(
            probability_matrix
        )

        # 7. Overlay final
        result = draw_final_overlay(
            minimap_bgr,
            assigned_champions,
            image_name,
            index,
            total
        )

        h, w = result.shape[:2]

        result_large = cv2.resize(
            result,
            (int(w * DISPLAY_SCALE), int(h * DISPLAY_SCALE)),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.imshow(WINDOW_NAME, result_large)

        key = cv2.waitKey(0)

        if key == ord("q") or key == 27:
            break

        elif key in [83, 2555904]:
            index = (index + 1) % total

        elif key in [81, 2424832]:
            index = (index - 1) % total

        else:
            index = (index + 1) % total

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
