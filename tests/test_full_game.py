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

WINDOW_NAME = "Full Game Detection"


# =========================
# PREPROCESS
# =========================

def preprocess_minimap(image_path):
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise ValueError(f"Image introuvable : {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0

    tensor = np.transpose(image_norm, (2, 0, 1))
    tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0)

    return image_bgr, tensor


def preprocess_crop(crop_bgr):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_norm = crop_rgb.astype(np.float32) / 255.0

    tensor = np.transpose(crop_norm, (2, 0, 1))
    tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0)

    return tensor


# =========================
# HEATMAP DETECTIONS
# =========================

def extract_detections(heatmap, threshold=0.10, min_area=8, max_area=700):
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
            "score": score,
            "bbox": [int(x), int(y), int(w), int(h)]
        })

    return sorted(detections, key=lambda d: d["score"], reverse=True)


# =========================
# CROPS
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
# MODELS
# =========================

def load_heatmap_model():
    model = SmallMapNet().to(DEVICE)
    model.load_state_dict(torch.load(HEATMAP_MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def load_icon_models():
    models = {}

    for champion in CHAMPIONS:
        path = champion_model_path(champion)

        if not os.path.exists(path):
            print(f"⚠️ Modèle introuvable : {path}")
            continue

        model = SmallIconCNN(input_size=48).to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.eval()

        models[champion] = model

    if not models:
        raise ValueError("Aucun modèle champion chargé.")

    return models


def classify_crop(crop_bgr, icon_models):
    crop_tensor = preprocess_crop(crop_bgr).to(DEVICE)

    scores = {}

    with torch.no_grad():
        for champion, model in icon_models.items():
            output = model(crop_tensor)
            scores[champion] = float(output.item())

    best_champion = max(scores, key=scores.get)
    best_score = scores[best_champion]

    return best_champion, best_score, scores


# =========================
# DRAW HELPERS
# =========================

def draw_text_with_outline(img, text, pos, font_scale, color, thickness=1):
    x, y = pos

    cv2.putText(
        img, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA
    )

    cv2.putText(
        img, text, (x, y),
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


# =========================
# VISUALISATION
# =========================

def draw_results(image_bgr, detections_blue, detections_red, icon_models, image_name, index, total):
    output = image_bgr.copy()

    all_detections = []

    for det in detections_blue:
        det_copy = det.copy()
        det_copy["team"] = "blue"
        all_detections.append(det_copy)

    for det in detections_red:
        det_copy = det.copy()
        det_copy["team"] = "red"
        all_detections.append(det_copy)

    for det in all_detections:
        x, y = det["x"], det["y"]
        team = det["team"]

        crop = crop_around_point(image_bgr, x, y, CROP_SIZE)
        champion, score, _ = classify_crop(crop, icon_models)

        champion_display = champion if score >= CONFIDENCE_THRESHOLD else "unknown"

        color = (255, 80, 40) if team == "blue" else (40, 40, 255)

        # Cercle avec contour noir
        cv2.circle(output, (x, y), 8, (0, 0, 0), 3)
        cv2.circle(output, (x, y), 8, color, 2)

        label = f"{champion_display} {score * 100:.0f}%"

        # Position du label
        label_x = x + 10
        label_y = y - 10

        draw_label_box(output, label, label_x, label_y, color)

        print(
            f"{image_name} | {team} | ({x},{y}) "
            f"-> {champion_display} ({score:.3f})"
        )

    # Titre image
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
# MAIN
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

        image_bgr, image_tensor = preprocess_minimap(image_path)
        image_tensor = image_tensor.to(DEVICE)

        with torch.no_grad():
            heatmap_output = heatmap_model(image_tensor)

        heatmaps = heatmap_output.squeeze(0).cpu().numpy()

        blue_heatmap = heatmaps[0]
        red_heatmap = heatmaps[1]

        detections_blue = extract_detections(blue_heatmap, THRESHOLD)
        detections_red = extract_detections(red_heatmap, THRESHOLD)

        result = draw_results(
            image_bgr,
            detections_blue,
            detections_red,
            icon_models,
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
