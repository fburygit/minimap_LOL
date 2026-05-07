import os
import cv2
import torch
import numpy as np

from _bootstrap import bootstrap_project

bootstrap_project()

from minimap_ml.paths import HEATMAP_MODEL_PATH, TRAINING_IMAGES_DIR
from minimap_ml.small_map_net import SmallMapNet


# =========================
# CONFIGURATION
# =========================

IMAGES_DIR = TRAINING_IMAGES_DIR
MODEL_PATH = HEATMAP_MODEL_PATH

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.05

WINDOW_NAME = "Detections SmallMapNet"
DISPLAY_SCALE = 2.5  # augmente ou diminue la taille d'affichage


def preprocess_image(image_path):
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise ValueError(f"Image introuvable ou non lisible : {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_norm = image_rgb.astype(np.float32) / 255.0

    image_tensor = np.transpose(image_norm, (2, 0, 1))
    image_tensor = torch.tensor(image_tensor, dtype=torch.float32)
    image_tensor = image_tensor.unsqueeze(0)

    return image_bgr, image_tensor


def extract_detections(heatmap, threshold=0.02):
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
        x, y, w, h = cv2.boundingRect(contour)

        cx = x + w // 2
        cy = y + h // 2

        detections.append({
            "x": int(cx),
            "y": int(cy),
            "bbox": [int(x), int(y), int(w), int(h)]
        })

    return detections


def draw_detections(image_bgr, blue_detections, red_detections, image_name, index, total):
    output = image_bgr.copy()

    for det in blue_detections:
        x, y = det["x"], det["y"]

        cv2.circle(output, (x, y), 6, (255, 0, 0), 2)
        cv2.putText(
            output,
            f"blue ({x},{y})",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1,
            cv2.LINE_AA
        )

    for det in red_detections:
        x, y = det["x"], det["y"]

        cv2.circle(output, (x, y), 6, (0, 0, 255), 2)
        cv2.putText(
            output,
            f"red ({x},{y})",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        output,
        f"{index + 1}/{total} - {image_name}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return output


def run_inference(model, image_path, image_name, index, total):
    image_bgr, image_tensor = preprocess_image(image_path)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        output = model(image_tensor)

    heatmaps = output.squeeze(0).cpu().numpy()

    blue_heatmap = heatmaps[0]
    red_heatmap = heatmaps[1]

    blue_detections = extract_detections(blue_heatmap, THRESHOLD)
    red_detections = extract_detections(red_heatmap, THRESHOLD)

    print(f"\nImage : {image_name}")
    print("Détections blue :", blue_detections)
    print("Détections red :", red_detections)

    result = draw_detections(
        image_bgr,
        blue_detections,
        red_detections,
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

    return result_large


def main():
    print(f"Device utilisé : {DEVICE}")

    image_files = sorted([
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".bmp", ".png", ".jpg", ".jpeg"))
    ])

    if not image_files:
        raise ValueError(f"Aucune image trouvée dans {IMAGES_DIR}")

    model = SmallMapNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    index = 0
    total = len(image_files)

    while True:
        image_name = image_files[index]
        image_path = os.path.join(IMAGES_DIR, image_name)

        result = run_inference(model, image_path, image_name, index, total)

        cv2.imshow(WINDOW_NAME, result)

        key = cv2.waitKey(0)

        # Quitter avec Échap ou q
        if key == 27 or key == ord("q"):
            break

        # Flèche droite
        elif key in [83, 2555904]:
            index = (index + 1) % total

        # Flèche gauche
        elif key in [81, 2424832]:
            index = (index - 1) % total

        # Sinon : passer à l'image suivante avec n'importe quelle autre touche
        else:
            index = (index + 1) % total

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
