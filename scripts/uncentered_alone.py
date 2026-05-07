import cv2
import json
import os
import numpy as np

from _bootstrap import bootstrap_project

bootstrap_project()

from minimap_ml.paths import ICON_LABELS_DIR, TRAINING_IMAGES_DIR

# --- Config ---
image_dir = TRAINING_IMAGES_DIR
output_json = ICON_LABELS_DIR / "uncentered_alone_labels.json"

square_size = 48
default_icon_size = 38
zoom_factor = 3
radius_step = 2

TARGET_COUNT = 100

# --- Load image list ---
image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith(".bmp")
])

# --- Load existing JSON if available ---
if os.path.exists(output_json):
    with open(output_json, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = []
else:
    data = []

current_count = len(data)

# --- State variables ---
drawing_square = False
drawing_icon = False
square_center = None
icon_center = None
current_icon_radius = default_icon_size
current_image_index = 0


def draw_overlay_zoomed(img_zoomed):
    preview = img_zoomed.copy()

    # Compteur visuel
    cv2.putText(
        preview,
        f"Labels: {current_count}/{TARGET_COUNT}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    if square_center is not None:
        x, y = square_center
        zx, zy = int(x * zoom_factor), int(y * zoom_factor)
        half = int(square_size * zoom_factor / 2)

        cv2.rectangle(
            preview,
            (zx - half, zy - half),
            (zx + half, zy + half),
            (255, 0, 0),
            2
        )

    if icon_center is not None and square_center is not None:
        cx, cy = icon_center

        cv2.circle(
            preview,
            (int(cx * zoom_factor), int(cy * zoom_factor)),
            int(current_icon_radius),
            (0, 0, 255),
            2
        )

    return preview


def mouse_event(event, x, y, flags, param):
    global drawing_square, drawing_icon
    global square_center, icon_center, current_icon_radius

    x_orig = int(x / zoom_factor)
    y_orig = int(y / zoom_factor)

    if event == cv2.EVENT_LBUTTONDOWN:
        if square_center is None:
            drawing_square = True
            square_center = (x_orig, y_orig)
        elif not drawing_icon:
            drawing_icon = True
            icon_center = (x_orig, y_orig)
            current_icon_radius = default_icon_size

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing_square:
            square_center = (x_orig, y_orig)
        elif drawing_icon:
            icon_center = (x_orig, y_orig)

    elif event == cv2.EVENT_MOUSEWHEEL:
        if drawing_icon:
            if flags > 0:
                current_icon_radius += radius_step
            else:
                current_icon_radius = max(3, current_icon_radius - radius_step)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing_square = False
        drawing_icon = False


# --- Main loop ---
while current_image_index < len(image_files) and current_count < TARGET_COUNT:
    img_path = os.path.join(image_dir, image_files[current_image_index])
    image = cv2.imread(img_path)

    if image is None:
        print(f"⚠️ Could not read {img_path}")
        current_image_index += 1
        continue

    image_zoomed = cv2.resize(
        image,
        (image.shape[1] * zoom_factor, image.shape[0] * zoom_factor),
        interpolation=cv2.INTER_NEAREST
    )

    print(
        f"🖼️ Image {current_image_index + 1}/{len(image_files)} "
        f"| Labels: {current_count}/{TARGET_COUNT} "
        f"| Restant: {TARGET_COUNT - current_count}"
    )

    square_center = None
    icon_center = None
    current_icon_radius = default_icon_size

    cv2.namedWindow("Label", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Label", image_zoomed.shape[1], image_zoomed.shape[0])
    cv2.setMouseCallback("Label", mouse_event)

    while True:
        overlay = draw_overlay_zoomed(image_zoomed)
        cv2.imshow("Label", overlay)

        key = cv2.waitKey(20) & 0xFF

        # ESPACE → sauvegarder + passer à l'image suivante
        if key == 32:
            if square_center and icon_center:
                sx, sy = square_center
                ix, iy = icon_center

                rel_x = ix - (sx - square_size // 2)
                rel_y = iy - (sy - square_size // 2)

                # Vérifier que ce n'est PAS centré
                center = square_size // 2
                tolerance = 5

                if abs(rel_x - center) < tolerance and abs(rel_y - center) < tolerance:
                    print("⚠️ Trop centré, choisis une position plus décalée.")
                    continue

                entry = {
                    "image": img_path.replace("\\", "/"),
                    "x": int(sx - square_size // 2),
                    "y": int(sy - square_size // 2),
                    "icon_x": int(rel_x),
                    "icon_y": int(rel_y),
                    "radius": int(current_icon_radius)
                }

                data.append(entry)
                current_count += 1

                with open(output_json, "w") as f:
                    json.dump(data, f, indent=4)

                print(f"✅ Label ajouté : {current_count}/{TARGET_COUNT}")
                print(entry)

                current_image_index += 1
                cv2.destroyWindow("Label")
                break

            else:
                print("⚠️ Tu dois placer le carré et le cercle avant de sauvegarder.")

        # ESC → passer sans sauvegarder
        elif key == 27:
            current_image_index += 1
            cv2.destroyWindow("Label")
            break

cv2.destroyAllWindows()

if current_count >= TARGET_COUNT:
    print(f"🎯 Objectif atteint : {current_count}/{TARGET_COUNT} labels créés.")
else:
    print(f"Fin des images. Labels créés : {current_count}/{TARGET_COUNT}")
