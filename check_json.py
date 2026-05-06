import os
import json

LABELS_DIR = "training_labels"

bad_files = []
empty_files = []

for filename in os.listdir(LABELS_DIR):
    if not filename.lower().endswith(".json"):
        continue

    path = os.path.join(LABELS_DIR, filename)

    if os.path.getsize(path) == 0:
        empty_files.append(filename)
        continue

    try:
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)
    except Exception as e:
        bad_files.append((filename, str(e)))

print("Fichiers JSON vides :")
for f in empty_files:
    print("-", f)

print("\nFichiers JSON invalides :")
for f, err in bad_files:
    print("-", f, "=>", err)

print("\nRésumé :")
print("Vides :", len(empty_files))
print("Invalides :", len(bad_files))