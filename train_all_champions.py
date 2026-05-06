import subprocess

champions = [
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

for champion in champions:
    print(f"\n==============================")
    print(f"GENERATE DATASET : {champion}")
    print(f"==============================")
    subprocess.run(["python", "generate_dataset.py", champion], check=True)

    print(f"\n==============================")
    print(f"TRAIN MODEL : {champion}")
    print(f"==============================")
    subprocess.run(["python", "train_icon_model.py", champion], check=True)

print("\nTous les modèles ont été entraînés.")