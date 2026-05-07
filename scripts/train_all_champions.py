import subprocess
import sys

from _bootstrap import bootstrap_project


ROOT_DIR = bootstrap_project()

CHAMPIONS = [
    "garen",
    "yone",
    "lux",
    "caitlyn",
    "senna",
    "sion",
    "twitch",
    "aurelionsol",
    "kindred",
]


def main():
    for champion in CHAMPIONS:
        print("\n==============================")
        print(f"GENERATE DATASET : {champion}")
        print("==============================")
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "generate_dataset.py"), champion],
            check=True,
        )

        print("\n==============================")
        print(f"TRAIN MODEL : {champion}")
        print("==============================")
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "train_icon_model.py"), champion],
            check=True,
        )

    print("\nTous les modeles ont ete entraines.")


if __name__ == "__main__":
    main()
