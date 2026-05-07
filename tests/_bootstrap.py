from pathlib import Path
import sys


def bootstrap_project():
    root_dir = Path(__file__).resolve().parents[1]
    src_dir = root_dir / "src"

    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    return root_dir

