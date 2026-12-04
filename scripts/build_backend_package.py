import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs/model"
DEPLOY_DIR = ROOT / "deploy"
PACKAGE_DIR = ROOT / "outputs/backend_package"

EXCLUDED_MODULES = {"tracking.py"}


def copy_source():
    target = PACKAGE_DIR / "matcha_ai"

    shutil.copytree(
        ROOT / "src/matcha_ai",
        target,
        ignore=shutil.ignore_patterns("__pycache__", *EXCLUDED_MODULES),
    )


def main():
    model_file = MODEL_DIR / "matcha_model.joblib"

    if not model_file.exists():
        raise FileNotFoundError("Run notebooks/07_final_model.ipynb first")

    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)

    PACKAGE_DIR.mkdir(parents=True)

    shutil.copy2(model_file, PACKAGE_DIR / "matcha_model.joblib")
    shutil.copy2(MODEL_DIR / "model_metadata.json", PACKAGE_DIR / "model_metadata.json")

    for name in ["predict.py", "requirements.txt", "example_input.json", "README.md"]:
        shutil.copy2(DEPLOY_DIR / name, PACKAGE_DIR / name)

    copy_source()

    output = subprocess.run(
        [sys.executable, str(PACKAGE_DIR / "predict.py"), str(PACKAGE_DIR / "example_input.json")],
        check=True,
        capture_output=True,
        text=True,
        cwd=PACKAGE_DIR.parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    ).stdout

    json.loads(output)
    (PACKAGE_DIR / "example_output.json").write_text(output, encoding="utf-8")

    archive = shutil.make_archive(str(PACKAGE_DIR), "zip", PACKAGE_DIR)

    print("Package:", PACKAGE_DIR)
    print("Archive:", archive)


if __name__ == "__main__":
    main()
