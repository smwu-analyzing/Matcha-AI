import argparse
import json
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from matcha_ai.inference import load_model, predict_end_times  # noqa: E402

DEFAULT_MODEL = PACKAGE_DIR / "matcha_model.joblib"


def predict(payload, model=None):
    model = model or load_model(DEFAULT_MODEL)
    return predict_end_times(model, payload["concerts"], payload.get("history"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = predict(payload, load_model(args.model))

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
