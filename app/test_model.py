import argparse
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model import predict, generate_gradcam_overlay


def load_image(image_path: str | None) -> Image.Image:
    if image_path:
        try:
            return Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            print(f"Image not found at {image_path}; using a generated placeholder image instead.")
    return Image.new("RGB", (224, 224), color=(255, 255, 255))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simple defect prediction test.")
    parser.add_argument("image_path", nargs="?", default=None, help="Optional path to an input image")
    parser.add_argument("--output", default="test_overlay.png", help="Path to save the Grad-CAM overlay")
    args = parser.parse_args()

    img = load_image(args.image_path)

    # 1. prediction
    print(predict(img))

    # 2. grad-cam overlay -> save to disk so you can eyeball it
    png_bytes = generate_gradcam_overlay(img)
    with open(args.output, "wb") as f:
        f.write(png_bytes)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()