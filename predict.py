import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from app.main import AgriVisionEngine


def main():
    parser = argparse.ArgumentParser(
        description="Run Open-Set Banana Leaf Disease Recognition (ResNet50 + OpenMax + Grad-CAM)"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to a banana leaf image (.png, .jpg, .jpeg)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="OpenMax",
        choices=["OpenMax", "Prototype", "Mahalanobis", "Energy", "MSP"],
        help="Open-set recognition method (default: OpenMax)",
    )
    parser.add_argument(
        "--save-gradcam",
        type=str,
        default="",
        help="Optional output path to save the Grad-CAM overlay PNG",
    )
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    engine = AgriVisionEngine()
    engine.load()

    with Image.open(img_path) as img:
        res = engine.predict(img, osr_method=args.method, source_label=img_path.name)

    if args.save_gradcam:
        b64_data = res["gradcam_overlay_b64"].split(",", 1)[1]
        out_path = Path(args.save_gradcam)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(base64.b64decode(b64_data))) as cam_im:
            cam_im.save(out_path)
        print(f"Saved Grad-CAM overlay to: {out_path}")

    printable = {
        k: v
        for k, v in res.items()
        if k not in {"original_image_b64", "gradcam_overlay_b64"}
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
