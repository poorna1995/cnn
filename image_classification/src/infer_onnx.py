# # src/infer_onnx.py
# """
# ONNX Runtime inference example.
# Requires: onnxruntime
# Reference: ONNX Runtime Python docs.
# """
# import onnxruntime as ort
# import numpy as np
# from PIL import Image
# from torchvision import transforms
# import argparse

# def get_transform():
#     return transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
#                              std=[0.2470, 0.2435, 0.2616])
#     ])

# def infer(onnx_path, image_path, classes=None):
#     # create ort session
#     sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
#     input_name = sess.get_inputs()[0].name
#     # preprocess
#     img = Image.open(image_path).convert('RGB').resize((32,32))
#     t = get_transform()
#     x = t(img).unsqueeze(0).numpy().astype(np.float32)
#     outputs = sess.run(None, {input_name: x})
#     probs = outputs[0]
#     pred = probs.argmax(axis=1)[0]
#     label = classes[pred] if classes else str(pred)
#     return label, probs

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--onnx-path", required=True)
#     parser.add_argument("--image-path", required=True)
#     parser.add_argument("--classes", default=None, help="Optional comma-separated class names")
#     args = parser.parse_args()
#     classes = args.classes.split(",") if args.classes else None
#     label, probs = infer(args.onnx_path, args.image_path, classes)
#     print("Predicted:", label)



# src/infer_onnx.py
"""
ONNX Runtime batch inference script.

- Runs inference on all images in a directory
- Saves predictions to JSON
- Supports optional class names
"""

import os
import json
import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
from typing import List, Dict


SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        )
    ])


def load_image(image_path: str) -> np.ndarray:
    """Load and preprocess a single image."""
    img = Image.open(image_path).convert("RGB").resize((32, 32))
    transform = get_transform()
    tensor = transform(img).unsqueeze(0)  # [1, 3, 32, 32]
    return tensor.numpy().astype(np.float32)


def run_inference(
    session: ort.InferenceSession,
    image_array: np.ndarray
) -> np.ndarray:
    """Run ONNX inference."""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: image_array})
    return outputs[0]


def infer_folder(
    onnx_path: str,
    image_dir: str,
    classes: List[str] = None
) -> Dict[str, Dict]:
    """Run inference on all images in a directory."""
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )

    results = {}

    for file_name in sorted(os.listdir(image_dir)):
        if not file_name.lower().endswith(SUPPORTED_EXTENSIONS):
            continue

        image_path = os.path.join(image_dir, file_name)
        image_array = load_image(image_path)
        logits = run_inference(session, image_array)

        pred_idx = int(np.argmax(logits, axis=1)[0])
        confidence = float(np.max(logits))

        label = classes[pred_idx] if classes else str(pred_idx)

        results[file_name] = {
            "predicted_class": label,
            "class_index": pred_idx,
            "confidence": confidence
        }

    return results


def save_json(data: Dict, output_path: str):
    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ONNX batch inference")
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--image-dir", required=True, help="Folder containing test images")
    parser.add_argument("--output-json", default="predictions.json")
    parser.add_argument(
        "--classes",
        default=None,
        help="Comma-separated class names (optional)"
    )
    args = parser.parse_args()

    classes = args.classes.split(",") if args.classes else None

    predictions = infer_folder(
        onnx_path=args.onnx_path,
        image_dir=args.image_dir,
        classes=classes
    )

    save_json(predictions, args.output_json)

    print(f"Inference complete. Results saved to: {args.output_json}")
