# src/infer_onnx.py
"""
ONNX Runtime inference example.
Requires: onnxruntime
Reference: ONNX Runtime Python docs.
"""
import onnxruntime as ort
import numpy as np
from PIL import Image
from torchvision import transforms
import argparse

def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616])
    ])

def infer(onnx_path, image_path, classes=None):
    # create ort session
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    # preprocess
    img = Image.open(image_path).convert('RGB').resize((32,32))
    t = get_transform()
    x = t(img).unsqueeze(0).numpy().astype(np.float32)
    outputs = sess.run(None, {input_name: x})
    probs = outputs[0]
    pred = probs.argmax(axis=1)[0]
    label = classes[pred] if classes else str(pred)
    return label, probs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--classes", default=None, help="Optional comma-separated class names")
    args = parser.parse_args()
    classes = args.classes.split(",") if args.classes else None
    label, probs = infer(args.onnx_path, args.image_path, classes)
    print("Predicted:", label)
