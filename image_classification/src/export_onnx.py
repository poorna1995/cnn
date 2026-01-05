# src/export_onnx.py
"""
Export the trained PyTorch model (best.pth or final.pth) to ONNX.
Uses torch.onnx.export. See PyTorch and ONNX docs for compatibility options.
Reference: PyTorch ONNX export docs.
"""
import torch
import argparse
from src.model import build_model
from src.utils import load_checkpoint, make_logger
import os

def export_to_onnx(checkpoint_path, onnx_path, device='cpu', opset_version=13, dynamic_axes=True, input_size=(1,3,32,32)):
    logger = make_logger("export")
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = load_checkpoint(checkpoint_path, device=device)
    model = build_model(num_classes=len(ckpt.get('classes', list(range(10)))), pretrained=False, device=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    dummy_input = torch.randn(*input_size, device=device)
    input_names = ["input"]
    output_names = ["output"]

    dyn_axes = {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} if dynamic_axes else None

    # use torch.onnx.export (recommended settings; check docs for torch 2.x new exporter)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dyn_axes
    )
    logger.info(f"Saved ONNX model to {onnx_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--onnx-path", default="./checkpoints/model.onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.onnx_path), exist_ok=True)
    export_to_onnx(args.checkpoint_path, args.onnx_path, device=args.device, opset_version=args.opset)
