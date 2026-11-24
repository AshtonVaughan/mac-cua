#!/usr/bin/env python3
"""Export google/siglip2-base-patch16-256 vision tower -> SigLIP2Image.mlpackage.

Input  `pixel_values` [1,3,256,256] float32, normalized to [-1,1] by the daemon.
Output `image_embeds` [768] float16 (SigLIP2 pooler_output of the vision model).

Usage: python3 export_siglip.py [--out-dir DIR]
Requires: torch, transformers, coremltools, huggingface_hub, numpy.
"""
from __future__ import annotations

import argparse
import os
import subprocess

import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
from transformers import AutoModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    out_dir = args.out_dir

    m = AutoModel.from_pretrained("google/siglip2-base-patch16-256", dtype=torch.float32)
    v = m.vision_model.eval()

    class W(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.v = v

        def forward(self, pixel_values):  # noqa: ANN001
            return self.v(pixel_values=pixel_values).pooler_output

    w = W().eval()
    pv = torch.zeros(1, 3, 256, 256)
    with torch.no_grad():
        ep = torch.export.export(w, (pv,)).run_decompositions({})

    mlmodel = ct.convert(
        ep,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="pixel_values", shape=(1, 3, 256, 256), dtype=np.float32)],
        outputs=[ct.TensorType(name="image_embeds", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
    )
    mlmodel.author = "mac-cua"
    pkg = os.path.join(out_dir, "SigLIP2Image.mlpackage")
    mlmodel.save(pkg)
    print("saved", pkg)

    subprocess.run(["xcrun", "coremlcompiler", "compile", pkg, out_dir], check=True)
    print("compiled ->", os.path.join(out_dir, "SigLIP2Image.mlmodelc"))


if __name__ == "__main__":
    main()
