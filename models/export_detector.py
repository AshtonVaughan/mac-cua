#!/usr/bin/env python3
"""Export OmniParser v2.0 icon detector (YOLOv8 head) -> OmniParserDetector.mlpackage.

Produces a multi-function model with detect_640 and detect_1280 entry points.
Each takes `image` [1,3,S,S] float16 and emits `predictions` [1,5,1,A]:
  channel 0 = class logit (daemon applies sigmoid)
  channels 1-4 = DFL-decoded ltrb distances in grid units (daemon multiplies by stride)

Usage: python3 export_detector.py [--out-dir DIR]
Requires: torch, ultralytics, coremltools, huggingface_hub, numpy.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    out_dir = args.out_dir

    pt_path = hf_hub_download(
        "microsoft/OmniParser-v2.0", "icon_detect/model.pt"
    )
    det = YOLO(pt_path).model  # DetectionModel
    seq = det.model            # ModuleList
    head = seq[-1]

    class DetExport(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seq = seq
            self.head = head

        def forward(self, x):  # noqa: ANN001
            outs: dict[int, torch.Tensor] = {}
            cur = x
            for i, mod in enumerate(self.seq):
                if i == len(self.seq) - 1:
                    break
                f = mod.f
                if f == -1:
                    inp = cur
                elif isinstance(f, int):
                    inp = outs[f]
                else:
                    inp = [cur if j == -1 else outs[j] for j in f]
                cur = mod(inp)
                outs[i] = cur
            h = self.head
            feats = [cur if j == -1 else outs[j] for j in h.f]
            bs = feats[0].shape[0]
            boxes = torch.cat(
                [h.cv2[i](feats[i]).view(bs, 4 * h.reg_max, -1) for i in range(h.nl)], dim=-1
            )
            scores = torch.cat(
                [h.cv3[i](feats[i]).view(bs, h.nc, -1) for i in range(h.nl)], dim=-1
            )
            ltrb = h.dfl(boxes)                 # [B,4,A] grid-unit distances
            out = torch.cat([scores, ltrb], dim=1)  # [B,5,A]
            return out.unsqueeze(2)             # [B,5,1,A]

    ex = DetExport().eval()
    tmp = tempfile.mkdtemp(prefix="mac-cua-det-")
    paths = {}
    for size in (640, 1280):
        x = torch.zeros(1, 3, size, size)
        with torch.no_grad():
            ep = torch.export.export(ex, (x,)).run_decompositions({})
        ml = ct.convert(
            ep,
            convert_to="mlprogram",
            inputs=[ct.TensorType(name="image", shape=(1, 3, size, size), dtype=np.float16)],
            outputs=[ct.TensorType(name="predictions", dtype=np.float16)],
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
        )
        p = os.path.join(tmp, f"det{size}.mlpackage")
        ml.save(p)
        paths[size] = p
        print(f"converted det{size}")

    desc = MultiFunctionDescriptor()
    desc.default_function_name = "detect_640"
    desc.add_function(paths[640], "main", "detect_640")
    desc.add_function(paths[1280], "main", "detect_1280")
    pkg = os.path.join(out_dir, "OmniParserDetector.mlpackage")
    save_multifunction(desc, pkg)
    print("saved", pkg)

    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", pkg, out_dir], check=True
    )
    print("compiled ->", os.path.join(out_dir, "OmniParserDetector.mlmodelc"))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
