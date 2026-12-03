"""Export SlowFast's features and classification heads for tinygrad CUDA."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np


class OnnxCudaEPIC:
    def __init__(self, path: str):
        from tinygrad import Device, Tensor, TinyJit
        from tinygrad.nn.onnx import OnnxRunner

        if Device.DEFAULT != "CUDA":
            raise RuntimeError("The ONNX GPU runtime requires tinygrad to select CUDA as its default device.")
        runner = OnnxRunner(path)

        def forward(frames):
            values = runner({"frames": frames})
            if "features" not in values:
                raise RuntimeError("The SlowFast ONNX export needs its feature output. Re-export it with prism.onnx_cuda.")
            features, verbs, nouns = (values[key] for key in ("features", "verbs", "nouns"))
            features.realize(verbs, nouns)
            return features, verbs, nouns

        self.tensor = Tensor
        self.jit = TinyJit(forward)
        self.shape = None

    def analyze_clip(self, frames):
        clip = np.asarray(frames).transpose(3, 0, 1, 2)[None].astype(np.float32)
        clip /= 255
        clip -= 0.45
        clip /= 0.225
        if clip.shape != self.shape:
            self.jit.reset()
            self.shape = clip.shape
        outputs = self.jit(self.tensor(clip, device="CUDA").realize())
        return tuple(output.numpy()[0] for output in outputs)


_cuda_model = None


def _open_cuda(path):
    global _cuda_model
    _cuda_model = OnnxCudaEPIC(path)


def _infer_cuda(frames):
    return _cuda_model.analyze_clip(frames)


def _prepare_cuda(frames):
    if frames is None:
        # Start the process and load the model before the input size is known.
        return
    # tinygrad executes once and records the graph on the second call.
    _infer_cuda(frames)
    _infer_cuda(frames)


class LiveCudaEPIC:
    """Keep the live stream on CPU while CUDA prepares kernels for the current frame size."""

    def __init__(self, path, cpu_model):
        self.cpu = cpu_model
        self.device = "cpu"
        self.executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"),
                                            initializer=_open_cuda, initargs=(path,))
        self.shape = None
        self.warmup = self.executor.submit(_prepare_cuda, None)

    def analyze_clip(self, frames):
        import cv2

        shape = frames[0].shape
        if self.warmup.done():
            self.warmup.result()
            if self.shape == shape:
                self.device = "cuda"
                return self.executor.submit(_infer_cuda, np.asarray(frames)).result()
            self.shape = shape
            self.warmup = self.executor.submit(_prepare_cuda, np.asarray(frames))

        self.device = "cpu"
        h, w = shape[:2]
        scale = min(1, 128 / min(h, w))
        if scale < 1:
            size = (round(w * scale / 2) * 2, round(h * scale / 2) * 2)
            frames = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames]
        return self.cpu.analyze_clip(frames)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def export(path: Path) -> None:
    import torch
    from torch import nn

    from . import config as C
    from .epic_features import CLIP_LEN, SlowFastEPIC
    from .join_weights import join_weights

    class Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = SlowFastEPIC(device="cpu").m

        def forward(self, frames):
            return SlowFastEPIC._forward(self, frames)

    join_weights(only=C.SLOWFAST_WEIGHTS)
    torch.set_num_threads(4)
    example = torch.zeros(1, 3, CLIP_LEN, 160, 284)
    with torch.inference_mode():
        torch.onnx.export(Heads().eval(), (example,), path, opset_version=17, dynamo=False,
                          input_names=["frames"], output_names=["features", "verbs", "nouns"],
                          dynamic_axes={"frames": {3: "height", 4: "width"}})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
