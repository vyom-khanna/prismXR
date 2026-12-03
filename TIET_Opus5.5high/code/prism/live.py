"""Run the bundled EPIC SlowFast classifier on a webcam or a real-time file replay."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
from threading import Thread
import time

from . import config as C
from .join_weights import join_weights


def predict(model, actions, frames, sample, epoch):
    start = time.perf_counter()
    outputs = model.analyze_clip(frames)
    result = actions.update(outputs, frames, sample, epoch, model.device)
    result["inference_device"] = model.device
    result["inference_ms"] = round(1000 * (time.perf_counter() - start), 1)
    return result


def display_labels(result):
    if not result["verbs"]:
        return ["No clear action" if result["state"] == "idle" else "Motion detected, action unclear"]
    verb = result["verbs"][0]
    noun = next(iter(result["nouns"]), None)
    return [f"Verb: {verb['label']} ({verb['score']:.0%})",
            f"Noun: {noun['label']} ({noun['score']:.0%})" if noun else "Object unclear"]


def show(frame, result, waiting="Waiting for the first prediction"):
    import cv2

    preview = frame.copy()
    lines = waiting.splitlines()
    if result:
        lines = display_labels(result)
        lines.append(f"Window end: {result['window_end_s']:.2f}s | inference: {result['inference_ms']:.0f} ms")
    for i, line in enumerate(lines):
        point = (12, 26 + 24 * i)
        cv2.putText(preview, line, point, cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, line, point, cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("PrismXR | Q or Esc to quit", preview)
    return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)


def run(args):
    import cv2
    import numpy as np
    import torch

    from .epic_features import CLIP_LEN, FPS, STRIDE, SlowFastEPIC
    from .live_actions import LiveActions

    def emit(event):
        if args.json:
            print(json.dumps(event), flush=True)
        elif event["type"] == "prediction":
            details = " | ".join(display_labels(event))
            print(f"{event['window_end_s']:6.2f}s | {details} | density {event['action_density']:.2f} | "
                  f"{event['inference_ms']:.0f} ms {event['inference_device']} inference | "
                  f"{event['latency_ms']:.0f} ms latency", flush=True)
        else:
            print(json.dumps(event, indent=2), flush=True)

    device = args.device
    if device == "auto":
        device = "cuda" if args.cuda_onnx or torch.cuda.is_available() else "cpu"
    onnx_path = args.cuda_onnx if device == "cuda" else None
    if device == "cuda" and not onnx_path and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch installation and GPU driver, or use --device cpu.")
    short_side = args.short_side or (256 if device == "cuda" else 160)
    available_threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    torch.set_num_threads(min(2 if onnx_path else 4, available_threads))
    cv2.setNumThreads(1)

    source = args.listen or args.video or (args.camera if args.camera is not None else 0)
    camera = isinstance(source, int)
    # Initialize weights before opening the camera so setup cannot buffer camera frames.
    join_weights(only=C.SLOWFAST_WEIGHTS)
    if onnx_path:
        from .onnx_cuda import LiveCudaEPIC

        model = LiveCudaEPIC(onnx_path, SlowFastEPIC(device="cpu"))
    else:
        model = SlowFastEPIC(device=device)
    with open(C.CLASSES_JSON, encoding="utf-8") as f:
        actions = LiveActions(json.load(f), args.top_k)

    phone = cap = None
    try:
        if args.listen:
            from .lan import PhoneCamera

            phone = PhoneCamera(args.listen, args.port)
        else:
            cap = cv2.VideoCapture(source)
        if phone is not None and args.open_android:
            from .android import open_app

            Thread(target=open_app, args=(args.open_android, phone.pairing_url), daemon=True).start()
        if cap is not None and not cap.isOpened():
            raise RuntimeError(f"Could not open {'camera' if camera else 'video'} {source!r}")
        if camera:
            if sys.platform.startswith("linux"):
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
            cap.set(cv2.CAP_PROP_FPS, FPS)
        source_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else FPS
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = FPS
        runtime = "tinygrad ONNX" if onnx_path else "PyTorch"
        print(f"[prism live] {source!r} | {device} ({runtime}) | short side {short_side}px | "
              f"{CLIP_LEN} frames at {FPS} Hz, stride {STRIDE}", file=sys.stderr, flush=True)

        history = deque(maxlen=CLIP_LEN)
        inference_ms = deque(maxlen=2048)
        latency_ms = deque(maxlen=2048)
        captured = predictions = confirmed = skipped = next_sample = stream_epoch = 0
        first_prediction_s = None
        origin = previous_time = initial_pts = previous_frame = future = result = None
        connection = pending_connection = None
        if phone is not None and not args.no_preview:
            waiting_frame = np.zeros((360, 640, 3), np.uint8)
            frame = waiting_frame

        def publish():
            nonlocal future, result, predictions, confirmed, first_prediction_s
            prediction = future.result()
            future = None
            if pending_connection is not connection or pending_epoch != stream_epoch:
                return
            result = prediction
            now = time.perf_counter() - origin
            end = (pending_sample - 1) / FPS
            result.update(type="prediction", window_end_s=round(end, 4), published_s=round(now, 4),
                          latency_ms=round(1000 * (now - end), 1))
            if first_prediction_s is None:
                first_prediction_s = now
            predictions += 1
            confirmed += result["state"] == "action"
            inference_ms.append(result["inference_ms"])
            latency_ms.append(result["latency_ms"])
            emit(result)
            if phone is not None:
                phone.send_prediction(connection, result)

        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                while True:
                    if future is not None and future.done():
                        publish()
                    if args.seconds and origin is not None and time.perf_counter() - origin >= args.seconds:
                        break
                    if phone is not None:
                        packet = phone.read()
                        if packet is None:
                            if connection is not None and not phone.connected(connection):
                                connection = result = None
                                if not args.no_preview:
                                    frame = waiting_frame
                            waiting = "Waiting for the first prediction"
                            if connection is None:
                                waiting = f"Waiting for phone camera\n{phone.pairing_url}"
                            if not args.no_preview and not show(frame, result, waiting):
                                break
                            continue
                        sender, frame = packet
                        if sender is not connection:
                            connection = sender
                            stream_epoch += 1
                            history.clear()
                            next_sample = math.ceil((time.perf_counter() - origin) * FPS) if origin is not None else 0
                            previous_frame = result = None
                    else:
                        ok, frame = cap.read()
                        if not ok:
                            if camera or not captured:
                                raise RuntimeError(f"Could not read a frame from {source!r}")
                            break
                    if origin is None:
                        origin = time.perf_counter()
                    if camera or phone is not None:
                        timestamp = time.perf_counter() - origin if captured else 0.0
                    else:
                        pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if initial_pts is None:
                            initial_pts = pts if math.isfinite(pts) else 0.0
                        timestamp = pts - initial_pts
                        if not math.isfinite(timestamp) or (captured and timestamp <= previous_time):
                            timestamp = previous_time + 1 / source_fps if captured else 0.0
                        if args.seconds and timestamp >= args.seconds:
                            break
                        time.sleep(max(0, origin + timestamp - time.perf_counter()))

                    h, w = frame.shape[:2]
                    scale = short_side / min(h, w)
                    size = (round(w * scale / 2) * 2, round(h * scale / 2) * 2)
                    small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
                    if (previous_time is not None and timestamp - previous_time > CLIP_LEN / FPS
                            or previous_frame is not None and previous_frame.shape != small.shape):
                        history.clear()
                        next_sample = math.ceil(timestamp * FPS)
                        stream_epoch += 1
                        result = None
                    # Resample to the model clock using the latest frame at or before each sample.
                    while next_sample / FPS <= timestamp + 1e-6:
                        at_current_frame = next_sample / FPS >= timestamp - 1e-6
                        history.append(small if at_current_frame or previous_frame is None else previous_frame)
                        next_sample += 1
                        if len(history) == CLIP_LEN and (next_sample - CLIP_LEN) % STRIDE == 0:
                            if future is not None and future.done():
                                publish()
                            if future is None:
                                pending_sample = next_sample
                                pending_connection = connection
                                pending_epoch = stream_epoch
                                future = worker.submit(predict, model, actions, tuple(history), pending_sample, pending_epoch)
                            else:
                                skipped += 1
                    previous_frame, previous_time = small, timestamp
                    captured += 1
                    if not args.no_preview and not show(frame, result):
                        break
                if future is not None:
                    publish()
        except KeyboardInterrupt:
            if future is not None:
                publish()

        if not predictions:
            if phone is not None:
                return
            raise RuntimeError(f"No predictions. A full {CLIP_LEN / FPS:.2f}s window is required.")
        elapsed = time.perf_counter() - origin
        summary = {"type": "summary", "device": device, "short_side": short_side,
                   "capture_frames": captured, "source_span_s": round(previous_time, 3),
                   "capture_fps": round((captured - 1) / previous_time, 2),
                   "elapsed_s": round(elapsed, 3), "predictions": predictions, "skipped_windows": skipped,
                   "confirmed_updates": confirmed, "updates_per_s": round(predictions / elapsed, 2),
                   "first_prediction_s": round(first_prediction_s, 3)}
        summary["runtime"] = runtime
        if device == "cuda" and not onnx_path:
            summary["gpu"] = torch.cuda.get_device_name()
            summary["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        for label, values in (("inference", inference_ms), ("latency", latency_ms)):
            median, p95 = np.percentile(values, [50, 95])
            summary[f"{label}_p50_ms"] = round(float(median), 1)
            summary[f"{label}_p95_ms"] = round(float(p95), 1)
        emit(summary)
    finally:
        if phone is not None:
            phone.close()
        elif cap is not None:
            cap.release()
        if onnx_path:
            model.close()
        if not args.no_preview:
            cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="Webcam index (default: 0)")
    source.add_argument("--video", help="Local video to replay at its original speed")
    source.add_argument("--listen", metavar="IP", help="Listen for an Android phone on this local address")
    parser.add_argument("--port", type=int, default=8765, help="Android connection port (0 for a free port, default: 8765)")
    parser.add_argument("--open-android", metavar="APK", help="Install and open the app on one authorized ADB device")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cuda-onnx", default=os.environ.get("PRISM_CUDA_ONNX"), metavar="MODEL",
                        help="Use an exported SlowFast ONNX model with tinygrad CUDA")
    parser.add_argument("--short-side", type=int, help="Inference image short side (default: 256 CUDA, 160 CPU)")
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds of input")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 11), metavar="1-10")
    parser.add_argument("--no-preview", action="store_true", help="Run without a window")
    parser.add_argument("--json", action="store_true", help="Emit newline-delimited JSON on stdout")
    args = parser.parse_args(argv)
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative")
    if args.short_side is not None and (args.short_side < 32 or args.short_side % 2):
        parser.error("--short-side must be an even integer of at least 32")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.open_android and not args.listen:
        parser.error("--open-android requires --listen")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be a positive finite number")
    try:
        run(args)
    except (ImportError, OSError, RuntimeError) as exc:
        parser.exit(1, f"prism live: {exc}\n")


if __name__ == "__main__":
    main()
