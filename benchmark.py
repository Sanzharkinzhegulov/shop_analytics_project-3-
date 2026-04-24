"""
Этап 2: Сравнение скорости инференса
PyTorch (.pt) vs ONNX (.onnx)
Запуск: python benchmark.py --model yolov8n.pt --image test.jpg
"""

import time
import argparse
import cv2
import os
from ultralytics import YOLO


def measure_inference(model_path: str, frame, runs: int = 50, device: str = "cpu") -> float:
    model = YOLO(model_path)
    model.to(device)

    # Прогрев
    for _ in range(5):
        model(frame, verbose=False)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(frame, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)

    avg = sum(times) / len(times)
    mn  = min(times)
    mx  = max(times)
    print(f"  {os.path.basename(model_path):<25} avg={avg:6.1f} ms  min={mn:6.1f} ms  max={mx:6.1f} ms")
    return avg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default="yolov8n.pt")
    p.add_argument("--image",  default=None, help="Путь к тестовому изображению (иначе создаётся случайный кадр)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--runs",   type=int, default=50)
    args = p.parse_args()

    # Тестовый кадр
    if args.image and os.path.exists(args.image):
        frame = cv2.imread(args.image)
    else:
        import numpy as np
        frame = np.random.randint(0, 255, (480, 640, 3), dtype="uint8")
        print("[INFO] Изображение не найдено, используется случайный кадр 640×480")

    # ── 1. Бенчмарк PyTorch модели ──────────────────────────────
    print(f"\n{'─'*55}")
    print(f" Бенчмарк на {args.runs} итерациях  |  device={args.device}")
    print(f"{'─'*55}")
    pt_time = measure_inference(args.model, frame, args.runs, args.device)

    # ── 2. Экспорт в ONNX ───────────────────────────────────────
    onnx_path = args.model.replace(".pt", ".onnx")
    if not os.path.exists(onnx_path):
        print(f"\n[INFO] Экспорт {args.model} → ONNX...")
        tmp = YOLO(args.model)
        tmp.export(format="onnx")

    # ── 3. Бенчмарк ONNX ────────────────────────────────────────
    onnx_time = measure_inference(onnx_path, frame, args.runs, args.device)

    # ── Итог ────────────────────────────────────────────────────
    speedup = pt_time / onnx_time if onnx_time > 0 else 0
    print(f"\n{'─'*55}")
    print(f" PyTorch : {pt_time:6.1f} мс")
    print(f" ONNX    : {onnx_time:6.1f} мс")
    print(f" Ускорение ONNX: {speedup:.2f}×")
    print(f"{'─'*55}\n")


if __name__ == "__main__":
    main()
