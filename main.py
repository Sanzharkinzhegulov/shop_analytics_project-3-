"""
Практическая работа 3: Компьютерное зрение
YOLOv8 — Распознавание объектов в реальном времени
Этапы 1 и 2: Базовый запуск + Оптимизация производительности
"""

import cv2
import time
import argparse
import os
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Конфигурация
# ─────────────────────────────────────────────
DEFAULT_MODEL   = "yolov8n.pt"       # nano-модель (самая быстрая)
DEFAULT_DEVICE  = "cpu"              # cpu | cuda | mps
FRAME_SKIP      = 3                  # обрабатывать каждый N-й кадр
CONF_THRESHOLD  = 0.4                # порог уверенности
IOU_THRESHOLD   = 0.5                # порог NMS


def load_model(model_path: str, device: str) -> YOLO:
    """Загружает модель YOLOv8 на указанное устройство."""
    print(f"[INFO] Загрузка модели: {model_path}  |  device={device}")
    model = YOLO(model_path)
    model.to(device)
    return model


def export_to_onnx(model_path: str) -> str:
    """Экспортирует .pt-модель в ONNX и возвращает путь к файлу."""
    print("[INFO] Экспорт модели в ONNX...")
    model = YOLO(model_path)
    export_path = model.export(format="onnx")
    print(f"[INFO] ONNX сохранён: {export_path}")
    return export_path


def benchmark(model: YOLO, frame, runs: int = 30) -> float:
    """Возвращает среднее время инференса (мс) на одном кадре."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(frame, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    print(f"[BENCH] Среднее время инференса: {avg:.1f} мс")
    return avg


def draw_detections(frame, results):
    """Рисует bounding boxes и подписи на кадре."""
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            label = f"{result.names[cls]} {conf:.2f}"

            # Цвет по классу (детерминированный)
            color = tuple(int(c) for c in (
                (cls * 67 % 256),
                (cls * 113 % 256),
                (cls * 197 % 256),
            ))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )
    return frame


def run_webcam(model: YOLO, frame_skip: int = FRAME_SKIP):
    """
    Этап 1 + Этап 2: захват с веб-камеры с пропуском кадров.
    Выход — клавиша Esc.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Веб-камера не найдена.")
        return

    print("[INFO] Веб-камера открыта. Нажмите Esc для выхода.")

    frame_idx   = 0
    last_results = None
    fps_time     = time.time()
    fps          = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # ── Этап 2: пропуск кадров ──────────────────────────────
        if frame_idx % frame_skip == 0:
            t0 = time.perf_counter()
            last_results = model(
                frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                verbose=False,
            )
            inf_ms = (time.perf_counter() - t0) * 1000

            # FPS по интервалу
            now = time.time()
            fps = 1.0 / max(now - fps_time, 1e-6)
            fps_time = now

            # Отладочный вывод в консоль
            print(f"[FRAME {frame_idx:05d}] inference={inf_ms:.1f} ms  fps={fps:.1f}")

        # ── Отрисовка результатов прошлого инференса ────────────
        if last_results is not None:
            frame = draw_detections(frame, last_results)

        # Информационная строка
        info = f"FPS: {fps:.1f}  |  Skip: {frame_skip}  |  Esc=exit"
        cv2.putText(frame, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        cv2.imshow("YOLOv8 — Real-Time Detection", frame)

        # ── Выход по Esc ────────────────────────────────────────
        if cv2.waitKey(1) & 0xFF == 27:
            print("[INFO] Выход по Esc.")
            break

    cap.release()
    cv2.destroyAllWindows()


def run_on_video(model: YOLO, video_path: str):
    """Запуск инференса на видеофайле (для тестирования best.pt)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Не удалось открыть: {video_path}")
        return

    print(f"[INFO] Обработка видео: {video_path}  |  Esc=exit")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)
        frame   = draw_detections(frame, results)

        cv2.putText(frame, f"Frame {frame_idx}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        cv2.imshow("YOLOv8 — Video", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


def run_on_image(model: YOLO, image_path: str):
    """Быстрая проверка на одном изображении."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Не удалось прочитать: {image_path}")
        return

    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)
    frame   = draw_detections(frame, results)

    # Benchmark на одном кадре
    benchmark(model, frame)

    cv2.imshow("YOLOv8 — Image", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 Object Detection")
    p.add_argument("--model",   default=DEFAULT_MODEL,  help="Путь к .pt или .onnx модели")
    p.add_argument("--device",  default=DEFAULT_DEVICE, help="cpu | cuda | mps")
    p.add_argument("--source",  default="webcam",       help="webcam | /path/to/video.mp4 | /path/to/image.jpg")
    p.add_argument("--skip",    type=int, default=FRAME_SKIP, help="Пропускать каждые N кадров")
    p.add_argument("--export-onnx", action="store_true", help="Экспортировать модель в ONNX и выйти")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Экспорт ONNX (Этап 2) ───────────────────────────────────
    if args.export_onnx:
        export_to_onnx(args.model)
        return

    # ── Загрузка модели ─────────────────────────────────────────
    model = load_model(args.model, args.device)

    # ── Выбор источника ─────────────────────────────────────────
    src = args.source.lower()
    if src == "webcam":
        run_webcam(model, frame_skip=args.skip)
    elif src.endswith((".mp4", ".avi", ".mov", ".mkv")):
        run_on_video(model, args.source)
    elif src.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        run_on_image(model, args.source)
    else:
        print("[ERROR] Неизвестный источник. Используй: webcam | video.mp4 | image.jpg")


if __name__ == "__main__":
    main()
