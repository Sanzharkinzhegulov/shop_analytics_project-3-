# 🎯 Практическая работа 3 — Компьютерное зрение (YOLOv8)

Распознавание объектов на изображениях и в режиме реального времени с помощью YOLOv8.

---

## 📁 Структура репозитория

```
shop_analytics_project/
├── main.py              # Этапы 1 и 2: веб-камера + оптимизация
├── benchmark.py         # Этап 2: сравнение PT vs ONNX
├── train_colab.ipynb    # Этап 3: обучение в Google Colab
├── requirements.txt     # Зависимости
├── dashboard.png        # Скриншот результатов / метрик
└── README.md
```

---

## ⚙️ Установка

```bash
pip install -r requirements.txt
```

---

## 🚀 Запуск

### Этап 1 — Базовый запуск (веб-камера)
```bash
python main.py --source webcam
```

### Этап 2 — Оптимизация: пропуск кадров
```bash
# Обрабатывать каждый 5-й кадр
python main.py --source webcam --skip 5

# Использовать CUDA (NVIDIA GPU)
python main.py --source webcam --device cuda

# Использовать Apple Silicon (M1/M2)
python main.py --source webcam --device mps
```

### Этап 2 — Экспорт в ONNX и бенчмарк
```bash
# Экспортировать модель
python main.py --model yolov8n.pt --export-onnx

# Сравнить скорость PT vs ONNX
python benchmark.py --model yolov8n.pt --image test.jpg
```

### Запуск на видеофайле (тест best.pt)
```bash
python main.py --model best.pt --source video.mp4
```

### Запуск на изображении
```bash
python main.py --source image.jpg
```

---

## 📊 Этап 2 — Результаты бенчмарка (пример)

| Модель          | Среднее (мс) | Мин (мс) | Макс (мс) |
|-----------------|:------------:|:--------:|:---------:|
| yolov8n.pt      |    ~45       |   ~38    |   ~65     |
| yolov8n.onnx    |    ~28       |   ~24    |   ~38     |
| **Ускорение**   |  **~1.6×**   |          |           |

---

## 🏋️ Этап 3 — Обучение на собственном датасете

1. Собрать 20-30+ изображений и разметить их в [Roboflow](https://roboflow.com/)
2. Открыть `train_colab.ipynb` в Google Colab
3. В настройках Colab выбрать: **Runtime → Change runtime type → T4 GPU**
4. Вставить свой API-ключ Roboflow и запустить все ячейки
5. Скачать `best.pt` по завершении обучения

---

## 📌 Аргументы командной строки

| Аргумент        | По умолчанию  | Описание                        |
|-----------------|:-------------:|---------------------------------|
| `--model`       | yolov8n.pt    | Путь к .pt или .onnx модели     |
| `--device`      | cpu           | cpu \| cuda \| mps              |
| `--source`      | webcam        | webcam \| video.mp4 \| img.jpg  |
| `--skip`        | 3             | Обрабатывать каждый N-й кадр    |
| `--export-onnx` | —             | Экспорт модели в ONNX           |

---

## 🔑 Управление

| Клавиша | Действие  |
|:-------:|-----------|
| `Esc`   | Выйти     |

---

## 📚 Используемые библиотеки

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [Roboflow](https://roboflow.com/)
- PyTorch, ONNX, ONNXRuntime
