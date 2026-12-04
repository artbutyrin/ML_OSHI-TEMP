# ML-OSHI: YOLO11s on UAVDT + video demo

Продовження [ML-1 / CV-yolo-research](../ML-1/CV-yolo-research): там був **YOLOv8n + VisDrone**, тут — **більша модель YOLO11s** на іншому аеро-датасеті **UAVDT** і демо з CV-розміткою на відео (ByteTrack).

## Стек

- Ultralytics YOLO11s
- UAVDT-Benchmark-M (класи: `car`, `truck`, `bus`)
- OpenCV, ByteTrack
- Локальне тренування: RTX 4050 6 GB (inference/eval можна й на CPU)

## Що зроблено

1. **Research 1** — EDA → train YOLO11s → evaluation на UAVDT  
2. **Research 2** — best weights + ByteTrack → annotated demo video

## Датасет

Сирі кадри/GT: `data/datasets/UAV-benchmark-M`, `data/datasets/UAV-benchmark-MOTD_v1.0`  
YOLO-формат: `data/datasets/UAVDT_yolo` (скрипт `scripts/prepare_uavdt.py`, stride=5, sequence-aware split)

| split | images |
|-------|--------|
| train | 3733 |
| val   | 1509 |
| test  | 2923 |

З EDA: ~**95%** small objects (`area < 0.01`); сильний дисбаланс — **car ~94%** боксів.

## Тренування

```bash
yolo detect train data=data/uavdt.yaml model=yolo11s.pt \
  epochs=80 imgsz=640 batch=4 patience=20 device=0 workers=2 \
  project=runs/detect name=uavdt_yolo11s
```

Weights: `runs/detect/uavdt_yolo11s/weights/best.pt`  
Криві / confusion matrix: `runs/detect/uavdt_yolo11s/`

## Метрики (test)

`yolo detect val ... split=test imgsz=640` (прогін на CPU):

| class | precision | recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| **all** | 0.365 | 0.380 | **0.292** | 0.176 |
| car | 0.802 | 0.668 | **0.733** | 0.441 |
| truck | 0.135 | 0.313 | 0.103 | 0.058 |
| bus | 0.158 | 0.158 | 0.040 | 0.028 |

Під час тренування на val best був близько **mAP50 ≈ 0.41** (див. `results.csv` / `results.png`).

### Порівняння з ML-1 (наратив)

| | ML-1 | ML-2 (це) |
|--|------|-----------|
| Модель | YOLOv8n | YOLO11s |
| Датасет | VisDrone | UAVDT |
| Best val mAP50 | ~0.39 (v2) | ~0.41 |
| Test mAP50 | ~0.33 (v2) | **0.29** |
| Фокус | multi-class aerial | vehicles + video demo |

Пряме «в 1.5–2× mAP» між різними датасетами некоректне: порівнюємо **більшу модель** і повний цикл на **новому** UAV-бенчмарку. На UAVDT модель добре тримає `car`, слабко — рідкісні `truck`/`bus`.

## Відео-демо (Research 2)

Annotated demo: [`assets/demos/uavdt_demo.mp4`](assets/demos/uavdt_demo.mp4)

```bash
python scripts/make_demo_video.py --seq M1201 --max-frames 300
```

Трекінг: ByteTrack; на кадрах bbox + class + track id.

## Ноутбуки

| Notebook | Зміст |
|----------|--------|
| `01_dataset_eda.ipynb` | EDA UAVDT |
| `02_training.ipynb` | Train YOLO11s |
| `03_evaluation.ipynb` | Val/test, predicts |
| `04_conclusions_r1.ipynb` | Висновки R1 |
| `05_video_pipeline.ipynb` | Video + ByteTrack |
| `06_demo_and_final.ipynb` | Фінальне демо |

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# GPU torch (якщо потрібно):
# python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Підготовка YOLO-датасету (якщо ще немає `UAVDT_yolo`):

```bash
python scripts/prepare_uavdt.py
```

## Короткі висновки

- YOLO11s на UAVDT стабільно детектить **авто**; overall test mAP50 **0.29** тягне саме `car` (0.73).
- `truck` / `bus` слабкі через дисбаланс і малу кількість інстансів.
- ~95% small objects — та сама проблема масштабу, що й у VisDrone.
- Best weights успішно перенесені на **відео**: ByteTrack дає демо з CV-розміткою на секвенції UAVDT.
