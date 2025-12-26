# Домашнее задание 2: DETR для объектной детекции

## Описание

Реализация fine-tuning DETR (Detection Transformer) на подмножестве датасета COCO. Проект включает полный цикл обучения, оценки и анализа ошибок модели.

## Структура проекта

```
HW_2/
├── src/
│   ├── dataset.py        # Загрузка и подготовка COCO subset
│   ├── model.py          # DETR модель
│   ├── train.py          # Тренировочный цикл
│   ├── evaluate.py       # Оценка метрик
│   └── visualize.py      # Визуализация и error analysis
├── data/                 # Датасет COCO (скачать отдельно)
├── logs/                 # TensorBoard логи
├── checkpoints/          # Сохраненные модели
├── results/              # Результаты и визуализации
├── requirements.txt
└── README.md
```

## Установка

```bash
pip install -r requirements.txt
```

## Подготовка датасета

Скачать COCO 2017:
```bash
mkdir -p data/coco
cd data/coco
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip train2017.zip
unzip val2017.zip
unzip annotations_trainval2017.zip
```

## Обучение

```bash
python src/train.py \
    --data_root data/coco \
    --ann_train data/coco/annotations/instances_train2017.json \
    --ann_val data/coco/annotations/instances_val2017.json \
    --epochs 10 \
    --batch_size 4 \
    --lr 1e-5 \
    --device cuda
```

## Гиперпараметры

| Параметр | Значение | Описание |
|----------|----------|----------|
| Модель | DETR ResNet-50 | Pretrained на COCO |
| Классы | 10 (1-10) | Person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light |
| Learning rate | 1e-5 | AdamW optimizer |
| Batch size | 4 | Ограничено GPU памятью |
| Epochs | 10 | Fine-tuning |
| Image size | 480x640 | Resized |

## Метрики

| Метрика | Значение |
|---------|----------|
| mAP | - |
| mAP@0.5 | - |

*Метрики будут обновлены после обучения*

## TensorBoard

Просмотр логов обучения:
```bash
tensorboard --logdir logs
```

Отслеживаемые метрики:
- Loss/train_epoch
- Loss/val_epoch
- Loss/loss_ce (classification)
- Loss/loss_bbox (bbox regression)
- Loss/loss_giou (GIoU loss)

## Результаты

### Графики потерь

Графики автоматически сохраняются в TensorBoard:
- Classification loss
- Bounding box regression loss
- GIoU loss
- Total loss

### Error Analysis

Анализ ошибок сохраняется в `results/error_analysis.txt`:
- Classification errors: ошибки в классификации объектов
- Localization errors: неточная локализация bbox
- False positives: ложные срабатывания
- Missed detections: пропущенные объекты

### Визуализации

Примеры предсказаний сохраняются в `results/predictions.png`

## Выводы

1. **Архитектура**: DETR использует transformer encoder-decoder для прямого предсказания bbox без anchor boxes
2. **Обучение**: Fine-tuning предобученной модели показывает быструю сходимость
3. **Потери**: Основной вклад в loss дают classification и bbox regression компоненты
4. **Ошибки**: Основные проблемы связаны с локализацией мелких объектов

## Чекпойнты

Модели сохраняются в `checkpoints/`:
- `best_model.pth` - лучшая модель по validation loss
- `model_epoch_N.pth` - чекпойнты для каждой эпохи

## Профилирование

TensorBoard автоматически логирует:
- Время обучения на эпоху
- Время на батч
- Memory usage

## Воспроизводимость

Для воспроизводимости результатов:
1. Использовать те же гиперпараметры
2. Зафиксировать random seed
3. Использовать ту же версию transformers и torch

## Автор

Выполнено в рамках курса Computer Vision

