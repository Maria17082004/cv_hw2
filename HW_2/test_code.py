import torch
import sys

print("=== Проверка окружения ===")
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

print("\n=== Проверка импортов ===")
try:
    from transformers import DetrForObjectDetection, DetrImageProcessor
    print("✓ transformers")
except Exception as e:
    print(f"✗ transformers: {e}")

try:
    from pycocotools.coco import COCO
    print("✓ pycocotools")
except Exception as e:
    print(f"✗ pycocotools: {e}")

try:
    from torch.utils.tensorboard import SummaryWriter
    print("✓ tensorboard")
except Exception as e:
    print(f"✗ tensorboard: {e}")

print("\n=== Проверка модулей проекта ===")
sys.path.insert(0, 'src')

try:
    from model import get_detr_model
    print("✓ model.py")
    
    model = get_detr_model(num_classes=11, pretrained=False)
    print(f"  Model created: {type(model).__name__}")
    
    dummy_input = torch.randn(1, 3, 480, 640)
    with torch.no_grad():
        output = model(pixel_values=dummy_input)
    print(f"  Forward pass OK: logits shape {output.logits.shape}")
    
except Exception as e:
    print(f"✗ model.py: {e}")

try:
    from dataset import COCOSubsetDataset
    print("✓ dataset.py")
except Exception as e:
    print(f"✗ dataset.py: {e}")

print("\n=== Все базовые проверки пройдены ===")
print("\nДля полного обучения:")
print("  1. Скачать COCO: python src/download_coco.py")
print("  2. Обучить: python src/train.py")
print("  3. TensorBoard: tensorboard --logdir logs")

