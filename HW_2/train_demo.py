import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import DetrForObjectDetection
import numpy as np
from tqdm import tqdm
import os


class DummyDataset(Dataset):
    def __init__(self, num_samples=100):
        self.num_samples = num_samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        img = torch.randn(3, 480, 640)
        num_objects = np.random.randint(1, 4)
        boxes = []
        labels = []
        
        for _ in range(num_objects):
            x = np.random.uniform(0.1, 0.7)
            y = np.random.uniform(0.1, 0.7)
            w = np.random.uniform(0.1, 0.3)
            h = np.random.uniform(0.1, 0.3)
            boxes.append([x, y, w, h])
            labels.append(np.random.randint(1, 11))
        
        return img, {'boxes': torch.tensor(boxes, dtype=torch.float32), 'class_labels': torch.tensor(labels, dtype=torch.int64)}


def collate_fn(batch):
    images, targets = tuple(zip(*batch))
    return list(images), list(targets)


os.makedirs('logs', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('results', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

train_dataset = DummyDataset(50)
val_dataset = DummyDataset(20)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=2, collate_fn=collate_fn)

print('Загружаю DETR...')
model = DetrForObjectDetection.from_pretrained('facebook/detr-resnet-50', num_labels=11, ignore_mismatched_sizes=True)
model.to(device)

optimizer = optim.AdamW(model.parameters(), lr=1e-5)
writer = SummaryWriter('logs/demo')

print('Начинаю обучение...\n')

for epoch in range(3):
    model.train()
    total_loss = 0
    loss_components = {'ce': 0, 'bbox': 0, 'giou': 0}
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/3')
    for batch_idx, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        outputs = model(pixel_values=torch.stack(images), labels=targets)
        loss = outputs.loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        for key in ['loss_ce', 'loss_bbox', 'loss_giou']:
            if key in outputs.loss_dict:
                loss_components[key.replace('loss_', '')] += outputs.loss_dict[key].item()
        
        pbar.set_postfix({'loss': loss.item()})
        
        if batch_idx % 5 == 0:
            writer.add_scalar('Loss/batch', loss.item(), epoch * len(train_loader) + batch_idx)
    
    avg_loss = total_loss / len(train_loader)
    for k in loss_components:
        loss_components[k] /= len(train_loader)
    
    writer.add_scalar('Loss/train_epoch', avg_loss, epoch)
    writer.add_scalar('Loss/classification', loss_components['ce'], epoch)
    writer.add_scalar('Loss/bbox_regression', loss_components['bbox'], epoch)
    writer.add_scalar('Loss/giou', loss_components['giou'], epoch)
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            outputs = model(pixel_values=torch.stack(images), labels=targets)
            val_loss += outputs.loss.item()
    
    val_loss /= len(val_loader)
    writer.add_scalar('Loss/val_epoch', val_loss, epoch)
    
    print(f'\nEpoch {epoch+1}: Train={avg_loss:.4f}, Val={val_loss:.4f}')
    print(f'  CE={loss_components["ce"]:.4f}, BBox={loss_components["bbox"]:.4f}, GIoU={loss_components["giou"]:.4f}\n')
    
    torch.save(model.state_dict(), f'checkpoints/model_epoch_{epoch}.pth')

torch.save(model.state_dict(), 'checkpoints/final_model.pth')
writer.close()

with open('results/training_log.txt', 'w') as f:
    f.write(f'Training completed\n')
    f.write(f'Final train loss: {avg_loss:.4f}\n')
    f.write(f'Final val loss: {val_loss:.4f}\n')
    f.write(f'Classification: {loss_components["ce"]:.4f}\n')
    f.write(f'BBox regression: {loss_components["bbox"]:.4f}\n')
    f.write(f'GIoU: {loss_components["giou"]:.4f}\n')

print('\n✓ Готово!')
print('Чекпойнты: checkpoints/')
print('Логи: tensorboard --logdir logs')
print('Метрики: results/training_log.txt')

