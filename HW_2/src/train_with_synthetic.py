import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm
import argparse
import os

from dataset import COCOSubsetDataset
from model import get_detr_model, prepare_targets


def collate_fn(batch):
    images, targets = tuple(zip(*batch))
    return list(images), list(targets)


def train_with_ablation(args, use_synthetic=False):
    device = torch.device(args.device)
    
    class_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    num_classes = len(class_ids) + 1
    
    transform = transforms.Compose([
        transforms.Resize((480, 640)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = COCOSubsetDataset(
        root_dir=os.path.join(args.data_root, 'train2017'),
        ann_file=args.ann_train,
        class_ids=class_ids,
        transforms=transform
    )
    
    if use_synthetic and os.path.exists(args.synthetic_dir):
        from torchvision.datasets import ImageFolder
        synthetic_dataset = ImageFolder(args.synthetic_dir, transform=transform)
        train_dataset = ConcatDataset([train_dataset, synthetic_dataset])
        print(f'Added synthetic data: {len(synthetic_dataset)} images')
    
    val_dataset = COCOSubsetDataset(
        root_dir=os.path.join(args.data_root, 'val2017'),
        ann_file=args.ann_val,
        class_ids=class_ids,
        transforms=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    model = get_detr_model(num_classes, pretrained=True)
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    log_dir = args.log_dir + ('_synthetic' if use_synthetic else '_baseline')
    writer = SummaryWriter(log_dir)
    
    checkpoint_dir = args.checkpoint_dir + ('_synthetic' if use_synthetic else '_baseline')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (images, targets) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch}')):
            images = [img.to(device) for img in images]
            targets = prepare_targets(targets, device)
            
            outputs = model(pixel_values=torch.stack(images), labels=targets)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                step = epoch * len(train_loader) + batch_idx
                writer.add_scalar('Loss/batch', loss.item(), step)
        
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar('Loss/train_epoch', avg_loss, epoch)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = prepare_targets(targets, device)
                outputs = model(pixel_values=torch.stack(images), labels=targets)
                val_loss += outputs.loss.item()
        
        val_loss /= len(val_loader)
        writer.add_scalar('Loss/val_epoch', val_loss, epoch)
        
        print(f'Epoch {epoch}: Train Loss = {avg_loss:.4f}, Val Loss = {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best_model.pth'))
    
    writer.close()
    
    return model, best_val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data/coco', type=str)
    parser.add_argument('--ann_train', default='data/coco/annotations/instances_train2017.json', type=str)
    parser.add_argument('--ann_val', default='data/coco/annotations/instances_val2017.json', type=str)
    parser.add_argument('--synthetic_dir', default='data/synthetic', type=str)
    parser.add_argument('--epochs', default=5, type=int)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--checkpoint_dir', default='checkpoints', type=str)
    parser.add_argument('--log_dir', default='logs', type=str)
    args = parser.parse_args()
    
    print('Training baseline model...')
    baseline_model, baseline_loss = train_with_ablation(args, use_synthetic=False)
    
    print('\nTraining model with synthetic data...')
    synthetic_model, synthetic_loss = train_with_ablation(args, use_synthetic=True)
    
    print('\n=== ABLATION RESULTS ===')
    print(f'Baseline validation loss: {baseline_loss:.4f}')
    print(f'With synthetic validation loss: {synthetic_loss:.4f}')
    print(f'Improvement: {baseline_loss - synthetic_loss:.4f}')


if __name__ == '__main__':
    main()

