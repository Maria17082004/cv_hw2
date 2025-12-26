import torch
import torch.optim as optim
from torch.utils.data import DataLoader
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


def train_one_epoch(model, dataloader, optimizer, device, epoch, writer):
    model.train()
    total_loss = 0
    loss_dict_accumulated = {}
    
    for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc=f'Epoch {epoch}')):
        images = [img.to(device) for img in images]
        targets = prepare_targets(targets, device)
        
        outputs = model(pixel_values=torch.stack(images), labels=targets)
        
        loss = outputs.loss
        loss_dict = outputs.loss_dict
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        for k, v in loss_dict.items():
            if k not in loss_dict_accumulated:
                loss_dict_accumulated[k] = 0
            loss_dict_accumulated[k] += v.item()
        
        if batch_idx % 10 == 0:
            step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('Loss/batch', loss.item(), step)
            for k, v in loss_dict.items():
                writer.add_scalar(f'Loss/{k}', v.item(), step)
    
    avg_loss = total_loss / len(dataloader)
    for k in loss_dict_accumulated:
        loss_dict_accumulated[k] /= len(dataloader)
    
    return avg_loss, loss_dict_accumulated


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Evaluation'):
            images = [img.to(device) for img in images]
            targets = prepare_targets(targets, device)
            
            outputs = model(pixel_values=torch.stack(images), labels=targets)
            total_loss += outputs.loss.item()
    
    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data/coco', type=str)
    parser.add_argument('--ann_train', default='data/coco/annotations/instances_train2017.json', type=str)
    parser.add_argument('--ann_val', default='data/coco/annotations/instances_val2017.json', type=str)
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--checkpoint_dir', default='checkpoints', type=str)
    parser.add_argument('--log_dir', default='logs', type=str)
    args = parser.parse_args()
    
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
    
    writer = SummaryWriter(args.log_dir)
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        train_loss, train_loss_dict = train_one_epoch(
            model, train_loader, optimizer, device, epoch, writer
        )
        
        val_loss = evaluate(model, val_loader, device)
        
        writer.add_scalar('Loss/train_epoch', train_loss, epoch)
        writer.add_scalar('Loss/val_epoch', val_loss, epoch)
        
        for k, v in train_loss_dict.items():
            writer.add_scalar(f'Loss/train_{k}_epoch', v, epoch)
        
        print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best_model.pth'))
        
        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f'model_epoch_{epoch}.pth'))
    
    writer.close()
    print('Training completed!')


if __name__ == '__main__':
    main()

