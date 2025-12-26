import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import argparse


def load_model(checkpoint_path, num_classes, device):
    from model import get_detr_model
    
    model = get_detr_model(num_classes, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model


def predict(model, image_path, device, threshold=0.5):
    transform = transforms.Compose([
        transforms.Resize((480, 640)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(pixel_values=img_tensor)
    
    boxes = outputs.pred_boxes[0]
    logits = outputs.logits[0]
    
    scores = torch.softmax(logits, dim=-1)
    labels = torch.argmax(scores, dim=-1)
    scores = torch.max(scores, dim=-1)[0]
    
    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if label > 0 and score > threshold:
            x_center, y_center, width, height = box.tolist()
            x1 = (x_center - width / 2) * 640
            y1 = (y_center - height / 2) * 480
            w = width * 640
            h = height * 480
            
            detections.append({
                'bbox': [x1, y1, w, h],
                'label': label.item(),
                'score': score.item()
            })
    
    return detections


def visualize_detections(image_path, detections, output_path='results/inference.png'):
    img = Image.open(image_path)
    
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)
    
    for det in detections:
        x, y, w, h = det['bbox']
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2, edgecolor='r', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(
            x, y - 5,
            f"{det['label']}: {det['score']:.2f}",
            color='r', fontsize=10, weight='bold',
            bbox=dict(facecolor='white', alpha=0.7)
        )
    
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True, type=str)
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pth', type=str)
    parser.add_argument('--num_classes', default=11, type=int)
    parser.add_argument('--threshold', default=0.5, type=float)
    parser.add_argument('--output', default='results/inference.png', type=str)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    args = parser.parse_args()
    
    device = torch.device(args.device)
    model = load_model(args.checkpoint, args.num_classes, device)
    detections = predict(model, args.image, device, args.threshold)
    
    print(f'Found {len(detections)} detections')
    for i, det in enumerate(detections):
        print(f"  {i+1}. Label: {det['label']}, Score: {det['score']:.3f}, BBox: {det['bbox']}")
    
    visualize_detections(args.image, detections, args.output)
    print(f'Result saved to {args.output}')

