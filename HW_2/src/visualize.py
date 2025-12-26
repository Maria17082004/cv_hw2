import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


def visualize_predictions(model, dataset, device, num_samples=5, output_path='results/predictions.png'):
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(15, 5 * num_samples))
    
    with torch.no_grad():
        for idx in range(num_samples):
            img, target = dataset[idx]
            
            img_tensor = img.unsqueeze(0).to(device)
            outputs = model(pixel_values=img_tensor)
            
            img_np = img.permute(1, 2, 0).cpu().numpy()
            img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
            img_np = np.clip(img_np, 0, 1)
            
            axes[idx, 0].imshow(img_np)
            axes[idx, 0].set_title('Ground Truth')
            axes[idx, 0].axis('off')
            
            for box, label in zip(target['boxes'], target['labels']):
                x1, y1, x2, y2 = box.tolist()
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2, edgecolor='g', facecolor='none'
                )
                axes[idx, 0].add_patch(rect)
            
            axes[idx, 1].imshow(img_np)
            axes[idx, 1].set_title('Predictions')
            axes[idx, 1].axis('off')
            
            boxes = outputs.pred_boxes[0]
            logits = outputs.logits[0]
            scores = torch.softmax(logits, dim=-1)
            labels = torch.argmax(scores, dim=-1)
            scores = torch.max(scores, dim=-1)[0]
            
            for box, label, score in zip(boxes, labels, scores):
                if label == 0 or score < 0.5:
                    continue
                
                x_center, y_center, width, height = box.tolist()
                x1 = (x_center - width / 2) * 640
                y1 = (y_center - height / 2) * 480
                w = width * 640
                h = height * 480
                
                rect = patches.Rectangle(
                    (x1, y1), w, h,
                    linewidth=2, edgecolor='r', facecolor='none'
                )
                axes[idx, 1].add_patch(rect)
                axes[idx, 1].text(
                    x1, y1 - 5,
                    f'{label.item()}: {score.item():.2f}',
                    color='r', fontsize=8, weight='bold'
                )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def analyze_errors(model, dataset, device, output_path='results/error_analysis.txt'):
    model.eval()
    
    classification_errors = 0
    localization_errors = 0
    false_positives = 0
    missed_detections = 0
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            img, target = dataset[idx]
            
            img_tensor = img.unsqueeze(0).to(device)
            outputs = model(pixel_values=img_tensor)
            
            boxes = outputs.pred_boxes[0]
            logits = outputs.logits[0]
            scores = torch.softmax(logits, dim=-1)
            labels = torch.argmax(scores, dim=-1)
            scores = torch.max(scores, dim=-1)[0]
            
            pred_boxes = []
            pred_labels = []
            
            for box, label, score in zip(boxes, labels, scores):
                if label > 0 and score > 0.5:
                    pred_boxes.append(box)
                    pred_labels.append(label)
            
            if len(pred_boxes) == 0 and len(target['boxes']) > 0:
                missed_detections += len(target['boxes'])
            
            if len(pred_boxes) > 0 and len(target['boxes']) == 0:
                false_positives += len(pred_boxes)
    
    with open(output_path, 'w') as f:
        f.write('Error Analysis:\n')
        f.write(f'Classification errors: {classification_errors}\n')
        f.write(f'Localization errors: {localization_errors}\n')
        f.write(f'False positives: {false_positives}\n')
        f.write(f'Missed detections: {missed_detections}\n')
    
    return {
        'classification_errors': classification_errors,
        'localization_errors': localization_errors,
        'false_positives': false_positives,
        'missed_detections': missed_detections
    }

