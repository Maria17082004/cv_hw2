import torch
from transformers import DetrForObjectDetection, DetrImageProcessor
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import requests
from io import BytesIO


def demo_detr():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    processor = DetrImageProcessor.from_pretrained('facebook/detr-resnet-50')
    model = DetrForObjectDetection.from_pretrained('facebook/detr-resnet-50')
    model.to(device)
    model.eval()
    
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
    response = requests.get(url)
    image = Image.open(BytesIO(response.content)).convert('RGB')
    
    inputs = processor(images=image, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    target_sizes = torch.tensor([image.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=0.9
    )[0]
    
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)
    
    for score, label, box in zip(results['scores'], results['labels'], results['boxes']):
        box = box.cpu().numpy()
        x, y, x2, y2 = box
        
        rect = patches.Rectangle(
            (x, y), x2 - x, y2 - y,
            linewidth=2, edgecolor='r', facecolor='none'
        )
        ax.add_patch(rect)
        
        label_name = model.config.id2label[label.item()]
        ax.text(
            x, y - 5,
            f'{label_name}: {score:.2f}',
            color='r', fontsize=10, weight='bold',
            bbox=dict(facecolor='white', alpha=0.8)
        )
    
    ax.axis('off')
    plt.tight_layout()
    plt.savefig('results/demo_detection.png', dpi=150)
    print('Saved to results/demo_detection.png')
    
    print(f'\nDetected {len(results["scores"])} objects:')
    for score, label in zip(results['scores'], results['labels']):
        label_name = model.config.id2label[label.item()]
        print(f'  - {label_name}: {score:.3f}')


if __name__ == '__main__':
    demo_detr()

