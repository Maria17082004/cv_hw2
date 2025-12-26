import torch
from tqdm import tqdm
from pycocotools.cocoeval import COCOeval
from pycocotools.coco import COCO
import json


def evaluate_model(model, dataloader, device, coco_gt):
    model.eval()
    
    results = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Evaluating'):
            images = [img.to(device) for img in images]
            
            outputs = model(pixel_values=torch.stack(images))
            
            for i, (output, target) in enumerate(zip(outputs.logits, targets)):
                img_id = target['image_id'].item()
                
                boxes = outputs.pred_boxes[i]
                scores = torch.softmax(output, dim=-1)
                labels = torch.argmax(scores, dim=-1)
                scores = torch.max(scores, dim=-1)[0]
                
                for box, label, score in zip(boxes, labels, scores):
                    if label == 0 or score < 0.5:
                        continue
                    
                    x_center, y_center, width, height = box.tolist()
                    x_min = (x_center - width / 2) * 640
                    y_min = (y_center - height / 2) * 480
                    width = width * 640
                    height = height * 480
                    
                    results.append({
                        'image_id': img_id,
                        'category_id': label.item(),
                        'bbox': [x_min, y_min, width, height],
                        'score': score.item()
                    })
    
    if len(results) == 0:
        return {'mAP': 0, 'mAP50': 0}
    
    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    return {
        'mAP': coco_eval.stats[0],
        'mAP50': coco_eval.stats[1]
    }

