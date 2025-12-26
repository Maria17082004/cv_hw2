import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO
from PIL import Image
import numpy as np
import os


class COCOSubsetDataset(Dataset):
    def __init__(self, root_dir, ann_file, class_ids, transforms=None):
        self.root_dir = root_dir
        self.coco = COCO(ann_file)
        self.class_ids = class_ids
        self.transforms = transforms
        
        self.img_ids = []
        for class_id in class_ids:
            self.img_ids.extend(self.coco.getImgIds(catIds=[class_id]))
        self.img_ids = list(set(self.img_ids))
        
        self.class_id_to_label = {cid: i for i, cid in enumerate(class_ids)}
    
    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root_dir, img_info['file_name'])
        
        img = Image.open(img_path).convert('RGB')
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id, catIds=self.class_ids)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        
        for ann in anns:
            if ann['category_id'] in self.class_ids:
                x, y, w, h = ann['bbox']
                boxes.append([x, y, x + w, y + h])
                labels.append(self.class_id_to_label[ann['category_id']])
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_id])
        }
        
        if self.transforms:
            img = self.transforms(img)
        
        return img, target

