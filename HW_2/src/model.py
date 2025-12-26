import torch
import torch.nn as nn
from transformers import DetrForObjectDetection, DetrConfig


def get_detr_model(num_classes, pretrained=True):
    if pretrained:
        model = DetrForObjectDetection.from_pretrained(
            'facebook/detr-resnet-50',
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
    else:
        config = DetrConfig(num_labels=num_classes)
        model = DetrForObjectDetection(config)
    
    return model


def prepare_targets(targets, device):
    new_targets = []
    for target in targets:
        new_target = {
            'boxes': target['boxes'].to(device),
            'labels': target['labels'].to(device)
        }
        new_targets.append(new_target)
    return new_targets

