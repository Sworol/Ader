import numpy as np
import torch
import os
import matplotlib.cm as cm
import torch.nn as nn
import cv2
from PIL import Image
try:
    import accimage
except ImportError:
    accimage = None
import torchvision
import torchvision.transforms as transforms
from skimage import color
import torch.nn.functional as F

def vis_rgb_gt_amp(img_paths, imgs, img_masks, anomaly_maps, method, root_out, dataset_name):
    if imgs.shape[-1] != img_masks.shape[-1]:
        imgs = F.interpolate(imgs, size=img_masks.shape[-1], mode='bilinear', align_corners=False)
    for idx, (img_path, img, img_mask, anomaly_map) in enumerate(zip(img_paths, imgs, img_masks, anomaly_maps)):
        while img_mask.ndim > 2:
            img_mask = img_mask.squeeze(0) if img_mask.shape[0] == 1 else img_mask.squeeze(-1)
        while anomaly_map.ndim > 2:
            anomaly_map = anomaly_map.squeeze(0) if anomaly_map.shape[0] == 1 else anomaly_map.squeeze(-1)

        parts = img_path.split('/')
        needed_parts = parts[1:-1]
        specific_root = '/'.join(needed_parts)
        img_num = parts[-1].split('.')[0]

        out_dir = f'{root_out}/{method}/{specific_root}'
        os.makedirs(out_dir, exist_ok=True)
        img_path = f'{out_dir}/{img_num}_img.png'
        img_ano_path = f'{out_dir}/{img_num}_amp.png'
        mask_path = f'{out_dir}/{img_num}_mask.png'

        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device)
        std = torch.tensor([0.229, 0.224, 0.225], device=img.device)
        img_rec = img * std[:, None, None] + mean[:, None, None]
        # RGB image
        img_rec = Image.fromarray((img_rec * 255).type(torch.uint8).cpu().numpy().transpose(1, 2, 0))
        img_rec.save(img_path)
        # RGB image with anomaly map
        anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
        lo = np.percentile(anomaly_map, 1)
        hi = np.percentile(anomaly_map, 99)
        if hi > lo:
            anomaly_map = (anomaly_map - lo) / (hi - lo)
        else:
            maxv = float(np.max(anomaly_map)) if anomaly_map.size > 0 else 0.0
            anomaly_map = anomaly_map / (maxv + 1e-8)
        anomaly_map = np.clip(anomaly_map, 0.0, 1.0)
        anomaly_map = cm.jet(anomaly_map)
        # anomaly_map = cm.rainbow(anomaly_map)
        anomaly_map = (anomaly_map[:, :, :3] * 255).astype('uint8')
        anomaly_map = Image.fromarray(anomaly_map)
        img_rec_anomaly_map = Image.blend(img_rec, anomaly_map, alpha=0.4)
        img_rec_anomaly_map.save(img_ano_path)
        # mask
        if img_mask.ndim == 2:
            img_mask = np.stack([img_mask] * 3, axis=-1)
        else:
            img_mask = img_mask.transpose(1, 2, 0).repeat(3, axis=2)
        img_mask = Image.fromarray((img_mask * 255).astype(np.uint8))
        img_mask.save(mask_path)
