import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class SODDataset(Dataset):
    """Custom Dataset for Salient Object Detection."""
    def __init__(self, img_paths, mask_paths, target_size=(224, 224)):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.target_size = target_size

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.img_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, self.target_size)
        mask = cv2.resize(mask, self.target_size)

        image = image.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0

        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0) 

        return torch.tensor(image), torch.tensor(mask)

def get_dataloaders(base_path, batch_size=16):
    """Prepares Train, Val, and Test loaders following 70/15/15 split."""
    
    tr_img_dir = os.path.join(base_path, 'DUTS-TR/DUTS-TR-Image')
    tr_mask_dir = os.path.join(base_path, 'DUTS-TR/DUTS-TR-Mask')
    te_img_dir = os.path.join(base_path, 'DUTS-TE/DUTS-TE-Image')
    te_mask_dir = os.path.join(base_path, 'DUTS-TE/DUTS-TE-Mask')

    train_imgs = sorted([os.path.join(tr_img_dir, f) for f in os.listdir(tr_img_dir) if f.endswith('.jpg')])
    train_masks = sorted([os.path.join(tr_mask_dir, f) for f in os.listdir(tr_mask_dir) if f.endswith('.png')])
    
    test_imgs = sorted([os.path.join(te_img_dir, f) for f in os.listdir(te_img_dir) if f.endswith('.jpg')])
    test_masks = sorted([os.path.join(te_mask_dir, f) for f in os.listdir(te_mask_dir) if f.endswith('.png')])

    train_i, val_i, train_m, val_m = train_test_split(
        train_imgs, train_masks, test_size=0.176, random_state=42
    )

    train_ds = SODDataset(train_i, train_m)
    val_ds = SODDataset(val_i, val_m)
    test_ds = SODDataset(test_imgs, test_masks)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"Dataset Split: {len(train_ds)} Train, {len(val_ds)} Val, {len(test_ds)} Test")
    return train_loader, val_loader, test_loader