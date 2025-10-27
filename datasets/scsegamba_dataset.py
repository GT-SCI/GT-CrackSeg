import os

import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class SCSegambaDataset(Dataset):
    def __init__(self, ds_cfg, split='Train', resize=(512, 512)):
        self.ds_cfg = ds_cfg
        dataset_path = os.path.join(ds_cfg["root"], ds_cfg["name"])

        self.resize = resize

        self.img_folder = os.path.join(dataset_path, split, 'img')
        self.img_names = sorted(img_name for img_name in os.listdir(self.img_folder) if img_name.lower().endswith(('.jpg', '.jpeg', '.png')))

        self.anno_folder = os.path.join(dataset_path, split, 'anno')
        self.anno_names = [image_name.split('.')[0] + '.png' for image_name in self.img_names]

        self.img_transforms = transforms.Compose([transforms.ToTensor(),
                                                  transforms.Normalize((0.5, 0.5, 0.5),
                                                                       (0.5, 0.5, 0.5))])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, index):
        img_path = os.path.join(self.img_folder, self.img_names[index])
        anno_path = os.path.join(self.anno_folder, self.anno_names[index])

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        lab = cv2.imread(anno_path, cv2.IMREAD_UNCHANGED)

        if len(lab.shape) == 3:
            lab = cv2.cvtColor(lab, cv2.COLOR_BGR2GRAY)

        if self.resize:
            w, h = self.resize
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
            lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_CUBIC)

        _, lab = cv2.threshold(lab, 127, 255, cv2.THRESH_BINARY)
        _, lab = cv2.threshold(lab, 127, 1, cv2.THRESH_BINARY)

        img = self.img_transforms(Image.fromarray(img.copy()))
        lab = torch.from_numpy(lab.copy()).float().unsqueeze(0)

        return img, lab, self.img_names[index]
