import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import os

class CrackDataset(Dataset):
    def __init__(self, ds_cfg, split='Train'):
        self.ds_cfg = ds_cfg
        dataset_path = os.path.join(ds_cfg["root"], ds_cfg["name"])
        img_transform = None
        data_ratio = 1.0
        if_test = (split != 'Train')
            
        if ds_cfg["name"] == 'khanhha' and split == 'Val':
            split = 'Test'
            
        if ds_cfg["name"] == 'khanhha_plus' and split == 'Val':
            split = 'Test'
            
        self.img_folder = os.path.join(dataset_path, split, 'img')
        self.img_names = sorted(img_name for img_name in os.listdir(self.img_folder) if img_name.lower().endswith(('.jpg', '.jpeg', '.png')))

        self.anno_folder = os.path.join(dataset_path, split, 'anno')
        # self.anno_names = [anno_name for anno_name in os.listdir(self.anno_folder) if 'jpg' in anno_name or 'png' in anno_name]
        self.anno_names = self.img_names
        
        if ds_cfg["name"] == 'Crack500' or ds_cfg["name"] == 'DeepCrack':
            self.anno_names = [image_name.split('.')[0]+'.png' for image_name in self.img_names]
        elif ds_cfg["name"] == 'CrackTree':
            self.anno_names = [image_name.split('.')[0] + '.bmp' for image_name in self.img_names]

        assert len(self.img_names) == len(self.anno_names)

        if data_ratio != 1.0:
            num_instances = int(len(self.img_names)*data_ratio)
            self.img_names = self.img_names[:num_instances]
            self.anno_names = self.anno_names[:num_instances]

        if img_transform!=None:
            self.img_transform = img_transform
        else:
            if if_test:
                self.img_transform = transforms.Compose([
                    rescale_img(),
                    data_augmentation(1),
                    to_tensor_normalize()
                ])
            else:
                self.img_transform = transforms.Compose([
                    rescale_img(),
                    data_augmentation(),
                    to_tensor_normalize()
                ])
 
    def __len__(self):

        return len(self.img_names)

    def __getitem__(self, idx):
        if idx >= len(self.img_names):
            raise IndexError("Index out of bounds")
        
        img_path = os.path.join(self.img_folder, self.img_names[idx])
        anno_path = os.path.join(self.anno_folder, self.anno_names[idx])
        if self.ds_cfg["name"] and self.ds_cfg["name"] != "CrackTree":
            img = Image.open(img_path).resize((512,512)).convert('RGB')
            anno = Image.open(anno_path).resize((512,512)).convert('L')
        else:
            img = Image.open(img_path).convert('RGB')
            anno = Image.open(anno_path).convert('L')

        if self.img_transform:
            img, anno = self.img_transform((img, anno))
        
        return img, anno, self.img_names[idx]

class rescale_img:
    def __call__(self, sample):
        img = sample[0]
        anno = sample[1]
        
        # Calculate dimensions divisible by 32
        new_shape_w = img.size[0] // 32 * 32
        new_shape_h = img.size[1] // 32 * 32
        new_shape = (new_shape_w, new_shape_h)  # (width, height)
        
        if new_shape_w>new_shape_h:
            img = img.rotate(90, Image.NEAREST, expand = 1)
            anno = anno.rotate(90, Image.NEAREST, expand = 1)
            img = img.resize((new_shape_h, new_shape_w))
            anno = anno.resize((new_shape_h, new_shape_w))
        else:
            # Resize both image and annotation
            img = img.resize(new_shape)
            anno = anno.resize(new_shape)

        return (img, anno)

class data_augmentation():
    def __init__(self, random_horizontal_flip_prob=0.5):
        self.random_horizontal_flip_prob = random_horizontal_flip_prob
    
    def __call__(self, sample):
        img = sample[0]
        anno = sample[1]
        if np.random.rand()>self.random_horizontal_flip_prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            anno = anno.transpose(Image.FLIP_LEFT_RIGHT)
        
        return img, anno

class to_tensor_normalize():
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        img = np.array(sample[0])
        anno = np.array(sample[1])

        img = transforms.ToTensor()(img)
        anno = transforms.ToTensor()(anno)
        anno[anno>0.5] = 1
        anno[anno<0.5] = 0

        img = transforms.Normalize(mean=self.mean, std=self.std)(img)

        return img, anno