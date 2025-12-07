import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ANNOTATION_EXTENSION_MAP = {
    'crack500': '.png',
    'deepcrack': '.png',
    'cracktree': '.bmp',
    'tut': '.png',
    'khanhha': '.jpg',
}


class CrackDataset(Dataset):
    def __init__(self, ds_cfg, split='Train', data_ratio=1.0):
        self.ds_cfg = ds_cfg
        dataset_name_raw = ds_cfg['name']
        dataset_path = os.path.join(ds_cfg['root'], dataset_name_raw)
        self.dataset_name = dataset_name_raw.lower()
        self.img_size = self.ds_cfg.get('img_size', 512)

        # These datasets don't have a Val split; fall back to Test
        if self.dataset_name in {'khanhha', 'khanhha_plus'} and split == 'Val':
            split = 'Test'

        self.img_folder = os.path.join(dataset_path, split, 'img')
        self.anno_folder = os.path.join(dataset_path, split, 'anno')

        # Sorted list of image filenames
        self.img_names = sorted(
            img_name for img_name in os.listdir(self.img_folder) if img_name.lower().endswith(('.jpg', '.jpeg', '.png'))
        )

        anno_ext = ANNOTATION_EXTENSION_MAP.get(self.dataset_name)

        if anno_ext:
            # Annotation filenames based on the image names with the dataset’s mask extension
            self.anno_names = [os.path.splitext(name)[0] + anno_ext for name in self.img_names]
        else:
            self.anno_names = self.img_names

        if len(self.img_names) != len(self.anno_names):
            raise ValueError('The number of images and masks does not match.')

        # Subsample the dataset to the specified data_ratio
        if 0.0 < data_ratio < 1.0:
            num_instances = int(len(self.img_names) * data_ratio)
            self.img_names = self.img_names[:num_instances]
            self.anno_names = self.anno_names[:num_instances]

        self.img_transform = self._build_transform(split)

    def _build_transform(self, split):
        if split == 'Train':
            return transforms.Compose(
                [
                    RescaleImg(),
                    DataAugmentation(flip_prob=0.5),  # Images flipped with probability of 0.5
                    ToTensorNormalize(),
                ]
            )
        else:
            return transforms.Compose(
                [
                    RescaleImg(),
                    DataAugmentation(flip_prob=0.0),  # Images not flipped
                    ToTensorNormalize(),
                ]
            )

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        if idx >= len(self.img_names):
            raise IndexError('Sample index out of range.')

        img_path = os.path.join(self.img_folder, self.img_names[idx])
        anno_path = os.path.join(self.anno_folder, self.anno_names[idx])

        img = Image.open(img_path).convert('RGB')
        anno = Image.open(anno_path).convert('L')

        # Skip resizing for CrackTree (thin cracks degrade with resizing)
        if self.dataset_name != 'cracktree':
            img = img.resize((self.img_size, self.img_size))
            anno = anno.resize((self.img_size, self.img_size))

        if self.img_transform:
            img, anno = self.img_transform((img, anno))

        return img, anno, self.img_names[idx]


class RescaleImg:
    def __call__(self, sample):
        img = sample[0]
        anno = sample[1]

        # Calculate dimensions divisible by 32
        new_w = img.size[0] // 32 * 32
        new_h = img.size[1] // 32 * 32
        new_shape = (new_w, new_h)  # (width, height)

        if new_w > new_h:
            img = img.rotate(90, Image.NEAREST, expand=1)
            anno = anno.rotate(90, Image.NEAREST, expand=1)
            img = img.resize((new_h, new_w))
            anno = anno.resize((new_h, new_w))
        else:
            # Resize both image and annotation
            img = img.resize(new_shape)
            anno = anno.resize(new_shape)

        return img, anno


class DataAugmentation:
    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob

    def __call__(self, sample):
        img = sample[0]
        anno = sample[1]

        # Flip images horizontally with flip_prob probability
        if np.random.rand() < self.flip_prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            anno = anno.transpose(Image.FLIP_LEFT_RIGHT)

        return img, anno


class ToTensorNormalize:
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(self.mean, self.std)

    def __call__(self, sample):
        img = np.array(sample[0])
        anno = np.array(sample[1])

        img = self.to_tensor(img)
        anno = self.to_tensor(anno)

        img = self.normalize(img)

        # Binarize mask
        anno = (anno >= 0.5).float()

        return img, anno
