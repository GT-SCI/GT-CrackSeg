import torch.nn as nn

from models.segment_anything import sam_model_registry

from .sam_adapter_image_encoder import Adapter_Sam
from .sam_adapter_lora_image_encoder import LoRA_Adapter_Sam
from .sam_lora_image_encoder import LoRA_Sam


class CrackSAM(nn.Module):
    def __init__(
        self,
        vit_name='vit_h',
        ckpt='models/weights/sam_vit_h_4b8939.pth',
        img_size=448,
        num_classes=1,
        delta_type='both',
        middle_dim=32,
        scaling_factor=0.1,
        rank=4,
        delta_ckpt=None,
    ):
        super().__init__()

        sam, _ = sam_model_registry[vit_name](
            image_size=img_size,
            num_classes=num_classes,
            checkpoint=ckpt,
            pixel_mean=[0, 0, 0],
            pixel_std=[1, 1, 1],
        )

        if delta_type == 'adapter':
            self.model = Adapter_Sam(sam, middle_dim, scaling_factor)
        elif delta_type == 'lora':
            self.model = LoRA_Sam(sam, rank)
        else:
            self.model = LoRA_Adapter_Sam(sam, middle_dim, rank)

        if delta_ckpt is not None:
            self.model.load_delta_parameters(delta_ckpt)

    def forward(self, x):
        out = self.model(x, False, x.shape[-1])
        return out['masks']
