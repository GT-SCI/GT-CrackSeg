# Includes adapted code from SCSegamba: https://github.com/Karl1109/SCSegamba

from torch import nn
from ._mmcls.SAVSS_dev.models.SAVSS.SAVSS import SAVSS
from .MFS import MFS


class SCSegamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SAVSS(
            arch='Crack',
            out_indices=(0, 1, 2, 3),
            drop_path_rate=0.2,
            final_norm=True,
            convert_syncbn=True
        )
        self.MFS = MFS(8)

    def forward(self, samples):
        features = self.backbone(samples)
        out = self.MFS(features)
        return out
