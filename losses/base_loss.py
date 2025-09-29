import segmentation_models_pytorch as smp

class SoftBCEWithLogitsLoss(smp.losses.SoftBCEWithLogitsLoss):
    def __init__(self, **kwargs):
        super().__init__(smooth_factor=0.0, **kwargs)

class DiceLoss(smp.losses.DiceLoss):
    def __init__(self):
        super().__init__('binary')
