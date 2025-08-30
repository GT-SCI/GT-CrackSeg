import segmentation_models_pytorch as smp

class SoftBCEWithLogitsLoss(smp.losses.SoftBCEWithLogitsLoss):
    pass

class DiceLoss(smp.losses.DiceLoss):
    def __init__(self):
        super().__init__('binary')