import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class ResUnet(smp.Unet):
    pass
    
# model = smp.Unet(
#         encoder_name="resnet50",        # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
#         encoder_weights="imagenet",     # use `imagenet` pre-trained weights for encoder initialization
#         in_channels=3,                  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
#         classes=1,                      # model output channels (number of classes in your dataset)
#     )