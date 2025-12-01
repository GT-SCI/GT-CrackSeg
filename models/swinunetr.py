import torch
import torch.nn as nn
import warnings

try:
    from monai.networks.nets import SwinUNETR as MonaiSwinUNETR
except ImportError:
    raise ImportError(
        "MONAI is not installed. Please install it with: pip install monai>=1.0.0"
    )


class SwinUNETR(nn.Module):
    def __init__(
        self,
        img_size=(256, 256),
        in_channels=3,
        out_channels=1,
        feature_size=48,
        use_checkpoint=False,
        **kwargs
    ):
        super().__init__()
        
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        elif isinstance(img_size, list):
            img_size = tuple(img_size)
            
        # Validate image size
        for dim in img_size:
            if dim % 32 != 0:
                raise ValueError(
                    f"Image size {img_size} must be divisible by 32. "
                )
        
        # Validate feature size
        if feature_size % 12 != 0:
            raise ValueError(
                f"feature_size {feature_size} must be divisible by 12. "
            )
        
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                self.model = MonaiSwinUNETR(
                    img_size=img_size,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    feature_size=feature_size,
                    use_checkpoint=use_checkpoint,
                    spatial_dims=2,
                )
        except TypeError as e:
            if "img_size" in str(e):
                print("Note: Using MONAI >= 1.5, img_size parameter is no longer required")
                self.model = MonaiSwinUNETR(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    feature_size=feature_size,
                    use_checkpoint=use_checkpoint,
                    spatial_dims=2,
                )
            else:
                raise e
        
    def forward(self, x):
        """
        Forward pass.
        """
        return self.model(x)
    
    def load_pretrained_weights(self, weights_path):
        weights = torch.load(weights_path, weights_only=True)
        self.model.load_state_dict(weights, strict=False)
        print(f"Loaded pretrained weights from {weights_path}")

SwinUnetr = SwinUNETR 
