import pytest
import torch
import yaml
import glob
import os
import models

batch = 1
inputch = 3
h = w = 256

def discover_models_from_configs():
    #Scan config files and extract model definitions
    model_configs = []
    config_files = glob.glob("configs/*.yaml")
    
    for config_path in config_files:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        if "models" in cfg:
            for model_key, model_cfg in cfg["models"].items():
                model_name = model_cfg.get("name")
                model_args = model_cfg.get("args", {})
                if model_name:
                    model_configs.append((model_name, model_args))
    return model_configs

MODEL_CONFIGS = discover_models_from_configs()

@pytest.mark.parametrize("model_name,model_args", MODEL_CONFIGS)
def test_model_forward_on_cpu(model_name, model_args):
    #Build each supported model and run a dummy batch on CPU.
    model_cls = getattr(models, model_name)

    test_args = model_args.copy()
    if "encoder_weights" in test_args:
        test_args["encoder_weights"] = None

    model = model_cls(**test_args).cpu().eval()
    
    # Dummy input
    x = torch.randn(batch, inputch, h, w, device="cpu")
    with torch.no_grad():
        y = model(x)
    
    # Handle multi-output models
    if isinstance(y, (list, tuple)):
        y = y[-1]
    
    # Basic sanity checks
    assert y is not None, f"{model_name} returned None"
    assert y.shape[0] == batch, f"{model_name} changed batch size"
    assert y.ndim == 4, f"{model_name} output has unexpected dims: {y.shape}"
    assert not torch.isnan(y).any(), f"{model_name} produced NaN values"
