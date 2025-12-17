<div align="center">
  <h1>CrackSeg</h1>
  <p>A Modular PyTorch Framework for Crack Segmentation Research</p>
</div>

## Features

- Predefined models, losses, and training settings ready to run  
- Supports popular architectures such as ResUNet, DeepLabV3, and SegFormer
- Multi-GPU training support with PyTorch DistributedDataParallel  
- Built-in training with validation, checkpointing, and performance metrics

## Installation
```sh
# Create the 'crackseg' environment
conda env create -f environment.yml

# Activate the environment
conda activate crackseg
```

## Usage

```sh
# All arguments are optional. 
# When no arguments are specified, the defaults are the DeepLabV3 model, the DeepCrack dataset, and the preset loss function.

python -m main [-c MODEL_CONFIG] [--dataset DATASET] [--loss LOSS]
```

**Examples**
```sh
# Default run (uses the DeepLabV3 model on the DeepCrack dataset)
python -m main

# Train ResUNet on DeepCrack
python -m main -c resunet.yml --dataset deepcrack

# Train DeepLabV3 on CrackTree with Dice loss
python -m main -c deeplabv3.yml --dataset cracktree --loss dice
```
![Terminal_GIF](https://github.com/user-attachments/assets/2832251c-ccfa-44f2-bf28-48af1a2e63dd)

Demo showing example training session

## Multi GPU training

We support multi-GPU training via `torchrun` and PyTorch DistributedDataParallel.

```sh
# 4 GPUs on a single node
torchrun --nproc_per_node=4 main.py -c cracksam.yml --dataset khanhha
```



## Supported Models

Each model includes a standalone configuration file defining its architecture and training settings.

| Model         | Config 
|---------------|---|
| ResUNet       | [resunet.yml](configs/resunet.yml) 
| DeepLabV3     | [deeplabv3.yml](configs/deeplabv3.yml) 
| SegFormer     | [segformer.yml](configs/segformer.yml) 
| DPT           | [dpt.yml](configs/dpt.yml)
| CrackFormerII | [crackformerii.yml](configs/crackformerii.yml)
| SCSegamba     | [scsegamba.yml](configs/scsegamba.yml)
| CrackSAM      | [cracksam.yml](configs/cracksam.yml)


## Datasets

### Supported Datasets

This framework is compatible with the following crack segmentation benchmark datasets

| Dataset   | Example Usage         |
|-----------|-----------------------|
| DeepCrack | `--dataset deepcrack` |
| TUT       | `--dataset tut`       |
| Khanhha   | `--dataset khanhha`   |
| CrackTree | `--dataset cracktree` |

Select a dataset using the `--dataset` flag:
```sh
python -m main -c resunet.yml --dataset deepcrack
```

### Dataset Structure

Datasets should follow this directory layout:
```text
data/{dataset_name}/
├── Train/
│   ├── img/      # input images
│   └── anno/     # binary masks
├── Val/
│   ├── img/
│   └── anno/
└── Test/
    ├── img/
    └── anno/
```
- For more details, see the [Dataset Guide](datasets/DATASET.md).


### Program Output

When you run training, CrackSeg automatically creates an organized output directory:
```text
logs/{model_name}_{dataset_name}/{timestamp}/
├── training.log              # Complete training logs with metrics per epoch
├── best_{model_name}.pth     # Best model checkpoint (highest validation Dice score)
└── img/                      # Visualization outputs (if save_img=True)
    ├── {image_name}_input.jpg    # Original input image
    ├── {image_name}_gt.jpg       # Ground truth mask
    └── {image_name}_pred.jpg     # Predicted mask (white=correct, red=false positive, blue=false negative)
```
**Training Progress:**
- Validation metrics printed at specified intervals
- Automatic best model checkpointing based on Dice score

**Metrics Reported:**
- **Dice Score**: Harmonic mean of precision and recall (primary metric)
- **Precision**: Accuracy of predicted crack pixels
- **Recall**: Coverage of actual crack pixels
- **IoU (Intersection over Union)**: Overlap between prediction and ground truth
- **ODS (Optimal Dataset Scale)**: F1-score at the optimal threshold for the entire dataset
- **OIS (Optimal Image Scale)**: Average of per-image optimal F1-scores

### Model Output

<img width="828" height="407" alt="{2816FF2D-0207-4B2D-9D12-195B6FE12738}" src="https://github.com/user-attachments/assets/a853bfda-efb9-4780-85ce-16f8353c9277" />

Model output showing multi-scale predictions: Original input, ground truth, and fused result with side outputs




## Release History
* 0.1
    * Initial public release

## License
See ``LICENSE`` for more information.



