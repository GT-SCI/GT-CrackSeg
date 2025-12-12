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

## Supported Datasets

This framework is compatible with the following crack segemtnation benchmark datasets

| Dataset | Description
|---|---|
| DeepCrack | Multi-scale and pavement and building cracks with varied widths
| CrackTree | Thin pavement cracks with challenging shadows and occlusions
|  Crack500 | Road surface cracks with varying illumination conditions
|  TUT | Diverse crack patterns in different surface types

## Benchmark Results

| Model | Dice | Precision | Recall | IoU |
|---|---|---|---|---|
| ResUNet | 0.8369 | 0.8655 | 0.8381 | 0.7326 |
| DeepLabV3 | 0.8001 | 0.8010 | 0.8264 | 0.6784 |
| SegFormer | 0.7960 | 0.8820 | 0.7520 | 0.6780 |
| CrackFormerII | 0.7961 | 0.7774 | 0.8603 | 0.6776 |
| DPT | 0.81750 | 0.86422 | 0.80140 | .70374​ |
| SCSegamba | 0.8346 | 0.8457 | 0.8452 | 0.7273 |
- All models trained with default configurations. Results may vary slightly based on configuration and random seed.

## Dataset Requirements

Datasets should follow this directory structure and image-mask pairing:
```text
data/{dataset_name}/
|-- Train/
|   |-- img/      # input images
|   |-- anno/     # binary masks
|-- Val/
|   |-- img/
|   |-- anno/
|-- Test/
    |-- img/
    |-- anno/
```

- For more details, see the [Dataset Guide](datasets/DATASET.md).

## Usage

```sh
All arguments are optional. 
When no arguments are specified, the defaults are the DeepLabV3 model, the DeepCrack dataset, and the preset loss function.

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

### Multi GPU training

We support multi-GPU training via `torchrun` and PyTorch DistributedDataParallel.

```sh
# 4 GPUs on a single node
torchrun --nproc_per_node=4 main.py -c cracksam.yml --dataset khanhha
```

## Release History
* 0.1
    * Initial public release

## License
See ``LICENSE`` for more information.



