<div align="center">
  <h1>CrackSeg</h1>
  <p>A Modular PyTorch Framework for Crack Segmentation Research</p>
</div>

## Features
- Predefined models, losses, and training settings ready to run  
- Supports popular architectures such as ResUNet, DeepLabV3, and SegFormer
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

| Model | Config 
|---|---|
| ResUNet | [resunet.yml](configs/resunet.yml) 
| DeepLabV3 | [deeplabv3.yml](configs/deeplabv3.yml) 
| SegFormer | [segformer.yml](configs/segformer.yml) 
| DPT | [dpt.yml](configs/dpt.yml)
| CrackFormerII | [crackformerii.yml](configs/crackformerii.yml)
| SCSegamba | [scsegamba.yml](configs/scsegamba.yml)

## Supported Datasets

This framework is compatible with the following crack segemtnation benchmark datasets

| Dataset | Description
|---|---|
| DeepCrack | Multi-scale and pavement and building cracks with varied widths
| CrackTree | Thin pavement cracks with challenging shadows and occlusions
|  Crack500 | Road surface cracks with varying illumination conditions
|  TUT | Diverse crack patterns in different surface types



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


## Release History
* 0.1
    * Work in progress

## License
See ``LICENSE`` for more information.



