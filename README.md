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
torchrun --nproc_per_node=4 main.py -c resunet.yml --dataset deepcrack
```

## Release History
* 0.1
    * Initial public release

## License
See ``LICENSE`` for more information.



