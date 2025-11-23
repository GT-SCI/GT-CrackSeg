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
| ResUNet | [resunet](configs/resunet.yaml) 
| DeepLabV3 | [deeplabv3](configs/deeplabv3.yaml) 
| SegFormer | [segformer](configs/segformer.yaml) 
| DPT | [dpt](configs/dpt.yaml)
| CrackFormerII | [crackformerii](configs/crackformerii.yaml)
| SCSegamba | [scsegamba](configs/scsegamba.yaml)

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
python main.py -c <model_config> --dataset <dataset_name>  --loss <loss_name>
```

**Examples**
```sh
# Default run (uses DeepLabV3 on DeepCrack)
python main.py 

# Train ResUNet on DeepCrack with Dice loss
python main.py -c resunet.yaml --dataset deepcrack --loss dice

# Train DeepLabV3 on CrackTree with Dice loss
python main.py -c deeplabv3.yaml --dataset cracktree --loss dice
```


## Release History
* 0.1
    * Work in progress

## License
See ``LICENSE`` for more information.



