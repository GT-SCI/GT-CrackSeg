# CrackSeg

> A flexible and configurable PyTorch framework for training and evaluating deep learning models for crack segmentation.

This repository provides a clean, reproducible pipeline for binary semantic segmentation of architectural cracks using [PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch). It includes a various models (ResUNet, DeepLabV3, SegFormer), a configurable YAML setup, dataset & loss factories, a training loop with validation and checkpointing, and a test script that restores the best checkpoint and writes resulting images/metrics.
![](header.png)

## Installation


```sh
conda env create -f environment.yml
conda activate crackseg
```

## Supported Models & Configs

These are the currently supported models. Each model has its own standalone YAML config with consistent formatting. Use `--dataset` and `--loss` to select dataset and loss parameters from the config.

| Model | Config 
|---|---|
| ResUNet | [configs/resunet.yaml](configs/resunet.yaml) 
| DeepLabV3 | [configs/deeplabv3.yaml](configs/deeplabv3.yaml) 
| SegFormer | [configs/segformer.yaml](configs/segformer.yaml) 
| DPT | [configs/dpt.yaml](configs/dpt.yaml)
| CrackFormerII | [configs/crackformerii.yaml](configs/crackformerii.yaml)

## Dataset Requirement

Your dataset must follow this layout and pairing convention
```sh
{root}/{name}/
  Train/
    img/     # input images
    anno/    # binary masks
  Val/
    img/
    anno/
  Test/
    img/
    anno/
```
**Notes**
- See in detail in at [DATASET.md](datasets/DATASET.md)
## Usage example

```sh
# Typical format

python main.py -c <config_file> --dataset <dataset_name>  --loss <loss_name>

```
**Notes**

- Model is selected according to the config file and must be specified
- Dataset and loss are optional arguments defaulting to deepcrack and dice, respectively.

**Examples**
```sh
# ResUNet on Deepcrack with Diceloss
python main.py -c configs/resunet.yaml --dataset deepcrack --loss dice

# DeepLabV3 on Cracktree with Diceloss
python main.py  -c configs/deeplabv3.yaml --dataset cracktree --loss dice
```

Here is an example showing Original (Input), Ground Truth (Test), and Prediction (Fused): The fused map is the mean of the five side predictions, which is predicted at a certain threshold(0.38 in this case) to produce the final crack mask. Bottom row shows Sides 1–5 before fusion.

<img width="761" height="393" alt="image" src="https://github.com/user-attachments/assets/a99c3943-a2d4-413b-8b25-7209f1487164" />






## Release History

* 0.0.1
    * Work in progress

## Meta

Your Name – [@YourTwitter](https://twitter.com/dbader_org) – YourEmail@example.com

Distributed under the XYZ license. See ``LICENSE`` for more information.



<!-- Markdown link & img dfn's -->
[npm-image]: https://img.shields.io/npm/v/datadog-metrics.svg?style=flat-square
[npm-url]: https://npmjs.org/package/datadog-metrics
[npm-downloads]: https://img.shields.io/npm/dm/datadog-metrics.svg?style=flat-square
[travis-image]: https://img.shields.io/travis/dbader/node-datadog-metrics/master.svg?style=flat-square
[travis-url]: https://travis-ci.org/dbader/node-datadog-metrics
[wiki]: https://github.com/yourname/yourproject/wiki
