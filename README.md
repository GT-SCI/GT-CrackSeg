# CrackSeg

> A flexible and configurable PyTorch framework for training and evaluating deep learning models for crack segmentation.

[![NPM Version][npm-image]][npm-url]
[![Downloads Stats][npm-downloads]][npm-url]

This repository provides a clean, reproducible pipeline for binary semantic segmentation of architectural cracks using [PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch). It includes a ResUNet model, a configurable YAML setup, dataset & loss factories, a training loop with validation and checkpointing, and a test script that restores the best checkpoint and writes resulting images/metrics.
![](header.png)

## Installation

*Requirements:*

PypI:

```sh
$ pip install
```

Latest Github version:

```sh
$ pip install
```

## Usage example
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
