# Contributing to CrackSeg

Thank you for your interest in contributing to CrackSeg! This guide will help you get started with development.

## Quick Start to Developing on CrackSeg

Before diving into the code, you should first take the time to make sure you have an environment where you can run CrackSeg as a developer. You will need the CrackSeg codebase, Python environment, and dependencies. Once you've got all of that in place you can make sure that you have a working development system by running the unit tests.

## The CrackSeg Codebase

In order to contribute to CrackSeg you'll need to have a GitHub account. Once you have your account, fork the repository, and clone it onto your local machine. The [GitHub docs have a good explanation](https://help.github.com/articles/fork-a-repo) of how to do all of this.

```sh
git clone https://github.com/yourusername/CrackSeg.git
cd CrackSeg
```

## Python Environment

CrackSeg is built with Python 3.10 and PyTorch

### Setting Up with Conda

Create and activate the conda environment:

```sh
conda env create -f environment.yml
conda activate crackseg
```

This will install all required dependencies including PyTorch, torchvision, segmentation-models-pytorch, and other requirements.

## Testing
CrackSeg uses pytest to run unit tests. The tests automatically discover all models from your config files and validate that they build and run correctly on a dummy tensor. 

```sh
# Install pytest
pip install pytest

# Run all model tests
pytest test_models.py -v
```

**Expected Output:**

If the test passes, the output should be the following:

```
test_models.py::test_model_forward_on_cpu[ResUnet-model_args0] PASSED     [ 10%]
test_models.py::test_model_forward_on_cpu[DeepLabV3-model_args1] PASSED   [ 20%]
test_models.py::test_model_forward_on_cpu[SegFormer-model_args2] PASSED   [ 30%]
test_models.py::test_model_forward_on_cpu[DPT-model_args3] PASSED         [ 40%]
test_models.py::test_model_forward_on_cpu[CrackFormerII-model_args4] PASSED [ 50%]
...
======================== 10 passed in 45.2s ========================
```

### Code Formatting

We use Ruff for linting and formatting. Install it with:
```sh
pip install ruff
```

Before opening a PR, make sure your changes pass all Ruff linting and formatting checks:

```sh
# Check lint and formatting
make lint

# Apply fixes
make lint-fix
```
