# Dataset Setup & Usage

## 1. Directory Structure

The [dataset loader](datasets/base_dataset.py) expects the following directory layout:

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

- If you'd like to use a different structure, see the instructions in [Section 4](#4-alternative-directory-structure).

## 2. Supported Datasets

| Dataset   | Example Usage         |
|-----------|-----------------------|
| DeepCrack | `--dataset deepcrack` |
| TUT       | `--dataset tut`       |
| Khanhha   | `--dataset khanhha`   |
| CrackTree | `--dataset cracktree` |

Select a dataset using the `--dataset` flag:
```sh
python -m main -c resunet.yml --dataset deepcrack
````
---

## 3. If configuring a custom config, point it to the dataset 

Set the dataset in the model configuration file:

```yml
# Example with CrackTree

dataset:
  cracktree:
    cls_name: "CrackDataset"
    name: "CrackTree"        # dataset name
    root: "data"
    args: {}
```

This maps the dataset path to `data/<dataset_name>/<Split>/<Subfolder>`  
For example: `data/CrackTree/Train/img/`

---

## 4. Alternative Directory Structure
If your subdirectories have different names, update [dataset loader](https://github.com/GT-SCI/CrackSeg/blob/master/datasets/base_dataset.py#L25) accordingly.

For example, if your annotation masks are stored in a `mask` directory instead of `anno`:
```python
# Original
self.anno_folder = os.path.join(dataset_path, split, 'anno')

# Updated
self.anno_folder = os.path.join(dataset_path, split, 'mask')
