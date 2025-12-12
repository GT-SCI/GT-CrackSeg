# Dataset Setup & Usage

## Directory Structure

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

- If you'd like to use a different structure, see the instructions in [Alternative Directory Structure](#alternative-directory-structure).

---

## Configuring a custom config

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

## Alternative Directory Structure
If your subdirectories have different names, update [dataset loader](https://github.com/GT-SCI/CrackSeg/blob/master/datasets/base_dataset.py#L25) accordingly.

For example, if your annotation masks are stored in a `mask` directory instead of `anno`:
```python
# Original
self.anno_folder = os.path.join(dataset_path, split, 'anno')

# Updated
self.anno_folder = os.path.join(dataset_path, split, 'mask')
