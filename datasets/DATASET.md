# DATASET.md — CrackSeg Setup & Usage

This guide shows how to format your dataset when using the CrackSeg Library, including folder layout, config changes, sanity checks, and handy code snippets.

---

## 1) Folder layout 

The loader in `datasets/base_dataset.py` expects the following layout:

```
data/
  Name/
    Train/
      img/    # images
      anno/   # masks/labels
    Val/
      img/
      anno/
    Test/
      img/
      anno/
```

**Notes**
- If your folder is named something different than above, either rename it to `img`/`anno` or update the code to point to your actual folder name (see Section 4).

---

## 2) Point the config to your dataset 

Open the config (`test.yaml`) used by `main.py` and set:

```yaml
# Example with Cracktree
dataset:
  cracktree:
    cls_name: "CrackDataset"
    name: "CrackTree"
    root: "data"
    args:
      {}
```

This makes the dataset path resolve to `data/<dataset_name>/<Split>/<Subfolder>`.

---

## 3) Sanity check your folders

Run this to verify the required folders exist:

```
python - <<'PY'
import os
paths = [
    'data/<dataset_name>/Train/img',
    'data/<dataset_name>/Train/anno',
    'data/<dataset_name>/Test/img',
    'data/<dataset_name>/Test/anno',
    'data/<dataset_name>/Val/img',
    'data/<dataset_name>/Val/anno',
]
for p in paths:
    print(p, 'OK' if os.path.isdir(p) else 'MISSING')
PY
```
**Notes**
- Replace the `<dataset_name>` with the name of your dataset
- If anything is `MISSING`, fix the paths or adjust the code in Section 4.

---

## 4) Code changes (if your layout differs)

### 4.1 Accept different folder names
If your folders have different names and you wish to keep that:

Example with `anno`
```
self.anno_folder = os.path.join(dataset_path, split, 'anno')
```
To
```
self.anno_folder = os.path.join(dataset_path, split, '<alt_folder_name>')
```

---


## 5) Example YAML snippet (dataset)

```yaml
dataset:
  root: "data"
  name: "Crack500"
```
