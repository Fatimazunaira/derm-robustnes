# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T13:05:43.458449Z","iopub.execute_input":"2026-08-05T13:05:43.458717Z","iopub.status.idle":"2026-08-05T13:05:45.178052Z","shell.execute_reply.started":"2026-08-05T13:05:43.458691Z","shell.execute_reply":"2026-08-05T13:05:45.177151Z"}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os


# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T13:06:32.597925Z","iopub.execute_input":"2026-08-05T13:06:32.598281Z","iopub.status.idle":"2026-08-05T13:06:33.888006Z","shell.execute_reply.started":"2026-08-05T13:06:32.598249Z","shell.execute_reply":"2026-08-05T13:06:33.887081Z"}}
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('/kaggle/input/datasets/fatimazunaira/ham10000/HAM10000/HAM10000_metadata')

print(f"Total images: {len(df)}")
print(f"Unique lesion_id: {df['lesion_id'].nunique()}")
print(f"Images per lesion (value counts):")
print(df.groupby('lesion_id').size().value_counts().head(10))

# How many lesions have >1 image?
multi = df.groupby('lesion_id').size()
print(f"\nLesions with >1 image: {(multi > 1).sum()}")
print(f"Lesions with exactly 1 image: {(multi == 1).sum()}")

# Get unique lesions with their diagnosis
lesion_df = df.groupby('lesion_id').agg(
    dx=('dx', 'first')
).reset_index()

print(f"\nUnique lesions: {len(lesion_df)}")
print(lesion_df['dx'].value_counts())

# Step 1: split unique lesions into train (80%) and temp (20%)
train_lesions, temp_lesions = train_test_split(
    lesion_df['lesion_id'],
    test_size=0.20,
    stratify=lesion_df['dx'],
    random_state=42
)

# Step 2: split temp evenly into val (10%) and test (10%)
val_lesions, test_lesions = train_test_split(
    temp_lesions,
    test_size=0.50,
    stratify=lesion_df.loc[
        lesion_df['lesion_id'].isin(temp_lesions), 'dx'
    ],
    random_state=42
)

# Map back to all images
df['split'] = 'train'
df.loc[df['lesion_id'].isin(val_lesions),  'split'] = 'val'
df.loc[df['lesion_id'].isin(test_lesions), 'split'] = 'test'

# Verify — print counts per split
print("\n=== SPLIT COUNTS ===")
print(df['split'].value_counts())
print("\n=== CLASS DISTRIBUTION PER SPLIT ===")
print(df.groupby(['split', 'dx']).size().unstack(fill_value=0))

# Save, always load it
df.to_csv('/kaggle/working/HAM10000_split.csv', index=False)
print("\nSaved to ham10000/data/HAM10000_split.csv")

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T13:45:08.798281Z","iopub.execute_input":"2026-08-05T13:45:08.798638Z","iopub.status.idle":"2026-08-05T13:45:08.810960Z","shell.execute_reply.started":"2026-08-05T13:45:08.798601Z","shell.execute_reply":"2026-08-05T13:45:08.809312Z"}}
import pandas as pd

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


# 1. Get counts mapped to the exact class order
counts_series = df["dx"].value_counts().reindex(CLASS_ORDER, fill_value=0)

# 2. Extract the numeric array for your CLASS_COUNTS variable
CLASS_COUNTS = counts_series.values

# 3. Print the class name and its count
for name, count in counts_series.items():
    print(f"{name}: {count}")


# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T07:31:09.441040Z","iopub.execute_input":"2026-08-05T07:31:09.441358Z","iopub.status.idle":"2026-08-05T07:31:09.450815Z","shell.execute_reply.started":"2026-08-05T07:31:09.441332Z","shell.execute_reply":"2026-08-05T07:31:09.449482Z"}}
df["split"].value_counts()

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T07:31:10.456346Z","iopub.execute_input":"2026-08-05T07:31:10.456723Z","iopub.status.idle":"2026-08-05T07:31:10.489624Z","shell.execute_reply.started":"2026-08-05T07:31:10.456695Z","shell.execute_reply":"2026-08-05T07:31:10.488590Z"}}
df.value_counts().sum()

# %% [code] {"execution":{"iopub.status.busy":"2026-08-05T13:08:20.115289Z","iopub.execute_input":"2026-08-05T13:08:20.115676Z","iopub.status.idle":"2026-08-05T13:08:20.262336Z","shell.execute_reply.started":"2026-08-05T13:08:20.115639Z","shell.execute_reply":"2026-08-05T13:08:20.261304Z"}}
SPLITS_DIR = "/kaggle/working/splits"
os.makedirs(SPLITS_DIR, exist_ok=True)

full_df = pd.read_csv("/kaggle/working/HAM10000_split.csv")
print("Columns:", full_df.columns.tolist())
print("Unique values in 'split':", full_df["split"].unique())
print("Row counts per split:\n", full_df["split"].value_counts())

# Map common naming variants to a standard set — edit this if your labels differ
split_map_candidates = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}

def normalize_split_label(x):
    x_clean = str(x).strip().lower()
    if x_clean not in split_map_candidates:
        raise ValueError(f"Unrecognized split label: '{x}'. "
                          f"Update split_map_candidates to handle it.")
    return split_map_candidates[x_clean]

full_df["_split_norm"] = full_df["split"].apply(normalize_split_label)

train_df = full_df[full_df["_split_norm"] == "train"].drop(columns=["_split_norm"]).reset_index(drop=True)
val_df   = full_df[full_df["_split_norm"] == "val"].drop(columns=["_split_norm"]).reset_index(drop=True)
test_df  = full_df[full_df["_split_norm"] == "test"].drop(columns=["_split_norm"]).reset_index(drop=True)

print(f"\ntrain={len(train_df)}  val={len(val_df)}  test={len(test_df)}  "
      f"(total={len(train_df)+len(val_df)+len(test_df)})")

# --- Leakage verification before trusting/saving anything ---
assert "image_id" in full_df.columns, f"No image_id column. Columns: {full_df.columns.tolist()}"

assert set(train_df["image_id"]) & set(val_df["image_id"]) == set(), "image_id leak: train/val!"
assert set(train_df["image_id"]) & set(test_df["image_id"]) == set(), "image_id leak: train/test!"
assert set(val_df["image_id"])   & set(test_df["image_id"]) == set(), "image_id leak: val/test!"
print("\nimage_id overlap check: PASSED (zero overlap across all pairs)")

if "lesion_id" in full_df.columns:
    train_lesions = set(train_df["lesion_id"])
    val_lesions   = set(val_df["lesion_id"])
    test_lesions  = set(test_df["lesion_id"])

    tv_leak = train_lesions & val_lesions
    tt_leak = train_lesions & test_lesions
    vt_leak = val_lesions & test_lesions

    print(f"lesion_id overlap — train/val: {len(tv_leak)}  "
          f"train/test: {len(tt_leak)}  val/test: {len(vt_leak)}")

    assert len(tv_leak) == 0, f"lesion_id leak train/val: {len(tv_leak)} lesions"
    assert len(tt_leak) == 0, f"lesion_id leak train/test: {len(tt_leak)} lesions"
    assert len(vt_leak) == 0, f"lesion_id leak val/test: {len(vt_leak)} lesions"
    print("lesion_id overlap check: PASSED (zero overlap across all pairs)")
else:
    print("No lesion_id column found in source CSV — skipping lesion-level check.")

# --- Save ---
train_df.to_csv(f"{SPLITS_DIR}/train.csv", index=False)
val_df.to_csv(f"{SPLITS_DIR}/val.csv", index=False)
test_df.to_csv(f"{SPLITS_DIR}/test.csv", index=False)
print(f"\nSaved train.csv / val.csv / test.csv to {SPLITS_DIR}/")

# --- Reload-from-disk re-verification (catches any write/read corruption) ---
reload_train = pd.read_csv(f"{SPLITS_DIR}/train.csv")
reload_val   = pd.read_csv(f"{SPLITS_DIR}/val.csv")
reload_test  = pd.read_csv(f"{SPLITS_DIR}/test.csv")

assert set(reload_train["image_id"]) & set(reload_test["image_id"]) == set()
assert set(reload_val["image_id"])   & set(reload_test["image_id"]) == set()
assert set(reload_train["image_id"]) & set(reload_val["image_id"])  == set()
print("Reload-from-disk verification: PASSED. These CSVs are safe to use for Week 5/6.")

# %% [code]

