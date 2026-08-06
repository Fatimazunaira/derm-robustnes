
# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:06:53.963014Z","iopub.execute_input":"2026-08-04T05:06:53.963413Z","iopub.status.idle":"2026-08-04T05:07:03.076137Z","shell.execute_reply.started":"2026-08-04T05:06:53.963349Z","shell.execute_reply":"2026-08-04T05:07:03.074405Z"}}
import os
import cv2
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import albumentations as A
 
from PIL import Image
 
# ---- EDIT THESE PATHS TO MATCH YOUR KAGGLE SETUP ----
IMG_DIR_1 = "/kaggle/input/datasets/fatimazunaira/ham10000/HAM10000/HAM10000_images_part_1"
IMG_DIR_2 = "/kaggle/input/datasets/fatimazunaira/ham10000/HAM10000/HAM10000_images_part_2"
TEST_CSV = "/kaggle/input/datasets/fatimazunaira/test-csv/test.csv"        # from Week 2 patient-wise split
# -------------------------------------------------------
 
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMG_SIZE = 224
 
 
def build_image_path_lookup(dir1=IMG_DIR_1, dir2=IMG_DIR_2, ext=".jpg"):
    """HAM10000 images are split across two folders (part_1 / part_2).
    Build image_id -> full_path once."""
    lookup = {}
    for d in (dir1, dir2):
        for fname in os.listdir(d):
            if fname.endswith(ext):
                lookup[fname[:-len(ext)]] = os.path.join(d, fname)
    return lookup
 
 
IMAGE_PATH_LOOKUP = build_image_path_lookup()
print(f"Indexed {len(IMAGE_PATH_LOOKUP)} images across both folders")
 

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:07:03.079042Z","iopub.execute_input":"2026-08-04T05:07:03.079661Z","iopub.status.idle":"2026-08-04T05:07:03.093960Z","shell.execute_reply.started":"2026-08-04T05:07:03.079622Z","shell.execute_reply":"2026-08-04T05:07:03.092966Z"}}
def get_corruption(name, severity):
    """severity: 1 (mild) to 5 (severe). Returns an albumentations transform.
    All params are fixed single values (not random ranges) so severity is
    reproducible and strictly monotonic — required for clean degradation
    curves in Week 5. Uses the albumentations >=2.0 API (var_limit,
    quality_lower/upper, and old CoarseDropout args are deprecated/ignored
    in 2.x — check `import albumentations; albumentations.__version__` on
    your Kaggle kernel; if you're on <2.0, ping me and I'll give you the
    old-API version instead)."""
    s = severity - 1  # 0-indexed
 
    if name == "gaussian_blur":
        # sigma controls blur strength directly; blur_limit=0 lets kernel size
        # auto-derive from sigma. Old fixed-kernel version barely changed
        # anything across severities because sigma was still randomized.
        sigmas = [0.5, 1.5, 3.0, 5.0, 8.0]
        sig = sigmas[s]
        return A.GaussianBlur(blur_limit=0, sigma_limit=(sig, sig), p=1.0)
 
    elif name == "gaussian_noise":
        # std_range is fraction of the 0-1 normalized image; widened + fixed
        # per severity (old var_limit ranges were silently ignored on newer
        # albumentations, so severities all looked the same)
        std_vals = [0.03, 0.08, 0.15, 0.25, 0.4]
        v = std_vals[s]
        return A.GaussNoise(std_range=(v, v), mean_range=(0.0, 0.0), p=1.0)
 
    elif name == "brightness":
        # FIXED (not random-signed) darkening shift — old version randomly went
        # brighter OR darker at every severity, so the degradation curve was noisy
        # instead of monotonic. Always darkens now, growing stronger with severity.
        limits = [0.05, 0.12, 0.22, 0.32, 0.45]
        b = limits[s]
        return A.RandomBrightnessContrast(brightness_limit=(-b, -b), contrast_limit=0.0, p=1.0)
 
    elif name == "contrast":
        limits = [0.05, 0.1, 0.2, 0.3, 0.4]
        c = limits[s]
        return A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=(-c, -c), p=1.0)
 
    elif name == "jpeg":
        # quality_range replaces quality_lower/quality_upper in 2.x (those
        # old kwargs were silently ignored, so every severity used the
        # default near-lossless quality — that's why sev5 showed no blocking)
        qualities = [70, 50, 30, 15, 5]
        q = qualities[s]
        return A.ImageCompression(quality_range=(q, q), p=1.0)
 
    elif name == "rotation":
        degrees = [5, 10, 20, 30, 45]
        return A.Rotate(limit=(degrees[s], degrees[s]), border_mode=cv2.BORDER_CONSTANT, p=1.0)
 
    elif name == "occlusion":
        # num_holes_range / hole_height_range / hole_width_range / fill
        # replace the old max_holes/min_holes/fill_value kwargs in 2.x
        hole_sizes = [16, 24, 32, 48, 64]
        hs = hole_sizes[s]
        return A.CoarseDropout(num_holes_range=(1, 1),
                                hole_height_range=(hs, hs),
                                hole_width_range=(hs, hs),
                                fill=0, p=1.0)
    else:
        raise ValueError(f"Unknown corruption: {name}")
 
 
CORRUPTION_TYPES = ["gaussian_blur", "gaussian_noise", "brightness",
                     "contrast", "jpeg", "rotation", "occlusion"]
SEVERITIES = [1, 2, 3, 4, 5]


# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:07:03.094966Z","iopub.execute_input":"2026-08-04T05:07:03.095230Z","iopub.status.idle":"2026-08-04T05:07:03.140949Z","shell.execute_reply.started":"2026-08-04T05:07:03.095204Z","shell.execute_reply":"2026-08-04T05:07:03.139991Z"}}
def load_and_resize(image_id, path_lookup, size=IMG_SIZE):
    img_path = path_lookup[image_id]
    image = np.array(Image.open(img_path).convert("RGB"))
    image = cv2.resize(image, (size, size))
    return image
 
 
def apply_corruption(image, corruption_name, severity):
    if severity == 0:
        return image
    transform = get_corruption(corruption_name, severity)
    return transform(image=image)["image"]
 


# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:07:03.142810Z","iopub.execute_input":"2026-08-04T05:07:03.143216Z","iopub.status.idle":"2026-08-04T05:07:03.176579Z","shell.execute_reply.started":"2026-08-04T05:07:03.143172Z","shell.execute_reply":"2026-08-04T05:07:03.175110Z"}}
def plot_corruption_grid(sample_image, corruption_types=CORRUPTION_TYPES,
                          severities=SEVERITIES, save_path="week4_corruption_grid.png"):
    n_rows = len(corruption_types)
    n_cols = len(severities) + 1  # +1 for clean
 
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.2 * n_rows))
 
    for row, c_name in enumerate(corruption_types):
        axes[row, 0].imshow(sample_image)
        axes[row, 0].set_title("clean" if row == 0 else "", fontsize=10)
        axes[row, 0].set_ylabel(c_name, fontsize=9, rotation=90, labelpad=15)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
 
        for col, sev in enumerate(severities, start=1):
            corrupted = apply_corruption(sample_image.copy(), c_name, sev)
            axes[row, col].imshow(corrupted)
            if row == 0:
                axes[row, col].set_title(f"sev {sev}", fontsize=10)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
 
    plt.suptitle("Week 4 — Corruption Suite Sanity Check\n(1 sample lesion, all types x severities)",
                  fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved grid to {save_path}")
 

def plot_per_class_sample_grid(test_df, path_lookup, class_names=CLASS_NAMES,
                                corruption_name="gaussian_noise", severity=3,
                                save_path="week4_per_class_sample_grid.png"):
    """One sample per lesion class, clean vs corrupted — checks the corruption
    behaves sensibly across different lesion appearances, not just one image."""
    fig, axes = plt.subplots(2, len(class_names), figsize=(2.2 * len(class_names), 4.4))
 
    for col, cls in enumerate(class_names):
        row = test_df[test_df["dx"] == cls] if "dx" in test_df.columns else None
        if row is None or len(row) == 0:
            # fallback: assumes label column is int-encoded matching class_names order
            row = test_df[test_df["label"] == class_names.index(cls)]
        image_id = row.iloc[0]["image_id"]
        img = load_and_resize(image_id, path_lookup)
        corrupted = apply_corruption(img.copy(), corruption_name, severity)
 
        axes[0, col].imshow(img)
        axes[0, col].set_title(cls, fontsize=10)
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
 
        axes[1, col].imshow(corrupted)
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
 
    axes[0, 0].set_ylabel("clean", fontsize=10)
    axes[1, 0].set_ylabel(f"{corruption_name}\n(sev {severity})", fontsize=10)
 
    plt.suptitle("Week 4 — One Sample per Lesion Class, Clean vs Corrupted", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved grid to {save_path}")
 

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:07:03.177816Z","iopub.execute_input":"2026-08-04T05:07:03.178202Z","iopub.status.idle":"2026-08-04T05:07:03.219280Z","shell.execute_reply.started":"2026-08-04T05:07:03.178165Z","shell.execute_reply":"2026-08-04T05:07:03.217946Z"}}
week4_config = {
    "experiment": {
        "name": "week4_corruption_suite",
        "week": 4,
        "track": "robustness",
    },
    "dataset": {
        "name": "HAM10000",
        "split": "test",
        "split_ratio": "70/15/15",
        "split_level": "lesion",
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
    },
    "corruptions": {
        "types": CORRUPTION_TYPES,
        "severities": SEVERITIES,
        "params": {
            "gaussian_blur": {"sigma_values": [0.5, 1.5, 3.0, 5.0, 8.0]},
            "gaussian_noise": {"std_values": [0.03, 0.08, 0.15, 0.25, 0.4]},
            "brightness": {"limits": [0.05, 0.12, 0.22, 0.32, 0.45], "direction": "always_darken"},
            "contrast": {"limits": [0.05, 0.1, 0.2, 0.3, 0.4], "direction": "always_reduce"},
            "jpeg": {"qualities": [70, 50, 30, 15, 5]},
            "rotation": {"degrees": [5, 10, 20, 30, 45]},
            "occlusion": {"hole_sizes": [16, 24, 32, 48, 64]},
        },
        "albumentations_api": "2.x (uses sigma_limit, std_range, quality_range, num_holes_range — not the deprecated var_limit/quality_lower/max_holes kwargs)",
    },
    "outputs": {
        "corruption_grid": "week4_corruption_grid.png",
        "per_class_grid": "week4_per_class_sample_grid.png",
    },
    "status": "corruption suite built and visually sanity-checked; no model evaluation yet (Week 5)",
}
 
with open("week4_corruption_config.yaml", "w") as f:
    yaml.dump(week4_config, f, sort_keys=False, default_flow_style=False)
 
print(open("week4_corruption_config.yaml").read())

# %% [code] {"execution":{"iopub.status.busy":"2026-08-04T05:07:03.220489Z","iopub.execute_input":"2026-08-04T05:07:03.220966Z","iopub.status.idle":"2026-08-04T05:07:10.481425Z","shell.execute_reply.started":"2026-08-04T05:07:03.220879Z","shell.execute_reply":"2026-08-04T05:07:10.480128Z"}}
test_df = pd.read_csv(TEST_CSV)
 
sample_row = test_df.iloc[0]
sample_image = load_and_resize(sample_row["image_id"], IMAGE_PATH_LOOKUP)
 
plot_corruption_grid(sample_image)
plot_per_class_sample_grid(test_df, IMAGE_PATH_LOOKUP)
 
print("\nWeek 4 done: corruption suite defined, sanity-checked visually, config saved.")
