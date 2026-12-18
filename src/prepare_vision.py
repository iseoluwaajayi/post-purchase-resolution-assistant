import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "visa"
SEED = 42

df = pd.read_csv(DATA / "2cls_highshot.csv")
df = df[df["object"] == "pcb2"].copy()

# Both models use the same label convention
df["target"] = df["label"].map({
    "normal": 0,
    "anomaly": 1
})

assert df["target"].notna().all()
assert set(df["split"]) == {"train", "test"}

# Inspect image sizes, check integrity and detect duplicates
sizes, hashes = [], []

for relative_path in df["image"]:
    path = DATA / relative_path

    with Image.open(path) as img:
        sizes.append(img.size)
        img.verify()

    hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())

df["width"] = [s[0] for s in sizes]
df["height"] = [s[1] for s in sizes]
df["hash"] = hashes

print("Dataset size:", len(df))
print("\nImage dimensions:")
print(df[["width", "height"]].describe())

print("\nOfficial split:")
print(pd.crosstab(df["split"], df["label"]))

duplicates = df[df["hash"].duplicated(keep=False)]

if not duplicates.empty:
    print("Duplicate images detected:")
    print(duplicates[["image", "split", "label"]])
    raise ValueError("Check duplicates before continuing.")

# Keep the original test split unchanged
official_train = df[df["split"] == "train"].copy()
test = df[df["split"] == "test"].copy()

train, val = train_test_split(
    official_train,
    test_size=0.20,
    random_state=SEED,
    stratify=official_train["target"]
)

train = train.assign(split="train")
val = val.assign(split="val")

manifest = pd.concat([train, val, test], ignore_index=True)
manifest.to_csv(DATA / "manifest.csv", index=False)

print("\nFinal split:")
counts = pd.crosstab(manifest["split"], manifest["label"])
print(counts)

counts.to_csv(ROOT / "eval" / "vision_split_counts.csv")

# Visualise examples from the training set only
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for row, label in enumerate(["normal", "anomaly"]):
    samples = train[train["label"] == label].sample(
        4, random_state=SEED
    )

    for col, (_, sample) in enumerate(samples.iterrows()):
        with Image.open(DATA / sample["image"]) as img:
            axes[row, col].imshow(img.convert("RGB"))

        axes[row, col].set_title(label)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig(ROOT / "eval" / "vision_training_samples.png", dpi=150)
plt.close()
