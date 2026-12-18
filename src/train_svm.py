from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "visa"

def hog_features(img):
    img = img.convert("L").resize((128, 128))
    return hog(
        np.asarray(img),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

def extract_features(df):
    features = []

    for relative_path in df["image"]:
        with Image.open(DATA / relative_path) as img:
            features.append(hog_features(img))

    return np.stack(features), df["target"].to_numpy()

def main():
    df = pd.read_csv(DATA / "manifest.csv")

    X_train, y_train = extract_features(df[df["split"] == "train"])
    X_val, y_val = extract_features(df[df["split"] == "val"])

    print("Training feature shape:", X_train.shape)

    best_model, best_f1 = None, -1.0

    # Small hyperparameter search on validation set only
    for C in [0.01, 0.1, 1.0]:
        model = make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=C,
                class_weight="balanced",
                random_state=42,
                max_iter=5000
            )
        )

        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = f1_score(y_val, pred, average="macro")

        print(f"C={C}: validation macro-F1={score:.4f}")

        if score > best_f1:
            best_model, best_f1 = model, score

    joblib.dump(best_model, ROOT / "models" / "hog_svm.joblib")
    print("Best validation macro-F1:", best_f1)

if __name__ == "__main__":
    main()
