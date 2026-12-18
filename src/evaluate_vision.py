import joblib
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix
)

from src.train_svm import extract_features as extract_hog
from src.train_resnet import (
    ROOT, DATA, make_backbone,
    extract_features as extract_resnet
)

def main():
    df = pd.read_csv(DATA / "manifest.csv")
    test = df[df["split"] == "test"].reset_index(drop=True)

    # Traditional ML classifier
    svm = joblib.load(ROOT / "models" / "hog_svm.joblib")
    X_hog, y_test = extract_hog(test)
    svm_pred = svm.predict(X_hog)

    # Deep learning classifier
    backbone = make_backbone()
    X_resnet, y_resnet = extract_resnet(test, backbone)

    assert (y_test == y_resnet.numpy()).all()

    head = nn.Linear(512, 2)
    head.load_state_dict(
        torch.load(
            ROOT / "models" / "resnet18_head.pt",
            map_location="cpu",
            weights_only=True
        )
    )
    head.eval()

    with torch.no_grad():
        resnet_pred = head(X_resnet).argmax(dim=1).numpy()

    results = []

    for name, pred in [
        ("HOG + SVM", svm_pred),
        ("Frozen ResNet18 + Linear", resnet_pred)
    ]:
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(
                y_test, pred, average="macro"
            ),
            "anomaly_recall": recall_score(
                y_test, pred, pos_label=1
            )
        })

        print(name)
        print(confusion_matrix(y_test, pred, labels=[0, 1]))

    results = pd.DataFrame(results)
    print(results.to_string(index=False))
    results.to_csv(ROOT / "eval" / "vision_results.csv", index=False)

    # Save individual predictions for later error analysis
    test["svm_pred"] = svm_pred
    test["resnet_pred"] = resnet_pred

    test[["image", "target", "svm_pred", "resnet_pred"]].to_csv(
        ROOT / "eval" / "vision_predictions.csv",
        index=False
    )

if __name__ == "__main__":
    main()
