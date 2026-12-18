from pathlib import Path
import copy

import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "visa"
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Resize the full board rather than cropping its edges
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class VisADataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        with Image.open(DATA / row["image"]) as img:
            x = transform(img.convert("RGB"))

        return x, int(row["target"])

def make_backbone():
    model = resnet18(
        weights=ResNet18_Weights.IMAGENET1K_V1
    )

    # Replace the original 1,000-class head
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.eval()
    return model.to(DEVICE)

def extract_features(df, backbone):
    loader = DataLoader(
        VisADataset(df),
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    features, labels = [], []

    with torch.inference_mode():
        for images, targets in loader:
            features.append(backbone(images.to(DEVICE)).cpu())
            labels.append(targets)

    # Concatenation outside inference_mode gives ordinary tensors
    return torch.cat(features), torch.cat(labels)

def main():
    torch.manual_seed(42)
    print("Feature extraction device:", DEVICE)

    df = pd.read_csv(DATA / "manifest.csv")
    backbone = make_backbone()

    X_train, y_train = extract_features(
        df[df["split"] == "train"], backbone
    )

    X_val, y_val = extract_features(
        df[df["split"] == "val"], backbone
    )

    print("Training feature shape:", X_train.shape)

    # Weight the minority class more heavily
    counts = torch.bincount(y_train, minlength=2).float()
    weights = len(y_train) / (2 * counts)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_f1, best_state = -1.0, None

    for lr in [0.001, 0.01]:
        torch.manual_seed(42)

        # Train only this lightweight head on CPU
        head = nn.Linear(512, 2)
        optimizer = torch.optim.Adam(
            head.parameters(), lr=lr
        )

        for epoch in range(20):
            head.train()
            optimizer.zero_grad()

            logits = head(X_train)
            loss = criterion(logits, y_train)

            loss.backward()
            optimizer.step()

            head.eval()

            with torch.no_grad():
                pred = head(X_val).argmax(dim=1)

            score = f1_score(
                y_val.numpy(),
                pred.numpy(),
                average="macro"
            )

            print(
                f"LR={lr} epoch={epoch+1} "
                f"loss={loss.item():.4f} "
                f"val_F1={score:.4f}"
            )

            if score > best_f1:
                best_f1 = score
                best_state = copy.deepcopy(head.state_dict())

    torch.save(
        best_state,
        ROOT / "models" / "resnet18_head.pt"
    )

    print("Best validation macro-F1:", best_f1)

if __name__ == "__main__":
    main()
