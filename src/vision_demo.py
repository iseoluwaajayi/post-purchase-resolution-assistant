import gradio as gr
import joblib
import torch
from torch import nn

from src.retrieve import load_policies, retrieve
from src.train_svm import hog_features
from src.train_resnet import ROOT, DEVICE, make_backbone, transform

policies = load_policies()

svm = joblib.load(ROOT / "models" / "hog_svm.joblib")

backbone = make_backbone()
head = nn.Linear(512, 2)
head.load_state_dict(
    torch.load(
        ROOT / "models" / "resnet18_head.pt",
        map_location="cpu",
        weights_only=True
    )
)
head.eval()

labels = {0: "normal", 1: "anomaly"}

def respond(question, market, lang, photo):
    evidence = {"image_provided": photo is not None}

    if photo is not None:
        svm_pred = svm.predict(
            hog_features(photo).reshape(1, -1)
        )[0]

        x = transform(
            photo.convert("RGB")
        ).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            features = backbone(x).cpu()
            dl_pred = head(features).argmax(dim=1).item()

        evidence.update({
            "HOG + SVM": labels[int(svm_pred)],
            "ResNet18": labels[dl_pred],
            "limitation": (
                "Trained on PCB2 lab images. "
                "Not proof of actual speaker damage "
                "or warranty eligibility."
            )
        })

    hits = retrieve(question, market, lang, policies)

    retrieved = [
        {
            "policy_id": doc["policy_id"],
            "text": doc["text"],
            "bm25_score": round(score, 3)
        }
        for doc, score in hits
    ]

    return evidence, retrieved

demo = gr.Interface(
    fn=respond,
    inputs=[
        gr.Textbox(label="Customer question"),
        gr.Dropdown(["FR", "UK"], value="FR", label="Marketplace"),
        gr.Dropdown(["en", "fr"], value="en", label="Language"),
        gr.Image(type="pil", label="Optional photo (PCB2 demo images)")
    ],
    outputs=[
        gr.JSON(label="Visual evidence"),
        gr.JSON(label="Retrieved policies")
    ],
    title="Post-Purchase Resolution Assistant",
    description="Day 2: visual classification and policy retrieval."
)

if __name__ == "__main__":
    demo.launch(share=False)
