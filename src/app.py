import gradio as gr

from src.rag import RAGEngine
from src.vision_demo import respond as vision_respond

engine = RAGEngine()

def assistant(question, market, lang, photo):
    evidence = None

    if photo is not None:
        evidence, _ = vision_respond(
            question, market, lang, photo
        )

    result = engine.answer(
        question, market, lang, "routed",
        photo_evidence=evidence
    )

    return (
        evidence or {"image_provided": False},
        result["route"],
        result["answer"],
        result["policy_id"]
    )

demo = gr.Interface(
    fn=assistant,
    inputs=[
        gr.Textbox(label="Customer question"),
        gr.Dropdown(["FR", "UK"], value="FR", label="Marketplace"),
        gr.Dropdown(["en", "fr"], value="en", label="Language"),
        gr.Image(type="pil", label="Optional PCB2 demo photo")
    ],
    outputs=[
        gr.JSON(label="Image evidence"),
        gr.Textbox(label="Recommended resolution"),
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Policy reference")
    ],
    title="Multilingual Post-Purchase Resolution Assistant",
    description="Independent educational demo using fictional policies."
)

if __name__ == "__main__":
    demo.launch(share=False)
