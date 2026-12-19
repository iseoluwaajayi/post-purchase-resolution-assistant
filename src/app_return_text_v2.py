import gradio as gr

from src.app_return_v2 import respond
from src.extract_return_facts import extract_return_facts
from src.local_llm import LocalLLM

TO_CHOICE = {True: "Yes", False: "No", None: "Unknown"}

def make_demo(llm):
    def answer(question, market, lang, photo):
        try:
            facts, evidence = extract_return_facts(llm, question)
        except ValueError as exc:
            message = (
                "I couldn't extract the facts reliably. Please restate them "
                "or use the structured form."
                if lang == "en" else
                "Je n’ai pas pu identifier les faits de façon fiable. "
                "Merci de les reformuler ou d’utiliser le formulaire."
            )
            return "clarify", "", message, {"extraction_error": str(exc)}

        smoke, heat = facts["smoke"], facts["overheating"]
        if smoke is True or heat is True:
            hazard = True
        elif smoke is False and heat is False:
            hazard = False
        else:
            hazard = None

        age = facts["purchase_age_days"]
        route, policy_id, message, photo_info = respond(
            market,
            lang,
            "" if age is None else str(age),
            TO_CHOICE[facts["unused"]],
            TO_CHOICE[facts["original_packaging"]],
            TO_CHOICE[hazard],
            photo,
        )
        return route, policy_id, message, {
            "extracted_facts": evidence,
            "photo": photo_info,
        }

    return gr.Interface(
        fn=answer,
        inputs=[
            gr.Textbox(label="Return question (English or French)"),
            gr.Dropdown(["FR", "UK"], value="FR", label="Purchase marketplace"),
            gr.Dropdown(["en", "fr"], value="en", label="Answer language"),
            gr.Image(type="pil", label="Optional photo (not analysed)"),
        ],
        outputs=[
            gr.Textbox(label="Route"),
            gr.Textbox(label="Policy ID"),
            gr.Textbox(label="Answer"),
            gr.JSON(label="Facts and evidence"),
        ],
        title="Return Checker V2 — Free Text",
        description="Local return-only demo using fictional policies.",
    )

if __name__ == "__main__":
    llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")
    make_demo(llm).launch(share=False)
