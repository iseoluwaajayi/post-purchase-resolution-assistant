import gradio as gr

from src.eligibility import check_return

FLAGS = {"Yes": True, "No": False, "Unknown": None}

MESSAGES = {
    "en": {
        "return": "The item qualifies under the {days}-day return policy.",
        "not_eligible": "The item does not meet the return conditions: it must be unused, in its original packaging, and within {days} days of purchase.",
        "clarify": "To check eligibility, please confirm: {missing}.",
        "escalate": "Stop using the speaker and contact support.",
    },
    "fr": {
        "return": "L’article remplit les conditions de retour dans le délai de {days} jours.",
        "not_eligible": "L’article ne remplit pas les conditions de retour : il doit être inutilisé, dans son emballage d’origine et retourné dans les {days} jours suivant l’achat.",
        "clarify": "Pour vérifier si le retour est possible, merci de préciser : {missing}.",
        "escalate": "Cessez d’utiliser l’enceinte et contactez l’assistance.",
    },
}

MISSING = {
    "en": ("how many days ago you bought it", "whether it is unused",
           "whether it is in its original packaging"),
    "fr": ("il y a combien de jours vous l’avez acheté", "s’il est inutilisé",
           "s’il est dans son emballage d’origine"),
}

def respond(market, lang, age_text, unused, packaging, hazard, photo):
    safety = FLAGS[hazard]
    age_text = (age_text or "").strip()

    # Don't delay escalation over a missing or malformed purchase date.
    if safety is True or not age_text:
        age = None
    elif age_text.isascii() and age_text.isdecimal():
        age = int(age_text)
    else:
        raise gr.Error("Enter the number of days as a whole number, or leave it blank.")

    u, p = FLAGS[unused], FLAGS[packaging]
    decision = check_return(market, age, u, p, smoke=safety)
    route = decision["route"]
    missing = "; ".join(
        name for name, value in zip(MISSING[lang], (age, u, p))
        if value is None
    )
    answer = MESSAGES[lang][route].format(
        days=decision.get("return_window_days"), missing=missing
    )

    return route, decision["policy_id"], answer, {
        "photo_attached": photo is not None,
        "used_in_decision": False,
    }

demo = gr.Interface(
    fn=respond,
    inputs=[
        gr.Dropdown(["FR", "UK"], value="FR", label="Purchase marketplace"),
        gr.Dropdown(["en", "fr"], value="en", label="Answer language"),
        gr.Textbox(label="Days since purchase (blank if unknown)"),
        gr.Dropdown(list(FLAGS), value="Unknown", label="Unused?"),
        gr.Dropdown(list(FLAGS), value="Unknown", label="Original packaging?"),
        gr.Dropdown(list(FLAGS), value="Unknown", label="Smoke or overheating?"),
        gr.Image(type="pil", label="Optional photo (not analysed in this demo)"),
    ],
    outputs=[
        gr.Textbox(label="Route"),
        gr.Textbox(label="Policy ID"),
        gr.Textbox(label="Answer"),
        gr.JSON(label="Image evidence"),
    ],
    title="Return Checker V2",
    description="Local demo using fictional policies.",
)

if __name__ == "__main__":
    demo.launch(share=False)
