import base64
import json
import os
from pathlib import Path

import boto3
import gradio as gr
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def main():
    function_name = os.environ["PPRA_LAMBDA_FUNCTION"]
    client = boto3.client("lambda", region_name="eu-west-1", config=Config(
        read_timeout=110, retries={"total_max_attempts": 1}
    ))

    def ask(market, lang, question, photo):
        event = {"market": market, "lang": lang, "question": question}

        if photo:
            data = Path(photo).read_bytes()
            if len(data) > 1_000_000:
                return {"error": "Choose a JPEG under 1 MB."}
            event["image_base64"] = base64.b64encode(data).decode("ascii")

        try:
            response = client.invoke(
                FunctionName=function_name,
                InvocationType="RequestResponse",
                Payload=json.dumps(event).encode("utf-8"),
            )
            result = json.loads(response["Payload"].read())
            if response.get("FunctionError"):
                return {"error": "Lambda error. Check CloudWatch."}
            return result
        except (BotoCoreError, ClientError):
            return {"error": "AWS request failed. Check login and permissions."}

    demo = gr.Interface(
        fn=ask,
        inputs=[
            gr.Dropdown(["FR", "UK"], value="FR", label="Marketplace"),
            gr.Dropdown(["en", "fr"], value="en", label="Answer language"),
            gr.Textbox(label="Customer question"),
            gr.File(label="Optional validation JPEG",
                    file_types=[".jpg", ".jpeg"], type="filepath"),
        ],
        outputs=gr.JSON(label="AWS assistant response"),
        title="Post-Purchase Resolution Assistant | AWS Demo",
        description="Fictional policies. Photo classification is experimental evidence only.",
    )
    demo.launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
