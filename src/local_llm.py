import json
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

class LocalLLM:
    def __init__(self, model_id):
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        dtype = (
            torch.float16 if self.device.type == "mps"
            else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype
        ).to(self.device)

        self.model.eval()

    def generate(self, system, prompt, max_new_tokens=180):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated = output[0, inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()

def parse_json(text):
    # Reject malformed output rather than guessing its answer
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])

    try:
        result = json.loads(text)
        return result if isinstance(result, dict) else {}
    except (ValueError, TypeError):
        return {}

if __name__ == "__main__":
    llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")

    print(llm.generate(
        "You are a helpful assistant.",
        "Explain retrieval-augmented generation in one sentence."
    ))
