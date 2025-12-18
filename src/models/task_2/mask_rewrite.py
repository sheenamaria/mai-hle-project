import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.models.task_2.task2_base import Task2Generator


class MaskRewriteGenerator(Task2Generator):
    def __init__(
        self,
        model_name: str = "t5-base",
        max_new_tokens: int = 50,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        self.device = torch.device("mps" if torch.mps.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.max_new_tokens = max_new_tokens

    def _mask_tokens(self, tokens, labels):
        masked = []
        span_idx = 0
        i = 0

        while i < len(tokens):
            if labels[i] == 1:
                masked.append(f"<extra_id_{span_idx}>")
                span_idx += 1
                while i < len(tokens) and labels[i] == 1:
                    i += 1
            else:
                masked.append(tokens[i])
                i += 1

        return " ".join(masked)

    def generate(self, tokens: list[str], labels: list[int]) -> str:
        masked_text = self._mask_tokens(tokens, labels)

        inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=False)

        generated = generated.replace("</s>", "").strip()

        return self._fill_spans(masked_text, generated)

    def _fill_spans(self, masked_text, generated):
        text = masked_text

        for i in range(100):
            tag = f"<extra_id_{i}>"
            if tag not in text:
                break

            start = generated.find(tag)
            if start == -1:
                continue

            end = generated.find(f"<extra_id_{i+1}>", start)
            replacement = (
                generated[start + len(tag) : end]
                if end != -1
                else generated[start + len(tag) :]
            )

            text = text.replace(tag, replacement.strip(), 1)

        return text.strip()
