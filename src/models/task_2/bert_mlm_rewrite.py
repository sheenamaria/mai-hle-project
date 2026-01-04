import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from src.models.task_2.task2_base import Task2Generator


class BertMLMRewriteGenerator(Task2Generator):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        top_k: int = 5,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)

        self.device = torch.device("mps" if torch.mps.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.top_k = top_k

    def generate(self, tokens: list[str], labels: list[int]) -> str:
        # 1. Build masked sentence
        masked_tokens = [
            self.tokenizer.mask_token if l == 1 else t
            for t, l in zip(tokens, labels)
        ]

        masked_text = " ".join(masked_tokens)

        # If no harmful tokens, return original sentence
        if self.tokenizer.mask_token not in masked_text:
            return " ".join(tokens)

        # 2. Tokenize
        inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits

        # 3. Replace each [MASK] independently
        mask_indices = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]

        input_ids = inputs.input_ids[0].clone()

        for idx in mask_indices:
            token_logits = logits[0, idx]
            top_tokens = torch.topk(token_logits, self.top_k).indices

            # Pick the highest-probability non-special token
            for token_id in top_tokens:
                token_str = self.tokenizer.decode([token_id]).strip()
                if token_str.isalpha():
                    input_ids[idx] = token_id
                    break

        # 4. Decode final sentence
        rewritten = self.tokenizer.decode(
            input_ids,
            skip_special_tokens=True,
        )

        return rewritten.strip()
