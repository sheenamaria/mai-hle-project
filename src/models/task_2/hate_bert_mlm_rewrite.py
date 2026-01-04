import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from src.models.task_2.task2_base import Task2Generator
import nltk

# The class name is new, but the logic inside is the same.
class HateBertMLMRewriteGenerator(Task2Generator):
    def __init__(
        self,
        # THIS IS THE KEY CHANGE: We are now using the HateBERT model.
        model_name: str = "GroNLP/hatebert",
        top_k: int = 5,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)

        self.device = torch.device("mps" if torch.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.top_k = top_k
        
        # We keep the same intelligent POS-aware fallback logic
        self.pos_fallback_map = {
            'NN': 'person',
            'NNS': 'people',
            'JJ': 'foolish',
            'VBN': 'foolish',
            'DEFAULT': 'it'
        }

        self.fallback_token_ids = {
            key: self.tokenizer.convert_tokens_to_ids(val)
            for key, val in self.pos_fallback_map.items()
        }

    def generate(self, tokens: list[str], labels: list[int]) -> str:
        # This entire generate method is identical to your improved BertMLMRewriteGenerator.
        # No changes are needed here.
        if not any(labels):
            return " ".join(tokens)

        pos_tags = nltk.pos_tag(tokens)

        masked_tokens = [
            self.tokenizer.mask_token if l == 1 else t
            for t, l in zip(tokens, labels)
        ]
        masked_text = " ".join(masked_tokens)

        inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        logits = outputs.logits

        mask_indices = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        original_token_indices = [i for i, label in enumerate(labels) if label == 1]

        input_ids = inputs.input_ids[0].clone()

        word_ids = inputs.word_ids()
        mask_to_original_word_idx = {}
        processed_word_ids = set()

        for token_idx, word_id in enumerate(word_ids):
            if word_id is not None and word_id in original_token_indices and word_id not in processed_word_ids:
                 if (input_ids[token_idx] == self.tokenizer.mask_token_id):
                    mask_to_original_word_idx[token_idx] = word_id
                    processed_word_ids.add(word_id)

        for idx in mask_indices:
            token_logits = logits[0, idx]
            top_tokens = torch.topk(token_logits, self.top_k).indices

            replacement_found = False
            for token_id in top_tokens:
                token_str = self.tokenizer.decode([token_id]).strip()
                if token_str and token_str.isalpha() and len(token_str) > 1:
                    input_ids[idx] = token_id
                    replacement_found = True
                    break
            
            if not replacement_found:
                try:
                    original_word_idx = mask_to_original_word_idx[idx.item()]
                except (KeyError, IndexError):
                    input_ids[idx] = self.fallback_token_ids['DEFAULT']
                    continue
                
                original_pos_tag = pos_tags[original_word_idx][1]
                fallback_id = self.fallback_token_ids.get(original_pos_tag, self.fallback_token_ids['DEFAULT'])
                input_ids[idx] = fallback_id

        rewritten = self.tokenizer.decode(
            input_ids,
            skip_special_tokens=True,
        )

        return rewritten.strip()