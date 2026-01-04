import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from src.models.task_2.task2_base import Task2Generator
import nltk # Import the NLTK library

class BertMLMRewriteGenerator2(Task2Generator):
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

        # ================== NEW PART: POS-AWARE FALLBACKS ==================
        # This dictionary maps NLTK's POS tags to safe, neutral words.
        # NN: Noun, singular or mass
        # NNS: Noun, plural
        # Default: A generic word if the tag is not in our map
        self.pos_fallback_map = {
            'NN': 'person',   # e.g., for 'bitch', 'hoe'
            'NNS': 'people',  # e.g., for 'bitches', 'hoes'
            # Add other tags as you find them, e.g., verbs, adjectives
            'JJ': 'foolish', # Adjective (e.g., for 'retarded')
            'VBN': 'foolish', # Past participle (e.g., for 'fucked')
            'DEFAULT': 'it'
        }

        # Convert our fallback words to their token IDs once for efficiency
        self.fallback_token_ids = {
            key: self.tokenizer.convert_tokens_to_ids(val)
            for key, val in self.pos_fallback_map.items()
        }
        # =================================================================

    def generate(self, tokens: list[str], labels: list[int]) -> str:
        # If no harmful tokens, return original sentence right away
        if not any(labels):
            return " ".join(tokens)

        # ================== NEW: PRE-PROCESS WITH POS TAGGING ==================
        # Get the Part-of-Speech tag for every token in the original sentence.
        # The output looks like: [('miss', 'VB'), ('my', 'PRP$'), ('ghetto', 'NN'), ('bitches', 'NNS')]
        pos_tags = nltk.pos_tag(tokens)
        # =====================================================================

        # 1. Build masked sentence (this part is the same)
        masked_tokens = [
            self.tokenizer.mask_token if l == 1 else t
            for t, l in zip(tokens, labels)
        ]
        masked_text = " ".join(masked_tokens)

        # 2. Tokenize (same)
        inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        logits = outputs.logits

        # 3. Replace each [MASK] independently
        mask_indices = (inputs.input_ids[0] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        original_token_indices = [i for i, label in enumerate(labels) if label == 1]

        input_ids = inputs.input_ids[0].clone()

        # We need to map the mask index in the tokenized input back to the original word index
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
            
            # ================== MODIFIED FALLBACK LOGIC ==================
            if not replacement_found:
                # Find the original word that this mask replaced
                original_word_idx = None
                # This logic is a bit complex due to sub-word tokenization. We find the original word index.
                try:
                    # Find the word_id corresponding to this mask's token index
                    original_word_idx = mask_to_original_word_idx[idx.item()]
                except (KeyError, IndexError):
                     # If we can't map it back, use the default
                    input_ids[idx] = self.fallback_token_ids['DEFAULT']
                    continue
                
                # Get the POS tag of that original word (e.g., 'NNS' for 'bitches')
                original_pos_tag = pos_tags[original_word_idx][1]

                # Look up the correct fallback token ID from our map
                fallback_id = self.fallback_token_ids.get(original_pos_tag, self.fallback_token_ids['DEFAULT'])
                input_ids[idx] = fallback_id
            # =============================================================

        # 4. Decode final sentence
        rewritten = self.tokenizer.decode(
            input_ids,
            skip_special_tokens=True,
        )

        return rewritten.strip()