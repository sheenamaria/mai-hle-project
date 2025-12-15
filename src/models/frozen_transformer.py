import torch
import torch.nn as nn
from transformers import AutoModel

from src.models.token_classifier_base import TokenClassifierBase


class FrozenTransformerTokenClassifier(TokenClassifierBase):
    def __init__(self, model_name="bert-base-uncased"):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        # 🔒 Freeze encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1)
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        token_embeddings = outputs.last_hidden_state
        logits = self.classifier(token_embeddings).squeeze(-1)

        return logits

    def compute_loss(self, logits, labels, attention_mask):
        # Ignore padding tokens
        mask = labels != -100
        logits = logits[mask]
        labels = labels[mask].float()

        return self.loss_fn(logits, labels)
