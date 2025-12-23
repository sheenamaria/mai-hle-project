import torch
import torch.nn as nn
from transformers import AutoModel

from src.models.task_1.task1_base import Task1Classifier


class FrozenToxicBertTokenClassifier(Task1Classifier):
    def __init__(
        self,
        model_name="unitary/toxic-bert",
        pos_weight=1.0,
        unfreeze_layers: int = 0,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        # Freeze encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        # 🔓 Unfreeze last N layers
        if unfreeze_layers > 0:
            for layer in self.encoder.encoder.layer[-unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1)

        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight], dtype=torch.float),
        )

        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        token_embeddings = outputs.last_hidden_state
        logits = self.classifier(token_embeddings).squeeze(-1)
        return logits

    def compute_loss(self, logits, labels, attention_mask):
        mask = labels != -100
        logits = logits[mask]
        labels = labels[mask].float()
        return self.loss_fn(logits, labels)
