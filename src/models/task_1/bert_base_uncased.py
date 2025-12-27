import torch
import torch.nn as nn
from transformers import AutoModel

from src.models.task_1.task1_base import Task1Classifier
from src.loss import focal_loss_with_logits


class FrozenBertBaseUncasedTokenClassifier(Task1Classifier):
    def __init__(
        self,
        model_name="bert-base-uncased",
        unfreeze_layers: int = 0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        # Freeze entire encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Unfreeze last N layers
        if unfreeze_layers > 0:
            for layer in self.encoder.encoder.layer[-unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1)

        # Focal loss parameters
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        token_embeddings = outputs.last_hidden_state
        logits = self.classifier(token_embeddings).squeeze(-1)
        return logits

    def compute_loss(self, logits, labels, attention_mask=None):
        mask = labels != -100

        if not mask.any():
            return logits.new_tensor(0.0, requires_grad=True)

        token_logits = logits[mask]
        token_labels = labels[mask].float()

        loss = focal_loss_with_logits(
            token_logits,
            token_labels,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
        )

        return loss
