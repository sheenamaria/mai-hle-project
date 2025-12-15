from abc import ABC, abstractmethod
import torch.nn as nn


class TokenClassifierBase(nn.Module, ABC):
    @abstractmethod
    def forward(self, input_ids, attention_mask):
        pass

    @abstractmethod
    def compute_loss(self, logits, labels, attention_mask):
        pass
