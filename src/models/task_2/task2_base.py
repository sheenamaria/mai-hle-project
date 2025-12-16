from abc import ABC, abstractmethod


class Task2Generator(ABC):
    """
    Base interface for Task 2 generators.
    """

    @abstractmethod
    def generate(self, tokens: list[str], labels: list[int]) -> str:
        """
        Generate rewritten text given:
          - tokens: word-level tokens
          - labels: word-level binary mask (1 = offensive)
        """
        pass
