from abc import ABC, abstractmethod


class Task2Generator(ABC):
    @abstractmethod
    def generate(self, tokens: list[str], labels: list[int]) -> str:
        pass
