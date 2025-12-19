from abc import ABC, abstractmethod


class Task2Generator(ABC):
    @abstractmethod
    def generate(self, tokens: list[str], labels: list[int]) -> str:
        pass


# ["you", "are", "a", "xyz"], [0,0,0,1] -> input

# "you are a ray of sunshine" -> output

# Make sure when you create a new class, it inherits from Task2Generator, and that it implements a generate method with the following inputs and outputs:
# def generate(self, tokens: list[str], labels: list[int]) -> str:
