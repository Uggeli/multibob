"""Pydantic models for REASON training examples."""

from pydantic import BaseModel, model_validator


class Fact(BaseModel):
    content: str


class RetrievalStep(BaseModel):
    known: str
    unknown: str
    query: str
    retrieved_fact_index: int
    retrieved_text: str
    confidence: str  # "sufficient — reason" or "insufficient — reason"


class ReasonExample(BaseModel):
    id: str
    domain: str
    level: int
    facts: list[Fact]
    question: str
    steps: list[RetrievalStep]
    answer: str
    is_unanswerable: bool = False

    @model_validator(mode="after")
    def validate_example(self):
        if not (3 <= len(self.facts) <= 10):
            raise ValueError(f"Expected 3-10 facts, got {len(self.facts)}")

        if self.level not in range(1, 6):
            raise ValueError(f"Level must be 1-5, got {self.level}")

        for i, step in enumerate(self.steps):
            words = step.query.strip().split()
            if not (2 <= len(words) <= 5):
                raise ValueError(
                    f"Step {i}: query must be 2-5 words, got {len(words)}: '{step.query}'"
                )

            if not (0 <= step.retrieved_fact_index < len(self.facts)):
                raise ValueError(
                    f"Step {i}: retrieved_fact_index {step.retrieved_fact_index} "
                    f"out of range [0, {len(self.facts)})"
                )

            expected = self.facts[step.retrieved_fact_index].content
            if step.retrieved_text != expected:
                raise ValueError(
                    f"Step {i}: retrieved_text doesn't match "
                    f"facts[{step.retrieved_fact_index}].content"
                )

            if not step.confidence.startswith(("sufficient", "insufficient")):
                raise ValueError(
                    f"Step {i}: confidence must start with 'sufficient' or "
                    f"'insufficient', got: '{step.confidence}'"
                )

        if not self.is_unanswerable and self.steps:
            if not self.steps[-1].confidence.startswith("sufficient"):
                raise ValueError(
                    "Last step of answerable example must have 'sufficient' confidence"
                )

        if self.is_unanswerable:
            for i, step in enumerate(self.steps):
                if not step.confidence.startswith("insufficient"):
                    raise ValueError(
                        f"Unanswerable step {i} must have 'insufficient' confidence"
                    )

        return self


VALID_DOMAINS = [
    "fantasy", "business", "science", "history",
    "geography", "daily_life", "technology",
]
