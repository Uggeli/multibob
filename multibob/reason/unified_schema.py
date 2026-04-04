"""Pydantic models for unified REASON + Bayesian training examples."""

from pydantic import BaseModel, model_validator


class Fact(BaseModel):
    content: str


SUPPORT_LEVELS = [
    "strong_support",   # directly and completely answers the question/sub-question
    "weak_support",     # partially relevant, helps narrow down but doesn't fully answer
    "neutral",          # neither helps nor hurts
    "weak_against",     # suggests a different answer than expected
    "irrelevant",       # not related to the question at all
]

VALID_SUPPORT = set(SUPPORT_LEVELS)


class UnifiedStep(BaseModel):
    known: str
    unknown: str
    query: str
    retrieved_fact_index: int
    retrieved_text: str
    evidence: str       # what the retrieved fact tells us
    update: str         # how this changes our belief
    support: str        # strong_support/weak_support/neutral/weak_against/irrelevant


VALID_CALIBRATIONS = {"certain", "high", "moderate", "low", "insufficient"}


def expected_calibration(supports: list[str]) -> str:
    """Derive calibration label from the sequence of support levels."""
    if not supports:
        return "insufficient"
    final = supports[-1]
    if final == "strong_support":
        if all(s in ("strong_support", "weak_support") for s in supports):
            return "certain"
        return "high"
    if final == "weak_support":
        return "moderate"
    if final == "neutral":
        return "low"
    return "insufficient"


VALID_DOMAINS = [
    "fantasy", "business", "science", "history",
    "geography", "daily_life", "technology",
]


class UnifiedExample(BaseModel):
    id: str
    domain: str
    level: int
    facts: list[Fact]
    question: str
    prior: str           # initial belief text
    steps: list[UnifiedStep]
    answer: str
    calibration: str     # certain/high/moderate/low/insufficient
    is_unanswerable: bool = False

    @model_validator(mode="after")
    def validate_example(self):
        if not (3 <= len(self.facts) <= 10):
            raise ValueError(f"Expected 3-10 facts, got {len(self.facts)}")

        if self.level not in range(1, 6):
            raise ValueError(f"Level must be 1-5, got {self.level}")

        if len(self.steps) < 1:
            raise ValueError("Need at least 1 step")

        for i, step in enumerate(self.steps):
            if not step.query.strip():
                raise ValueError(f"Step {i}: query must not be empty")

            if step.support not in VALID_SUPPORT:
                raise ValueError(
                    f"Step {i}: support must be one of {VALID_SUPPORT}, "
                    f"got '{step.support}'"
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

        if self.calibration not in VALID_CALIBRATIONS:
            raise ValueError(
                f"calibration must be one of {VALID_CALIBRATIONS}, "
                f"got '{self.calibration}'"
            )

        # Calibration must match support sequence
        supports = [s.support for s in self.steps]
        expected_cal = expected_calibration(supports)
        if self.calibration != expected_cal:
            raise ValueError(
                f"calibration '{self.calibration}' doesn't match "
                f"support sequence (expected '{expected_cal}')"
            )

        # Answerable: final support must be strong_support
        if not self.is_unanswerable:
            if self.steps[-1].support != "strong_support":
                raise ValueError(
                    f"Answerable example must end with strong_support, "
                    f"got '{self.steps[-1].support}'"
                )

        # Unanswerable: no step should be strong_support or weak_support
        if self.is_unanswerable:
            for i, step in enumerate(self.steps):
                if step.support in ("strong_support", "weak_support"):
                    raise ValueError(
                        f"Unanswerable step {i} must not be supportive, "
                        f"got '{step.support}'"
                    )

        return self
