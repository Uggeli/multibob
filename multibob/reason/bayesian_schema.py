"""Pydantic models for Bayesian reasoning training examples."""

from pydantic import BaseModel, model_validator

from reason.unified_schema import VALID_SUPPORT


class EvidenceStep(BaseModel):
    evidence: str       # what was observed/retrieved
    update: str         # how this changes belief
    support: str        # strong_support/weak_support/neutral/weak_against/irrelevant


class BayesianExample(BaseModel):
    id: str
    category: str       # math, code, knowledge, logic, creative, opinion
    question: str
    prior: str          # initial belief state
    steps: list[EvidenceStep]
    answer: str
    calibration: str    # "certain", "high", "moderate", "low", "insufficient"

    @model_validator(mode="after")
    def validate_example(self):
        valid_calibrations = {"certain", "high", "moderate", "low", "insufficient"}
        if self.calibration not in valid_calibrations:
            raise ValueError(
                f"calibration must be one of {valid_calibrations}, got '{self.calibration}'"
            )

        valid_categories = {
            "math", "code", "knowledge", "logic",
            "creative", "opinion", "science",
        }
        if self.category not in valid_categories:
            raise ValueError(
                f"category must be one of {valid_categories}, got '{self.category}'"
            )

        if len(self.steps) < 1:
            raise ValueError("Need at least 1 evidence step")

        for i, step in enumerate(self.steps):
            if step.support not in VALID_SUPPORT:
                raise ValueError(
                    f"Step {i}: support must be one of {VALID_SUPPORT}, "
                    f"got '{step.support}'"
                )

        return self


VALID_CATEGORIES = [
    "math", "code", "knowledge", "logic",
    "creative", "opinion", "science",
]
