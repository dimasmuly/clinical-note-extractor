"""The strict output contract. Anything that does not fit is rejected, never coerced."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: Text
    dose: Text | None  # required key: the model must say null explicitly
    status: Literal["active", "stopped", "prescribed", "uncertain"]


class ClinicalExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    symptoms: list[Text]
    medications: list[Medication]
    allergies_or_warnings: list[Text]
    follow_up_actions: list[Text]
    uncertainty_flags: list[Text]
