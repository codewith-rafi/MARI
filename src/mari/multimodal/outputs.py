"""What the vision model is asked to return. Never shown to a reader directly: the interpreter checks it first."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SeenValue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="What the value belongs to, using the labels in the image, e.g. 'CheXagent, AUROC'.")
    value: str = Field(description="The value exactly as printed, e.g. '0.812' or '71.3'. A number without its unit.")
    unit: str | None = None
    row: str | None = Field(default=None, description="Tables only: the row label, copied.")
    column: str | None = Field(default=None, description="Tables only: the column label, copied.")
    source: Literal["printed", "estimated"] = Field(
        description="'printed' if the characters are visible, 'estimated' if judged from a bar, point or colour."
    )

    @field_validator("value", mode="before")
    @classmethod
    def _as_text(cls, value: object) -> object:
        """Models often send 0.81 where '0.81' was asked for. That is not worth a second paid call."""
        return str(value) if isinstance(value, int | float) and not isinstance(value, bool) else value


class VisualReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    visual_type: Literal[
        "bar_chart", "line_chart", "scatter_plot", "heatmap", "diagram", "medical_image", "table", "other"
    ]
    description: str = Field(description="Two to five sentences on what is shown. No outside knowledge.")
    answerable: bool = Field(description="Whether the image and its caption are enough to answer the question.")
    answer: str | None = Field(default=None, description="The answer in one to three sentences, or null.")
    values: list[SeenValue] = Field(default=[], description="Every value the answer relies on, 30 at most.")
