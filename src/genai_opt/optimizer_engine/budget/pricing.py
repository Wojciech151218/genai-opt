"""Per-attempt accounting in USD, separate from logical genome operations."""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

Split = Literal["train", "validation", "test"]


class ModelPrice(BaseModel, frozen=True, extra="forbid"):
    """USD rates per million input and output tokens."""

    input_usd: Decimal = Field(ge=0)
    output_usd: Decimal = Field(ge=0)

    def cost(self, tokens_in: int, tokens_out: int) -> Decimal:
        """Price the two directions separately, without intermediate rounding."""
        return (self.input_usd * tokens_in + self.output_usd * tokens_out) / 1_000_000


class PriceBook(BaseModel, frozen=True, extra="forbid"):
    """Explicit, reproducible price snapshot supplied by the experiment author."""

    version: str = Field(min_length=1)
    effective_date: date
    rates: dict[str, ModelPrice]


class ProviderCall(BaseModel):
    """One outbound attempt. Unknown usage and price remain null."""

    operation_id: str
    genome_id: str
    role: str
    split: Split
    phase: str
    iteration: int
    attempt: int
    model: str | None
    reported_model: str | None = None
    status: Literal["success", "error", "parse_error", "cancelled"]
    duration_seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: Decimal | None = None
    charged_tokens: int = 0
    charged_usd: Decimal = Decimal(0)


class UsageSummary(BaseModel):
    """Known subtotals and explicit completeness flags for a collection of calls."""

    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal(0)
    usage_complete: bool = True
    cost_complete: bool = True

    @classmethod
    def from_calls(cls, calls: list[ProviderCall]) -> "UsageSummary":
        """Summarize one phase, role or run, retaining missing-data indicators."""
        result = cls(calls=len(calls))
        for call in calls:
            result.tokens_in += call.tokens_in or 0
            result.tokens_out += call.tokens_out or 0
            result.cost_usd += call.cost_usd or Decimal(0)
            result.usage_complete &= call.tokens_in is not None and call.tokens_out is not None
            result.cost_complete &= call.cost_usd is not None
        return result
