"""A chat model that returns scripted structured replies, for tests.

Every LLM-backed operation in the library goes through
``with_structured_output(schema, include_raw=True)`` followed by an invoke, so
overriding that one method is enough to run a whole experiment offline. That is
also how a user would plug in a recorded or stubbed model.
"""

from __future__ import annotations

from typing import Any

from experiments.haiku_experiment import HaikuEvaluation, HaikuOutput
from experiments.synthetic_data_experiment import (
    SyntheticBatchEvaluation,
    SyntheticTransaction,
    SyntheticTransactionsBatch,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from genai_opt.adapters.simple_system_prompt_genome.types import (
    EvaluationScore,
    SystemPromptMutation,
)

VALID_HAIKU = HaikuOutput(
    line_one="An old silent pond",
    line_two="A frog jumps into the pond",
    line_three="Splash! Silence again",
)

MALFORMED_HAIKU = HaikuOutput(
    line_one="An old pond",
    line_two="A frog jumps",
    line_three="Splash",
)

VALID_SYNTHETIC_BATCH = SyntheticTransactionsBatch(
    records=[
        SyntheticTransaction(
            transaction_id="TX-1001",
            customer_id="CUST-101",
            merchant_name="Nordic Audio Lab",
            category="electronics",
            country="US",
            currency="USD",
            payment_method="card",
            quantity=2,
            unit_price=150.0,
            discount=20.0,
            total_amount=280.0,
            is_suspicious=False,
            risk_note="Repeat verified buyer ordering studio headphones to home address",
        ),
        SyntheticTransaction(
            transaction_id="TX-1002",
            customer_id="CUST-102",
            merchant_name="Thames Bookshop",
            category="books",
            country="GB",
            currency="GBP",
            payment_method="wallet",
            quantity=3,
            unit_price=18.0,
            discount=4.0,
            total_amount=50.0,
            is_suspicious=False,
            risk_note="Standard afternoon mobile wallet checkout with domestic shipping",
        ),
        SyntheticTransaction(
            transaction_id="TX-1003",
            customer_id="CUST-103",
            merchant_name="Rhein Cloud Hosting",
            category="software",
            country="DE",
            currency="EUR",
            payment_method="wire_transfer",
            quantity=1,
            unit_price=2400.0,
            discount=0.0,
            total_amount=2400.0,
            is_suspicious=True,
            risk_note="New account initiated urgent high value wire from unfamiliar IP subnet",
        ),
        SyntheticTransaction(
            transaction_id="TX-1004",
            customer_id="CUST-104",
            merchant_name="Vistula Organic Market",
            category="groceries",
            country="PL",
            currency="PLN",
            payment_method="bnpl",
            quantity=4,
            unit_price=45.0,
            discount=10.0,
            total_amount=170.0,
            is_suspicious=False,
            risk_note="Weekly grocery basket paid via installment plan by returning customer",
        ),
        SyntheticTransaction(
            transaction_id="TX-1005",
            customer_id="CUST-105",
            merchant_name="Kansai Rail Pass Desk",
            category="travel",
            country="JP",
            currency="JPY",
            payment_method="card",
            quantity=2,
            unit_price=14500.0,
            discount=1000.0,
            total_amount=28000.0,
            is_suspicious=False,
            risk_note="Advance rail pass booking matching customer travel history",
        ),
        SyntheticTransaction(
            transaction_id="TX-1006",
            customer_id="CUST-106",
            merchant_name="Apex Luxury Watches",
            category="luxury",
            country="US",
            currency="USD",
            payment_method="card",
            quantity=1,
            unit_price=4900.0,
            discount=0.0,
            total_amount=4900.0,
            is_suspicious=True,
            risk_note="Midnight luxury purchase after three declined cards and express courier request",
        ),
        SyntheticTransaction(
            transaction_id="TX-1007",
            customer_id="CUST-107",
            merchant_name="Bavaria Outdoor Gear",
            category="sports",
            country="DE",
            currency="EUR",
            payment_method="wallet",
            quantity=1,
            unit_price=210.0,
            discount=15.0,
            total_amount=195.0,
            is_suspicious=False,
            risk_note="Seasonal hiking jacket order shipped to verified billing postcode",
        ),
        SyntheticTransaction(
            transaction_id="TX-1008",
            customer_id="CUST-108",
            merchant_name="Baltic Home Studio",
            category="furniture",
            country="PL",
            currency="PLN",
            payment_method="bnpl",
            quantity=2,
            unit_price=620.0,
            discount=40.0,
            total_amount=1200.0,
            is_suspicious=False,
            risk_note="Ergonomic desk chairs ordered during weekend promotion",
        ),
        SyntheticTransaction(
            transaction_id="TX-1009",
            customer_id="CUST-109",
            merchant_name="Camden Vinyl Exchange",
            category="music",
            country="GB",
            currency="GBP",
            payment_method="card",
            quantity=5,
            unit_price=24.0,
            discount=10.0,
            total_amount=110.0,
            is_suspicious=False,
            risk_note="Collector bundle checkout from longstanding loyalty member",
        ),
        SyntheticTransaction(
            transaction_id="TX-1010",
            customer_id="CUST-110",
            merchant_name="Shibuya Digital Keys",
            category="gaming",
            country="JP",
            currency="JPY",
            payment_method="wallet",
            quantity=10,
            unit_price=8000.0,
            discount=0.0,
            total_amount=80000.0,
            is_suspicious=True,
            risk_note="Rapid burst purchase of ten transferable gift vouchers from proxy address",
        ),
        SyntheticTransaction(
            transaction_id="TX-1011",
            customer_id="CUST-111",
            merchant_name="Pacific Roasters Co",
            category="food",
            country="US",
            currency="USD",
            payment_method="card",
            quantity=2,
            unit_price=28.5,
            discount=5.0,
            total_amount=52.0,
            is_suspicious=False,
            risk_note="Monthly coffee bean subscription renewal on saved card",
        ),
        SyntheticTransaction(
            transaction_id="TX-1012",
            customer_id="CUST-112",
            merchant_name="Spree Cycling Works",
            category="sports",
            country="DE",
            currency="EUR",
            payment_method="wire_transfer",
            quantity=1,
            unit_price=890.0,
            discount=40.0,
            total_amount=850.0,
            is_suspicious=False,
            risk_note="Commuter bicycle invoice settled via domestic bank transfer",
        ),
    ]
)

INVALID_SYNTHETIC_BATCH = SyntheticTransactionsBatch(
    records=[
        SyntheticTransaction(
            transaction_id="TX-DUP",
            customer_id="CUST-1",
            merchant_name="Broken Math Shop",
            category="electronics",
            country="US",
            currency="EUR",
            payment_method="card",
            quantity=2,
            unit_price=100.0,
            discount=0.0,
            total_amount=999.0,
            is_suspicious=True,
            risk_note="bad",
        )
    ]
)


def default_reply(schema: type[BaseModel]) -> BaseModel:
    """Return a plausible reply for one of the library's structured schemas."""
    if schema is HaikuOutput:
        return VALID_HAIKU
    if schema is HaikuEvaluation:
        return HaikuEvaluation(cultural_reference=["hanami", "kigo"], significance=60)
    if schema is SyntheticTransactionsBatch:
        return VALID_SYNTHETIC_BATCH
    if schema is SyntheticBatchEvaluation:
        return SyntheticBatchEvaluation(domain_realism=85, anomaly_plausibility=80)
    if schema is SystemPromptMutation:
        return SystemPromptMutation(system_prompt="Write a haiku steeped in seasonal tradition.")
    if schema is EvaluationScore:
        return EvaluationScore(score=42.0)
    raise AssertionError(f"No scripted reply for schema {schema!r}")


class FakeChatModel(BaseChatModel):
    """A chat model whose structured replies are scripted rather than generated.

    Attributes:
        model: Reported as the model name, so checkpoint round-trips have
            something to store.
        temperature: Reported alongside the model name.
        replies: Overrides per schema, keyed by schema class. Values may be a
            model instance or a callable taking the schema.
        parsing_error: When set, every structured call reports this as a parsing
            failure instead of returning a value.
        requested_schemas: Names of the schemas asked for, in call order.
    """

    model: str = "fake-model"
    temperature: float = 0.0
    replies: dict[Any, Any] = Field(default_factory=dict)
    parsing_error: Any = None
    requested_schemas: list[str] = Field(default_factory=list)
    tokens_in: int = 11
    tokens_out: int = 7

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("FakeChatModel only supports structured output")

    def with_structured_output(self, schema, **kwargs):
        """Return a runnable that produces a scripted ``include_raw`` payload."""
        self.requested_schemas.append(getattr(schema, "__name__", str(schema)))

        def respond(_: Any) -> dict[str, Any]:
            raw = AIMessage(
                content="",
                response_metadata={
                    "model_name": self.model,
                    "token_usage": {
                        "prompt_tokens": self.tokens_in,
                        "completion_tokens": self.tokens_out,
                    },
                },
            )
            if self.parsing_error is not None:
                return {"raw": raw, "parsed": None, "parsing_error": self.parsing_error}
            return {"raw": raw, "parsed": self._reply_for(schema), "parsing_error": None}

        return RunnableLambda(respond)

    def _reply_for(self, schema: Any) -> Any:
        override = self.replies.get(schema)
        if override is None:
            return default_reply(schema)
        return override(schema) if callable(override) else override
