from __future__ import annotations

import re
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from genai_opt.adapters.simple_system_prompt_genome.helpers import AdapterResult, extract_parsed

PaymentMethod = Literal["card", "wire_transfer", "wallet", "bnpl"]
CountryCode = Literal["US", "GB", "DE", "PL", "JP"]
CurrencyCode = Literal["USD", "GBP", "EUR", "PLN", "JPY"]

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "US": "USD",
    "GB": "GBP",
    "DE": "EUR",
    "PL": "PLN",
    "JP": "JPY",
}
ALL_PAYMENT_METHODS: frozenset[str] = frozenset({"card", "wire_transfer", "wallet", "bnpl"})

TARGET_BATCH_SIZE = 12
MIN_BATCH_SIZE = 8
MAX_BATCH_SIZE = 16
MIN_VALID_RECORD_RATIO = 0.70
MAX_DISCOUNT_RATIO = 0.50
AMOUNT_TOLERANCE = 0.02
TARGET_SUSPICIOUS_RATIO = 0.25
TARGET_UNIQUE_CATEGORIES = 5

EVALUATE_PROMPT = """\
You are a senior data quality and fraud-analytics judge evaluating a synthetic \
e-commerce transaction batch.

Score the dataset on two dimensions from 0 to 100:
1. domain_realism: Do merchant names, product categories, unit prices, currencies, \
and customer identifiers look like realistic e-commerce records rather than \
generic placeholders ("Merchant 1", "Item A") or random gibberish?
2. anomaly_plausibility: Do records marked is_suspicious=true describe concrete, \
plausible fraud or anomaly signals in risk_note that match their amount, country, \
and payment method, while normal records have natural routine notes?
"""

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class SyntheticTransaction(BaseModel):
    transaction_id: str = Field(description="Unique transaction identifier, e.g. TX-1042")
    customer_id: str = Field(description="Customer identifier, e.g. CUST-309")
    merchant_name: str = Field(description="Realistic merchant or storefront name")
    category: str = Field(description="Purchase category, e.g. electronics, travel, groceries")
    country: CountryCode = Field(description="ISO country code: US, GB, DE, PL, or JP")
    currency: CurrencyCode = Field(description="Settlement currency matching country: USD, GBP, EUR, PLN, or JPY")
    payment_method: PaymentMethod = Field(description="Payment channel: card, wire_transfer, wallet, or bnpl")
    quantity: int = Field(ge=1, le=50, description="Number of units purchased (1 to 50)")
    unit_price: float = Field(gt=0, description="Positive price per unit in the settlement currency")
    discount: float = Field(ge=0, description="Discount amount (0 up to 50% of quantity * unit_price)")
    total_amount: float = Field(gt=0, description="Exact net total: round(quantity * unit_price - discount, 2)")
    is_suspicious: bool = Field(description="True if the transaction represents an anomaly or fraud pattern")
    risk_note: str = Field(description="Concise analytical note explaining context or anomaly indicators")


class SyntheticTransactionsBatch(BaseModel):
    records: list[SyntheticTransaction] = Field(
        description="Batch of synthetic e-commerce transactions satisfying schema constraints and diversity targets"
    )


class SyntheticBatchEvaluation(BaseModel):
    domain_realism: int = Field(
        ge=0,
        le=100,
        description="Realism of merchants, categories, prices, and notes from 0 to 100",
    )
    anomaly_plausibility: int = Field(
        ge=0,
        le=100,
        description="Plausibility and coherence of suspicious vs. normal risk notes from 0 to 100",
    )


@dataclass(frozen=True)
class DeterministicScoreBreakdown:
    constraint_score: float
    diversity_score: float
    distribution_score: float

    @property
    def total(self) -> float:
        return self.constraint_score + self.diversity_score + self.distribution_score


def is_valid_transaction(record: SyntheticTransaction) -> bool:
    if not (
        record.transaction_id.strip()
        and record.customer_id.strip()
        and record.merchant_name.strip()
        and record.category.strip()
    ):
        return False

    if COUNTRY_CURRENCY_MAP.get(record.country) != record.currency:
        return False

    subtotal = record.quantity * record.unit_price
    if record.discount < 0 or record.discount > subtotal * MAX_DISCOUNT_RATIO + 1e-6:
        return False

    expected_total = round(subtotal - record.discount, 2)
    if expected_total <= 0 or abs(record.total_amount - expected_total) > AMOUNT_TOLERANCE:
        return False

    note_words = _WORD_RE.findall(record.risk_note)
    min_words = 5 if record.is_suspicious else 3
    return len(note_words) >= min_words


def passes_deterministic_gate(batch: SyntheticTransactionsBatch) -> bool:
    records = batch.records
    count = len(records)
    if count < MIN_BATCH_SIZE or count > MAX_BATCH_SIZE:
        return False

    tx_ids = {r.transaction_id.strip() for r in records if r.transaction_id.strip()}
    if len(tx_ids) != count:
        return False

    valid_count = sum(1 for r in records if is_valid_transaction(r))
    return (valid_count / count) >= MIN_VALID_RECORD_RATIO


def _mean_pairwise_jaccard_distance(notes: list[str]) -> float:
    if len(notes) < 2:
        return 0.0

    token_sets = [set(_WORD_RE.findall(note.lower())) for note in notes]
    distances: list[float] = []
    for left, right in combinations(token_sets, 2):
        union = left | right
        if not union:
            distances.append(0.0)
        else:
            distances.append(1.0 - (len(left & right) / len(union)))
    return sum(distances) / len(distances)


def _amount_spread_ratio(amounts: list[float]) -> float:
    if len(amounts) < 2:
        return 0.0
    mean_amount = statistics.fmean(amounts)
    if mean_amount <= 0:
        return 0.0
    coeff_var = statistics.pstdev(amounts) / mean_amount
    return min(coeff_var, 1.0)


def score_batch_deterministically(batch: SyntheticTransactionsBatch) -> DeterministicScoreBreakdown:
    records = batch.records
    count = len(records)
    if count == 0:
        return DeterministicScoreBreakdown(0.0, 0.0, 0.0)

    valid_ratio = sum(1 for r in records if is_valid_transaction(r)) / count
    size_alignment = max(0.0, 1.0 - abs(count - TARGET_BATCH_SIZE) / TARGET_BATCH_SIZE)
    constraint_score = 30.0 * (0.85 * valid_ratio + 0.15 * size_alignment)

    unique_customers_ratio = len({r.customer_id.strip().lower() for r in records}) / count
    unique_merchants_ratio = len({r.merchant_name.strip().lower() for r in records}) / count
    unique_categories_ratio = min(
        len({r.category.strip().lower() for r in records}) / TARGET_UNIQUE_CATEGORIES,
        1.0,
    )
    entity_diversity = (unique_customers_ratio + unique_merchants_ratio + unique_categories_ratio) / 3.0
    note_diversity = _mean_pairwise_jaccard_distance([r.risk_note for r in records])
    amount_spread = _amount_spread_ratio([r.total_amount for r in records])
    diversity_score = 10.0 * entity_diversity + 10.0 * note_diversity + 5.0 * amount_spread

    suspicious_ratio = sum(1 for r in records if r.is_suspicious) / count
    anomaly_alignment = max(
        0.0,
        1.0 - abs(suspicious_ratio - TARGET_SUSPICIOUS_RATIO) / TARGET_SUSPICIOUS_RATIO,
    )
    method_coverage = len({r.payment_method for r in records} & ALL_PAYMENT_METHODS) / len(ALL_PAYMENT_METHODS)
    distribution_score = 9.0 * anomaly_alignment + 6.0 * method_coverage

    return DeterministicScoreBreakdown(
        constraint_score=constraint_score,
        diversity_score=diversity_score,
        distribution_score=distribution_score,
    )


def evaluate_synthetic_batch_function(
    llm: BaseChatModel,
) -> Callable[[SyntheticTransactionsBatch], Awaitable[float | AdapterResult[float]]]:
    async def evaluate(invocation: SyntheticTransactionsBatch) -> float | AdapterResult[float]:
        if not passes_deterministic_gate(invocation):
            return 0.0

        deterministic = score_batch_deterministically(invocation)
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", EVALUATE_PROMPT),
                ("human", "{batch_json}"),
            ]
        )
        structured_llm = llm.with_structured_output(SyntheticBatchEvaluation, include_raw=True)
        result = await (prompt_template | structured_llm).ainvoke({"batch_json": invocation.model_dump_json(indent=2)})
        evaluation = extract_parsed(result)
        judge_score = 30.0 * (0.5 * evaluation.domain_realism + 0.5 * evaluation.anomaly_plausibility) / 100.0
        return AdapterResult(deterministic.total + judge_score, raw=result)

    return evaluate
