from experiments.synthetic_data_experiment import (
    JUDGE_MIN_DETERMINISTIC_SCORE,
    SEED_SYSTEM_PROMPTS,
    SyntheticTransaction,
    SyntheticTransactionsBatch,
    build_synthetic_data_task_message,
    create_synthetic_data_genome,
    create_synthetic_data_initial_population,
    format_synthetic_batch_summary,
    is_valid_transaction,
    passes_deterministic_gate,
    score_batch_deterministically,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from fakes import MEDIOCRE_SYNTHETIC_BATCH, VALID_SYNTHETIC_BATCH


class _StubChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError

    def with_structured_output(self, schema, **kwargs):
        return self


def _make_record(
    index: int,
    *,
    customer_id: str | None = None,
    merchant_name: str | None = None,
    category: str = "electronics",
    country: str = "US",
    currency: str = "USD",
    payment_method: str = "card",
    quantity: int = 2,
    unit_price: float = 50.0,
    discount: float = 10.0,
    total_amount: float = 90.0,
    is_suspicious: bool = False,
    risk_note: str = "Routine verified domestic checkout on saved card",
) -> SyntheticTransaction:
    return SyntheticTransaction(
        transaction_id=f"TX-{index:04d}",
        customer_id=customer_id or f"CUST-{index:03d}",
        merchant_name=merchant_name or f"Merchant {index}",
        category=category,
        country=country,
        currency=currency,
        payment_method=payment_method,
        quantity=quantity,
        unit_price=unit_price,
        discount=discount,
        total_amount=total_amount,
        is_suspicious=is_suspicious,
        risk_note=risk_note,
    )


def test_is_valid_transaction_checks_cross_field_constraints() -> None:
    valid = _make_record(1, country=" us ", currency="usd", payment_method=" CARD ")
    wrong_currency = _make_record(2, country="US", currency="EUR")
    unsupported_method = _make_record(3, payment_method="paypal")
    excessive_discount = _make_record(4, quantity=1, unit_price=100.0, discount=60.0, total_amount=40.0)
    wrong_math = _make_record(5, quantity=2, unit_price=50.0, discount=10.0, total_amount=95.0)
    short_suspicious_note = _make_record(6, is_suspicious=True, risk_note="Too short note here")
    blank_merchant = _make_record(7, merchant_name="   ")

    assert is_valid_transaction(valid) is True
    assert is_valid_transaction(wrong_currency) is False
    assert is_valid_transaction(unsupported_method) is False
    assert is_valid_transaction(excessive_discount) is False
    assert is_valid_transaction(wrong_math) is False
    assert is_valid_transaction(short_suspicious_note) is False
    assert is_valid_transaction(blank_merchant) is False


def test_deterministic_gate_rejects_bad_size_duplicates_and_low_validity() -> None:
    assert passes_deterministic_gate(VALID_SYNTHETIC_BATCH) is True
    assert passes_deterministic_gate(MEDIOCRE_SYNTHETIC_BATCH) is True

    too_small = SyntheticTransactionsBatch(records=VALID_SYNTHETIC_BATCH.records[:4])
    assert passes_deterministic_gate(too_small) is False

    duplicate_ids = SyntheticTransactionsBatch(
        records=[VALID_SYNTHETIC_BATCH.records[0], *VALID_SYNTHETIC_BATCH.records[:7]]
    )
    assert passes_deterministic_gate(duplicate_ids) is False

    mostly_invalid = SyntheticTransactionsBatch(
        records=[_make_record(i, total_amount=999.0) for i in range(1, 8)] + [_make_record(8)]
    )
    assert passes_deterministic_gate(mostly_invalid) is False


def test_deterministic_scoring_separates_mediocre_from_diverse_batches() -> None:
    rich_breakdown = score_batch_deterministically(VALID_SYNTHETIC_BATCH)
    mediocre_breakdown = score_batch_deterministically(MEDIOCRE_SYNTHETIC_BATCH)

    assert rich_breakdown.constraint_score == 30.0
    assert rich_breakdown.total > JUDGE_MIN_DETERMINISTIC_SCORE
    assert mediocre_breakdown.total < JUDGE_MIN_DETERMINISTIC_SCORE
    assert rich_breakdown.diversity_score > mediocre_breakdown.diversity_score + 15.0
    assert rich_breakdown.distribution_score > mediocre_breakdown.distribution_score + 12.0
    assert score_batch_deterministically(SyntheticTransactionsBatch(records=[])).total == 0.0


def test_task_message_avoids_leaking_hidden_rubric_and_formats_summary() -> None:
    llm = _StubChatModel()
    task = HumanMessage(content="Generate synthetic transactions.")
    population = create_synthetic_data_initial_population(llm, population_size=4, shared_task=task)

    assert population.get_genome_count() == 4
    for index, genome in enumerate(population.population):
        assert genome.phenotype.system_prompt == SEED_SYSTEM_PROMPTS[index % len(SEED_SYSTEM_PROMPTS)]
        assert genome.phenotype.llm is llm

    message = build_synthetic_data_task_message("seasonal flash sales")
    assert "seasonal flash sales" in message.content
    for leaked_hint in ("round(", "US/USD", "25%", "wire_transfer"):
        assert leaked_hint not in message.content

    genome = create_synthetic_data_genome(llm, SEED_SYSTEM_PROMPTS[0], task_message=task)
    assert callable(genome._evaluate_function)

    summary = format_synthetic_batch_summary(VALID_SYNTHETIC_BATCH)
    assert "Records: 8 (valid: 8, suspicious: 2)" in summary
