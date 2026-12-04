from experiments.synthetic_data_experiment import (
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

from fakes import VALID_SYNTHETIC_BATCH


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
        country=country,  # type: ignore[arg-type]
        currency=currency,  # type: ignore[arg-type]
        payment_method=payment_method,  # type: ignore[arg-type]
        quantity=quantity,
        unit_price=unit_price,
        discount=discount,
        total_amount=total_amount,
        is_suspicious=is_suspicious,
        risk_note=risk_note,
    )


def test_is_valid_transaction_checks_cross_field_constraints() -> None:
    valid = _make_record(1)
    wrong_currency = _make_record(2, country="US", currency="EUR")
    excessive_discount = _make_record(3, quantity=1, unit_price=100.0, discount=60.0, total_amount=40.0)
    wrong_math = _make_record(4, quantity=2, unit_price=50.0, discount=10.0, total_amount=95.0)
    short_suspicious_note = _make_record(5, is_suspicious=True, risk_note="Too short note")
    blank_merchant = _make_record(6, merchant_name="   ")

    assert is_valid_transaction(valid) is True
    assert is_valid_transaction(wrong_currency) is False
    assert is_valid_transaction(excessive_discount) is False
    assert is_valid_transaction(wrong_math) is False
    assert is_valid_transaction(short_suspicious_note) is False
    assert is_valid_transaction(blank_merchant) is False


def test_deterministic_gate_rejects_bad_size_duplicates_and_low_validity() -> None:
    assert passes_deterministic_gate(VALID_SYNTHETIC_BATCH) is True

    too_small = SyntheticTransactionsBatch(records=VALID_SYNTHETIC_BATCH.records[:5])
    assert passes_deterministic_gate(too_small) is False

    duplicate_ids = SyntheticTransactionsBatch(
        records=[VALID_SYNTHETIC_BATCH.records[0], *VALID_SYNTHETIC_BATCH.records[:9]]
    )
    assert passes_deterministic_gate(duplicate_ids) is False

    mostly_invalid = SyntheticTransactionsBatch(
        records=[_make_record(i, total_amount=999.0) for i in range(1, 9)] + [_make_record(9), _make_record(10)]
    )
    assert passes_deterministic_gate(mostly_invalid) is False


def test_deterministic_scoring_rewards_diversity_and_target_distribution() -> None:
    rich_breakdown = score_batch_deterministically(VALID_SYNTHETIC_BATCH)

    cloned_batch = SyntheticTransactionsBatch(
        records=[
            _make_record(
                i,
                customer_id="CUST-SAME",
                merchant_name="Same Store",
                category="electronics",
                payment_method="card",
                quantity=1,
                unit_price=100.0,
                discount=0.0,
                total_amount=100.0,
                is_suspicious=False,
                risk_note="Identical repeated transaction note across every single row",
            )
            for i in range(1, 13)
        ]
    )
    cloned_breakdown = score_batch_deterministically(cloned_batch)

    assert rich_breakdown.constraint_score == 30.0
    assert rich_breakdown.diversity_score > cloned_breakdown.diversity_score + 12.0
    assert rich_breakdown.distribution_score > cloned_breakdown.distribution_score + 10.0
    assert rich_breakdown.total > cloned_breakdown.total + 22.0
    assert score_batch_deterministically(SyntheticTransactionsBatch(records=[])).total == 0.0


def test_create_initial_population_and_summary_formatting() -> None:
    llm = _StubChatModel()
    task = HumanMessage(content="Generate synthetic transactions.")
    population = create_synthetic_data_initial_population(llm, population_size=4, shared_task=task)

    assert population.get_genome_count() == 4
    for index, genome in enumerate(population.population):
        assert genome.phenotype.system_prompt == SEED_SYSTEM_PROMPTS[index % len(SEED_SYSTEM_PROMPTS)]
        assert genome.phenotype.llm is llm

    message = build_synthetic_data_task_message("seasonal flash sales")
    assert "seasonal flash sales" in message.content

    genome = create_synthetic_data_genome(llm, SEED_SYSTEM_PROMPTS[0], task_message=task)
    assert callable(genome._evaluate_function)

    summary = format_synthetic_batch_summary(VALID_SYNTHETIC_BATCH)
    assert "Records: 12 (valid: 12, suspicious: 3)" in summary
