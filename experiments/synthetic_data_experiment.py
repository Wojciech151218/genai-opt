from __future__ import annotations

import re
import statistics
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from random import choice
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from genai_opt.adapters.simple_system_prompt_genome import (
    SimpleSystemPromptGenome,
    SimpleSystemPromptPhenotype,
    SystemPrompt,
    crossover_prompt_function,
    invoke_task_message_function,
    mutate_prompt_function,
    render_system_prompt,
)
from genai_opt.adapters.simple_system_prompt_genome.helpers import AdapterResult, extract_parsed
from genai_opt.env import load_openai_api_key
from genai_opt.optimizer_engine import (
    ExperimentBuilder,
    FilesystemCheckpointer,
    Population,
    ReproductionPolicy,
    SqliteCheckpointer,
    TerminalController,
    WebSocketExperimentController,
    cycle_seeds_initial_population,
    cycle_seeds_initial_population_strategy,
    generational_reproduction,
    iteration_limited_convergence,
    random_mutation,
    tournament_selection,
)

DEFAULT_ITERATIONS = 5
DEFAULT_MUTATION_RATE = 0.35
DEFAULT_POPULATION_SIZE = 8
DEFAULT_MODEL = "gpt-4o-mini"
CHECKPOINT_DB = ".checkpoints/synthetic_data_experiment.db"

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

SYNTHETIC_SCENARIOS: tuple[str, ...] = (
    "cross-border consumer electronics, SaaS subscriptions, and travel bookings",
    "seasonal retail flash sales spanning groceries, fashion, home office, and luxury goods",
    "digital marketplace orders mixing everyday micro-purchases with high-ticket wire transfers",
    "omnichannel retail transactions across North America, Europe, and Japan",
)

SEED_SYSTEM_PROMPTS: tuple[str, ...] = (
    "You generate synthetic e-commerce transaction datasets for analytics testing.",
    (
        "You are a financial QA data generator. Ensure every transaction has exact "
        "arithmetic: total_amount must equal quantity * unit_price - discount."
    ),
    (
        "You create diverse synthetic retail records. Never repeat customer IDs, "
        "merchant names, or boilerplate phrasing across rows."
    ),
    (
        "You simulate payment risk datasets. Include a realistic minority of suspicious "
        "transactions with concrete fraud indicators in risk_note."
    ),
    (
        "You generate international e-commerce orders. Match each country strictly to "
        "its settlement currency and cover card, wire_transfer, wallet, and bnpl."
    ),
    (
        "You design benchmark datasets for anomaly detection. Vary order sizes from "
        "small everyday purchases to large high-value orders."
    ),
    (
        "You are a synthetic data engineer. Produce clean, realistic merchant names "
        "across multiple product categories without placeholder labels."
    ),
    (
        "You synthesize structured transaction logs. Balance normal routine notes with "
        "plausible fraud scenarios and respect discount caps."
    ),
)

MUTATE_PROMPT = """\
You evolve system prompts for a synthetic e-commerce dataset generator.

Improve the prompt below so the generated transaction batch achieves higher quality:
- Exact cross-field math (total_amount = round(quantity * unit_price - discount, 2), \
discount <= 50% of subtotal, unique transaction_id, country-to-currency match).
- High diversity across merchants, customers, categories, order amounts, and \
distinct vocabulary in risk_note (avoid repetitive templates).
- Balanced target distribution (~25% is_suspicious=true with plausible fraud signals \
and coverage of card, wire_transfer, wallet, and bnpl).

Current system prompt:
{system_prompt}

Return one improved, concise, actionable system prompt."""

CROSSOVER_PROMPT = """\
You combine two system prompts for a synthetic e-commerce dataset generator.

Merge the strongest rules and strategies from both prompts into a single unified \
system prompt that enforces exact field arithmetic, rich entity/text diversity, \
realistic fraud scenarios (~25% suspicious), and full payment-method coverage.

Prompt A:
{prompt_a}

Prompt B:
{prompt_b}

Return one unified system prompt."""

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


def build_synthetic_data_task_message(scenario: str | None = None) -> HumanMessage:
    selected_scenario = scenario or choice(SYNTHETIC_SCENARIOS)
    return HumanMessage(
        content=(
            f"Generate {TARGET_BATCH_SIZE} synthetic e-commerce transactions for {selected_scenario}. "
            "Ensure unique transaction IDs, strict country-currency pairing (US/USD, GB/GBP, DE/EUR, "
            "PL/PLN, JP/JPY), exact total_amount = round(quantity * unit_price - discount, 2) with "
            "discount <= 50% of subtotal, diverse merchants/categories/notes, all four payment methods "
            "(card, wire_transfer, wallet, bnpl), and roughly 25% suspicious anomaly records."
        )
    )


def create_synthetic_data_genome(
    llm: BaseChatModel,
    system_prompt: SystemPrompt,
    *,
    task_message: HumanMessage | None = None,
) -> SimpleSystemPromptGenome[SyntheticTransactionsBatch]:
    task = task_message or build_synthetic_data_task_message()
    phenotype = SimpleSystemPromptPhenotype(system_prompt=system_prompt, llm=llm)
    return SimpleSystemPromptGenome(
        phenotype=phenotype,
        invocation_schema=SyntheticTransactionsBatch,
        invoke_function=invoke_task_message_function(task, SyntheticTransactionsBatch),
        evaluate_function=evaluate_synthetic_batch_function(llm),
        mutate_function=mutate_prompt_function(MUTATE_PROMPT, llm),
        crossover_function=crossover_prompt_function(CROSSOVER_PROMPT, llm),
    )


def synthetic_data_checkpoint_restore_context(
    llm: BaseChatModel,
    task_message: HumanMessage,
) -> dict[str, Any]:
    """Collaborators a checkpointed synthetic-data genome needs to restore."""
    return {
        "invocation_schema": SyntheticTransactionsBatch,
        "invoke_function": invoke_task_message_function(task_message, SyntheticTransactionsBatch),
        "evaluate_function": evaluate_synthetic_batch_function(llm),
        "mutate_function": mutate_prompt_function(MUTATE_PROMPT, llm),
        "crossover_function": crossover_prompt_function(CROSSOVER_PROMPT, llm),
        "llm": llm,
    }


def create_synthetic_data_initial_population(
    llm: BaseChatModel,
    population_size: int = DEFAULT_POPULATION_SIZE,
    *,
    shared_task: HumanMessage | None = None,
) -> Population[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    task_message = shared_task or build_synthetic_data_task_message()
    return cycle_seeds_initial_population(
        SEED_SYSTEM_PROMPTS,
        lambda seed: create_synthetic_data_genome(llm, seed, task_message=task_message),
        population_size=population_size,
    )


def build_synthetic_data_experiment(
    llm: BaseChatModel,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    shared_task: HumanMessage | None = None,
    checkpoint_dir: str | Path | None = None,
) -> ExperimentBuilder[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    """Assemble the synthetic data experiment without running it."""
    task_message = shared_task or build_synthetic_data_task_message()
    return ExperimentBuilder(
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_synthetic_data_genome(llm, seed, task_message=task_message),
            population_size=population_size,
        ),
        convergence_criterion=iteration_limited_convergence(iterations),
        mutation_policy=random_mutation(mutation_rate),
        reproduction_policy=ReproductionPolicy(
            generational_reproduction(population_size),
            tournament_selection,
        ),
        checkpointer=FilesystemCheckpointer(
            checkpoint_dir,
            restore_context=synthetic_data_checkpoint_restore_context(llm, task_message),
        )
        if checkpoint_dir
        else None,
        experiment_controller=TerminalController(),
    )


def run_synthetic_data_experiment(
    llm: BaseChatModel | None = None,
    *,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    checkpoint_db: str = CHECKPOINT_DB,
    experiment_id: str | None = None,
    websocket_host: str = "localhost",
    websocket_port: int = 8765,
    launch_ui: bool = False,
) -> Population[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    chat_model = llm or init_chat_model(
        model,
        temperature=0.8,
        api_key=load_openai_api_key(api_key=api_key),
    )
    task_message = build_synthetic_data_task_message()
    resolved_experiment_id = experiment_id or str(uuid.uuid4())
    restore_genome = create_synthetic_data_genome(
        chat_model,
        SEED_SYSTEM_PROMPTS[0],
        task_message=task_message,
    )

    builder = ExperimentBuilder(
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_synthetic_data_genome(chat_model, seed, task_message=task_message),
            population_size=population_size,
        ),
        convergence_criterion=iteration_limited_convergence(iterations),
        mutation_policy=random_mutation(mutation_rate),
        reproduction_policy=ReproductionPolicy(
            generational_reproduction(population_size),
            tournament_selection,
        ),
        checkpointer=SqliteCheckpointer(
            db_path=checkpoint_db,
            experiment_id=resolved_experiment_id,
            genome=restore_genome,
        ),
        experiment_controller=WebSocketExperimentController(host=websocket_host, port=websocket_port),
    )
    if launch_ui:
        builder.start_dashboard()

    engine = builder.build().from_checkpoint()
    return engine.run()


def format_synthetic_batch_summary(batch: SyntheticTransactionsBatch) -> str:
    records = batch.records
    valid_count = sum(1 for r in records if is_valid_transaction(r))
    suspicious_count = sum(1 for r in records if r.is_suspicious)
    lines = [
        f"Records: {len(records)} (valid: {valid_count}, suspicious: {suspicious_count})",
    ]
    for record in records[:3]:
        flag = "SUSPICIOUS" if record.is_suspicious else "NORMAL"
        lines.append(
            f"- [{flag}] {record.transaction_id} | {record.merchant_name} ({record.category}) | "
            f"{record.total_amount:.2f} {record.currency} via {record.payment_method}"
        )
    return "\n".join(lines)


def print_best_result(
    population: Population[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch],
) -> None:
    best_genome, best_fitness = max(
        population.get_genome_fitness(),
        key=lambda item: item[1],
    )
    batch = best_genome.invocation
    print("\n=== Best evolved system prompt ===")
    print(render_system_prompt(best_genome.phenotype.system_prompt))
    print(f"\nFitness: {best_fitness:.2f}")
    print("\n=== Sample synthetic dataset summary ===")
    print(format_synthetic_batch_summary(batch))


def main() -> None:
    population = run_synthetic_data_experiment(
        iterations=DEFAULT_ITERATIONS,
        population_size=DEFAULT_POPULATION_SIZE,
        launch_ui=True,
    )
    print_best_result(population)


if __name__ == "__main__":
    main()
