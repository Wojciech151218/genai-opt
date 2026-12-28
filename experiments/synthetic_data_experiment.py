from __future__ import annotations

import re
import statistics
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from random import choice
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from experiments.case_panel import Case, CasePanel, LocalScore, PanelPromptGenome
from genai_opt.adapters.simple_system_prompt_genome import (
    SimpleSystemPromptGenome,
    SimpleSystemPromptPhenotype,
    SystemPrompt,
    crossover_prompt_function,
    invoke_task_message_function,
    mutate_prompt_function,
    render_system_prompt,
)
from genai_opt.adapters.simple_system_prompt_genome.helpers import AdapterResult, extract_parsed, llm_to_config
from genai_opt.env import load_openai_api_key
from genai_opt.optimizer_engine import (
    EvaluationContext,
    ExperimentBuilder,
    FilesystemCheckpointer,
    Population,
    ReplacementPolicy,
    ReproductionPolicy,
    SqliteCheckpointer,
    TerminalController,
    WebSocketExperimentController,
    cycle_seeds_initial_population,
    cycle_seeds_initial_population_strategy,
    elitist_replacement,
    generational_reproduction,
    iteration_limited_convergence,
    random_mutation,
    tournament_selection,
)
from genai_opt.optimizer_engine.budget import ExperimentBudget, PriceBook, tracked_ainvoke
from genai_opt.optimizer_engine.evaluation_policy import EvaluationPolicy

DEFAULT_ITERATIONS = 5
DEFAULT_MUTATION_RATE = 0.35
DEFAULT_POPULATION_SIZE = 6
DEFAULT_MODEL = "gpt-4o-mini"
CHECKPOINT_DB = ".checkpoints/synthetic_data_experiment.db"

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "US": "USD",
    "GB": "GBP",
    "DE": "EUR",
    "PL": "PLN",
    "JP": "JPY",
}
ALL_PAYMENT_METHODS: frozenset[str] = frozenset({"card", "wire_transfer", "wallet", "bnpl"})

TARGET_BATCH_SIZE = 8
MIN_BATCH_SIZE = 6
MAX_BATCH_SIZE = 12
MIN_VALID_RECORD_RATIO = 0.25
JUDGE_MIN_DETERMINISTIC_SCORE = 52.0
MAX_DISCOUNT_RATIO = 0.50
AMOUNT_TOLERANCE = 0.02
TARGET_SUSPICIOUS_RATIO = 0.25
TARGET_UNIQUE_CATEGORIES = 5
MIN_SUSPICIOUS_NOTE_WORDS = 6
MIN_NORMAL_NOTE_WORDS = 4

SYNTHETIC_SCENARIOS: tuple[str, ...] = (
    "cross-border consumer electronics, SaaS subscriptions, and travel bookings",
    "seasonal retail flash sales spanning groceries, fashion, home office, and luxury goods",
    "digital marketplace orders mixing everyday micro-purchases with high-ticket orders",
    "omnichannel retail transactions across North America, Europe, and Japan",
)

# Scenario families. Paraphrases of one family share a group and must stay in one split.
SCENARIO_FAMILIES: dict[str, tuple[str, ...]] = {
    "cross-border-tech": (
        SYNTHETIC_SCENARIOS[0],
        "cross-border laptops, mobile data plans, and airline tickets",
    ),
    "flash-sales": (
        SYNTHETIC_SCENARIOS[1],
        "limited-time retail promotions on clothing, kitchenware, furniture, and jewellery",
    ),
    "marketplace-mix": (
        SYNTHETIC_SCENARIOS[2],
        "an online marketplace combining low-cost accessories with occasional expensive collectibles",
    ),
    "omnichannel": (
        SYNTHETIC_SCENARIOS[3],
        "stores and web shops selling to customers in the United States, Germany, and Japan",
    ),
    "subscriptions": (
        "streaming, cloud storage, and online learning subscriptions billed in several currencies",
        "monthly software licences and game passes paid by card and digital wallet",
    ),
    "services": (
        "food delivery, ride hailing, and event ticketing across several European cities",
        "hotel stays, car rentals, and concert tickets booked from different countries",
    ),
}
SCENARIO_SPLITS: dict[str, str] = {
    "cross-border-tech": "train",
    "flash-sales": "train",
    "subscriptions": "train",
    "marketplace-mix": "validation",
    "omnichannel": "test",
    "services": "test",
}

SEED_SYSTEM_PROMPTS: tuple[str, ...] = (
    "You generate synthetic e-commerce transaction records for analytics testing.",
    (
        "You create retail order datasets. Keep transaction IDs unique and ensure "
        "total amounts align with unit prices, quantities, and discounts."
    ),
    (
        "You simulate international online shopping across US, UK, German, Polish, "
        "and Japanese markets using local settlement currencies."
    ),
    (
        "You generate payment risk benchmark data containing mostly legitimate orders "
        "and a smaller fraction of suspicious cases."
    ),
    (
        "You synthesize retail transactions spanning varied merchants, product categories, "
        "order sizes, and modern payment channels."
    ),
    (
        "You produce e-commerce transaction logs with contextual notes explaining routine "
        "purchases or concrete fraud indicators."
    ),
)

MUTATE_PROMPT = """\
You evolve system prompts for a synthetic e-commerce dataset generator.

Refine the prompt below by introducing or sharpening 1-2 concrete rules from \
the following quality dimensions that are weak or missing in the current prompt:
- Compact batch sizing (target 8 records with unique transaction IDs).
- Exact cross-field math (total_amount = round(quantity * unit_price - discount, 2) \
with discount capped at 50% of subtotal).
- Strict regional currency pairing across US/USD, GB/GBP, DE/EUR, PL/PLN, and JP/JPY.
- Payment channel coverage using exact identifiers: card, wire_transfer, wallet, bnpl.
- Target anomaly ratio (~25% is_suspicious=true) with specific 6+ word fraud rationales \
in risk_note and distinct non-repetitive wording across rows.
- Wide price dispersion and diverse realistic merchants/categories.

Current system prompt:
{system_prompt}

Return one improved, concise system prompt."""

CROSSOVER_PROMPT = """\
You combine two system prompts for a synthetic e-commerce dataset generator.

Synthesize the complementary constraints, diversity rules, regional/payment conventions, \
and anomaly instructions from both parents into one concise, unified system prompt.

Prompt A:
{prompt_a}

Prompt B:
{prompt_b}

Return one unified system prompt."""

EVALUATE_PROMPT = """\
You are a senior data quality and fraud-analytics judge evaluating a synthetic \
e-commerce transaction batch.

Score the dataset on two dimensions from 0 to 100:
1. domain_realism: Realistic merchant names, categories, prices, and currencies \
without generic placeholders ("Merchant 1", "Item A") or random gibberish.
2. anomaly_plausibility: Records with is_suspicious=true describe concrete, plausible \
fraud signals in risk_note matching amount, country, and payment method, while normal \
records have natural routine notes.
"""

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class SyntheticTransaction(BaseModel):
    transaction_id: str = Field(description="Transaction identifier")
    customer_id: str = Field(description="Customer identifier")
    merchant_name: str = Field(description="Merchant name")
    category: str = Field(description="Product or service category")
    country: str = Field(description="Two-letter ISO country code")
    currency: str = Field(description="Three-letter ISO currency code")
    payment_method: str = Field(description="Payment method identifier")
    quantity: int = Field(ge=1, le=50, description="Units purchased")
    unit_price: float = Field(gt=0, description="Unit price")
    discount: float = Field(ge=0, description="Order discount amount")
    total_amount: float = Field(gt=0, description="Final net transaction amount")
    is_suspicious: bool = Field(description="Whether the transaction is anomalous")
    risk_note: str = Field(description="Analytical note on transaction context or risk")


class SyntheticTransactionsBatch(BaseModel):
    records: list[SyntheticTransaction] = Field(description="Generated synthetic e-commerce transactions")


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

    country = record.country.strip().upper()
    currency = record.currency.strip().upper()
    if COUNTRY_CURRENCY_MAP.get(country) != currency:
        return False

    method = record.payment_method.strip().lower()
    if method not in ALL_PAYMENT_METHODS:
        return False

    subtotal = record.quantity * record.unit_price
    if record.discount < 0 or record.discount > subtotal * MAX_DISCOUNT_RATIO + 1e-6:
        return False

    expected_total = round(subtotal - record.discount, 2)
    if expected_total <= 0 or abs(record.total_amount - expected_total) > AMOUNT_TOLERANCE:
        return False

    note_words = _WORD_RE.findall(record.risk_note)
    min_words = MIN_SUSPICIOUS_NOTE_WORDS if record.is_suspicious else MIN_NORMAL_NOTE_WORDS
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
    constraint_score = 30.0 * (0.85 * (valid_ratio**1.5) + 0.15 * size_alignment)

    unique_customers_ratio = len({r.customer_id.strip().lower() for r in records}) / count
    unique_merchants_ratio = len({r.merchant_name.strip().lower() for r in records}) / count
    unique_categories_ratio = min(
        len({r.category.strip().lower() for r in records}) / TARGET_UNIQUE_CATEGORIES,
        1.0,
    )
    supported_countries = {r.country.strip().upper() for r in records} & set(COUNTRY_CURRENCY_MAP)
    country_coverage = len(supported_countries) / len(COUNTRY_CURRENCY_MAP)
    entity_diversity = (
        unique_customers_ratio + unique_merchants_ratio + unique_categories_ratio + country_coverage
    ) / 4.0
    note_diversity = _mean_pairwise_jaccard_distance([r.risk_note for r in records])
    amount_spread = _amount_spread_ratio([r.total_amount for r in records])
    diversity_score = 10.0 * entity_diversity + 10.0 * note_diversity + 5.0 * amount_spread

    suspicious_ratio = sum(1 for r in records if r.is_suspicious) / count
    anomaly_alignment = max(
        0.0,
        1.0 - abs(suspicious_ratio - TARGET_SUSPICIOUS_RATIO) / TARGET_SUSPICIOUS_RATIO,
    )
    used_methods = {r.payment_method.strip().lower() for r in records} & ALL_PAYMENT_METHODS
    method_coverage = len(used_methods) / len(ALL_PAYMENT_METHODS)
    distribution_score = 9.0 * anomaly_alignment + 6.0 * method_coverage

    return DeterministicScoreBreakdown(
        constraint_score=constraint_score,
        diversity_score=diversity_score,
        distribution_score=distribution_score,
    )


LOCAL_SCORE_MAX = 70.0
JUDGE_SCORE_MAX = 30.0
FITNESS_RANGE = (0.0, LOCAL_SCORE_MAX + JUDGE_SCORE_MAX)
RUBRIC_VERSION = "synthetic-transactions-v2"


def local_synthetic_score(
    batch: SyntheticTransactionsBatch,
    *,
    judge_min_deterministic_score: float = JUDGE_MIN_DETERMINISTIC_SCORE,
) -> LocalScore:
    """The free part ``D`` in ``[0, 70]`` and what the judge could still add.

    A batch failing the gate scores ``D = 0``; a batch below the judge threshold
    keeps its ``D``. Neither is sent to the judge, so ``J = 0`` for both. Before
    the judge runs, the final fitness lies in ``[D, D + 30]``.
    """
    if not passes_deterministic_gate(batch):
        return LocalScore(
            0.0,
            JUDGE_SCORE_MAX,
            skip_judge=True,
            diagnostics={"gate_passed": False, "local_score": 0.0, "judged": False},
        )
    breakdown = score_batch_deterministically(batch)
    return LocalScore(
        breakdown.total,
        JUDGE_SCORE_MAX,
        skip_judge=breakdown.total < judge_min_deterministic_score,
        diagnostics={
            "gate_passed": True,
            "constraint_score": breakdown.constraint_score,
            "diversity_score": breakdown.diversity_score,
            "distribution_score": breakdown.distribution_score,
            "local_score": breakdown.total,
            "judged": breakdown.total >= judge_min_deterministic_score,
        },
    )


def judge_synthetic_batch_function(
    llm: BaseChatModel,
) -> Callable[[SyntheticTransactionsBatch, Any, LocalScore], Awaitable[AdapterResult[float]]]:
    """The paid judge part ``J`` in ``[0, 30]``, routed through the budget accounting."""

    async def judge(batch: SyntheticTransactionsBatch, _case: Any, _local: LocalScore) -> AdapterResult[float]:
        return await _judge_part(llm, batch)

    return judge


async def _judge_part(llm: BaseChatModel, batch: SyntheticTransactionsBatch) -> AdapterResult[float]:
    prompt_template = ChatPromptTemplate.from_messages([("system", EVALUATE_PROMPT), ("human", "{batch_json}")])
    structured_llm = llm.with_structured_output(SyntheticBatchEvaluation, include_raw=True)
    result = await tracked_ainvoke(llm, prompt_template | structured_llm, {"batch_json": batch.model_dump_json()})
    evaluation = extract_parsed(result)
    part = JUDGE_SCORE_MAX * (0.5 * evaluation.domain_realism + 0.5 * evaluation.anomaly_plausibility) / 100.0
    return AdapterResult(
        part,
        raw=result,
        diagnostics={
            "domain_realism": evaluation.domain_realism,
            "anomaly_plausibility": evaluation.anomaly_plausibility,
            "judge_score": part,
        },
    )


def evaluate_synthetic_batch_function(
    llm: BaseChatModel,
    *,
    judge_min_deterministic_score: float = JUDGE_MIN_DETERMINISTIC_SCORE,
) -> Callable[[SyntheticTransactionsBatch], Awaitable[float | AdapterResult[float]]]:
    """Fitness ``D + J`` of one batch. Components are exported as diagnostics."""

    async def evaluate(invocation: SyntheticTransactionsBatch) -> float | AdapterResult[float]:
        local = local_synthetic_score(invocation, judge_min_deterministic_score=judge_min_deterministic_score)
        if local.skip_judge:
            return AdapterResult(local.score, diagnostics={**local.diagnostics, "judge_score": 0.0})
        judged = await _judge_part(llm, invocation)
        return AdapterResult(
            local.score + judged.value,
            raw=judged.raw,
            diagnostics={**local.diagnostics, **judged.diagnostics},
        )

    return evaluate


def build_synthetic_data_task_message(scenario: str | None = None) -> HumanMessage:
    selected_scenario = scenario or choice(SYNTHETIC_SCENARIOS)
    return HumanMessage(
        content=(
            "Generate a realistic batch of synthetic international e-commerce transactions "
            f"for fraud-analytics benchmarking across {selected_scenario}."
        )
    )


def synthetic_panel(split: str = "train", *, repeats: int = 1) -> CasePanel:
    """A fixed panel of scenarios for one split. Families never cross splits."""
    cases = tuple(
        Case(case_id=f"{family}-{n}", text=scenario, group=family)
        for family, scenarios in SCENARIO_FAMILIES.items()
        if SCENARIO_SPLITS[family] == split
        for n, scenario in enumerate(scenarios)
    )
    return CasePanel(name="synthetic-scenarios", split=split, cases=cases, repeats=repeats, version=RUBRIC_VERSION)  # type: ignore[arg-type]


def synthetic_panel_functions(
    llm: BaseChatModel,
    panel: CasePanel,
    *,
    judge_llm: BaseChatModel | None = None,
    judge_min_deterministic_score: float = JUDGE_MIN_DETERMINISTIC_SCORE,
) -> dict[str, Any]:
    """Collaborators of a panel genome, also needed to restore one from a checkpoint."""

    async def invoke(phenotype: SimpleSystemPromptPhenotype, case: Case):
        return await invoke_task_message_function(
            build_synthetic_data_task_message(case.text), SyntheticTransactionsBatch
        )(phenotype)

    async def evaluate(batch: SyntheticTransactionsBatch, _case: Case):
        local = local_synthetic_score(batch, judge_min_deterministic_score=judge_min_deterministic_score)
        return AdapterResult(local)

    return {
        "panel": panel,
        "case_invoke_function": invoke,
        "case_evaluate_function": evaluate,
        "case_judge_function": judge_synthetic_batch_function(judge_llm or llm),
        "mutate_function": mutate_prompt_function(MUTATE_PROMPT, llm),
        "crossover_function": crossover_prompt_function(CROSSOVER_PROMPT, llm),
    }


def _synthetic_panel_context(llm: BaseChatModel, judge: BaseChatModel, panel: CasePanel) -> EvaluationContext:
    config = llm_to_config(llm)
    return EvaluationContext(
        task_id=f"synthetic-panel-{panel.fingerprint()}",
        task_text=" | ".join(case.text for case in panel.cases),
        dataset_version=panel.version,
        split=panel.split,
        model=config.get("model", llm._llm_type),
        temperature=config.get("temperature"),
        max_tokens=config.get("max_tokens"),
        judge=llm_to_config(judge).get("model", judge._llm_type),
        rubric_version=f"{RUBRIC_VERSION}:gate={JUDGE_MIN_DETERMINISTIC_SCORE}",
        schema_version="SyntheticTransactionsBatch-v1",
    )


def build_synthetic_panel_experiment(
    llm: BaseChatModel,
    *,
    panel: CasePanel | None = None,
    judge_llm: BaseChatModel | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    checkpoint_dir: str | Path | None = None,
    budget: ExperimentBudget | None = None,
    prices: PriceBook | None = None,
    evaluation_policy: EvaluationPolicy | None = None,
    replacement_policy: ReplacementPolicy | None = None,
) -> ExperimentBuilder[SimpleSystemPromptPhenotype, Any]:
    """Assemble a scenario-panel experiment. Pair ``BoundedEvaluation`` with ``truncation_replacement(k)``.

    Before the judge runs, a scenario's score lies in ``[D, D + 30]``, so the
    judge is skipped for a candidate whose best possible mean cannot reach the
    survivors.
    """
    panel = panel or synthetic_panel()
    functions = synthetic_panel_functions(llm, panel, judge_llm=judge_llm)
    return ExperimentBuilder(
        evaluation_context=_synthetic_panel_context(llm, judge_llm or llm, panel),
        budget=budget,
        prices=prices,
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: PanelPromptGenome(SimpleSystemPromptPhenotype(system_prompt=seed, llm=llm), **functions),
            population_size=population_size,
        ),
        convergence_criterion=iteration_limited_convergence(iterations),
        mutation_policy=random_mutation(mutation_rate),
        reproduction_policy=ReproductionPolicy(generational_reproduction(population_size), tournament_selection),
        checkpointer=FilesystemCheckpointer(checkpoint_dir, restore_context={**functions, "llm": llm})
        if checkpoint_dir
        else None,
        experiment_controller=TerminalController(),
        evaluation_policy=evaluation_policy,
        replacement_policy=replacement_policy,
    )


def create_synthetic_data_genome(
    llm: BaseChatModel,
    system_prompt: SystemPrompt,
    *,
    task_message: HumanMessage | None = None,
    judge_llm: BaseChatModel | None = None,
) -> SimpleSystemPromptGenome[SyntheticTransactionsBatch]:
    task = task_message or build_synthetic_data_task_message()
    evaluator_model = judge_llm or llm
    phenotype = SimpleSystemPromptPhenotype(system_prompt=system_prompt, llm=llm)
    return SimpleSystemPromptGenome(
        phenotype=phenotype,
        invocation_schema=SyntheticTransactionsBatch,
        invoke_function=invoke_task_message_function(task, SyntheticTransactionsBatch),
        evaluate_function=evaluate_synthetic_batch_function(evaluator_model),
        mutate_function=mutate_prompt_function(MUTATE_PROMPT, llm),
        crossover_function=crossover_prompt_function(CROSSOVER_PROMPT, llm),
    )


def synthetic_data_checkpoint_restore_context(
    llm: BaseChatModel,
    task_message: HumanMessage,
    *,
    judge_llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Collaborators a checkpointed synthetic-data genome needs to restore."""
    evaluator_model = judge_llm or llm
    return {
        "invocation_schema": SyntheticTransactionsBatch,
        "invoke_function": invoke_task_message_function(task_message, SyntheticTransactionsBatch),
        "evaluate_function": evaluate_synthetic_batch_function(evaluator_model),
        "mutate_function": mutate_prompt_function(MUTATE_PROMPT, llm),
        "crossover_function": crossover_prompt_function(CROSSOVER_PROMPT, llm),
        "llm": llm,
    }


def create_synthetic_data_initial_population(
    llm: BaseChatModel,
    population_size: int = DEFAULT_POPULATION_SIZE,
    *,
    shared_task: HumanMessage | None = None,
    judge_llm: BaseChatModel | None = None,
) -> Population[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    task_message = shared_task or build_synthetic_data_task_message()
    return cycle_seeds_initial_population(
        SEED_SYSTEM_PROMPTS,
        lambda seed: create_synthetic_data_genome(
            llm,
            seed,
            task_message=task_message,
            judge_llm=judge_llm,
        ),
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
    judge_llm: BaseChatModel | None = None,
    reuse_evaluations: bool = True,
    replacement_policy: ReplacementPolicy | None = None,
) -> ExperimentBuilder[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    """Assemble the synthetic data experiment without running it."""
    task_message = shared_task or build_synthetic_data_task_message()
    resolved_replacement = replacement_policy if replacement_policy is not None else elitist_replacement(1)
    return ExperimentBuilder(
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_synthetic_data_genome(
                llm,
                seed,
                task_message=task_message,
                judge_llm=judge_llm,
            ),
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
            restore_context=synthetic_data_checkpoint_restore_context(
                llm,
                task_message,
                judge_llm=judge_llm,
            ),
        )
        if checkpoint_dir
        else None,
        experiment_controller=TerminalController(),
        reuse_evaluations=reuse_evaluations,
        replacement_policy=resolved_replacement,
    )


def run_synthetic_data_experiment(
    llm: BaseChatModel | None = None,
    *,
    judge_llm: BaseChatModel | None = None,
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
    reuse_evaluations: bool = True,
    replacement_policy: ReplacementPolicy | None = None,
) -> Population[SimpleSystemPromptPhenotype, SyntheticTransactionsBatch]:
    resolved_key = None if llm is not None else load_openai_api_key(api_key=api_key)
    chat_model = llm or init_chat_model(
        model,
        temperature=0.8,
        api_key=resolved_key,
    )
    resolved_judge = judge_llm or (
        llm
        if llm is not None
        else init_chat_model(
            model,
            temperature=0.0,
            api_key=resolved_key,
        )
    )
    task_message = build_synthetic_data_task_message()
    resolved_experiment_id = experiment_id or str(uuid.uuid4())
    resolved_replacement = replacement_policy if replacement_policy is not None else elitist_replacement(1)
    restore_genome = create_synthetic_data_genome(
        chat_model,
        SEED_SYSTEM_PROMPTS[0],
        task_message=task_message,
        judge_llm=resolved_judge,
    )

    builder = ExperimentBuilder(
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_synthetic_data_genome(
                chat_model,
                seed,
                task_message=task_message,
                judge_llm=resolved_judge,
            ),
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
        reuse_evaluations=reuse_evaluations,
        replacement_policy=resolved_replacement,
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
