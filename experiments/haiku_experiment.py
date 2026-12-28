from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from random import choice
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from experiments.case_panel import Case, CasePanel, PanelPromptGenome
from experiments.syllables import SYLLABLE_BACKEND, line_can_have_syllables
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
    generational_reproduction,
    iteration_limited_convergence,
    random_mutation,
    tournament_selection,
)
from genai_opt.optimizer_engine.budget import ExperimentBudget, PriceBook, tracked_ainvoke
from genai_opt.optimizer_engine.evaluation_policy import EvaluationPolicy

DEFAULT_ITERATIONS = 5
DEFAULT_MUTATION_RATE = 0.35
DEFAULT_POPULATION_SIZE = 8
DEFAULT_MODEL = "gpt-4o-mini"
CHECKPOINT_DB = ".checkpoints/haiku_experiment.db"

CULTURAL_THEMES = (
    "hanami (cherry blossom viewing) and mono no aware",
    "tsukimi (autumn moon viewing) and harvest gratitude",
    "matsuri (summer festival) lanterns and community",
    "yuki (first snow) and quiet winter stillness",
    "tanabata wishes and the Weaver Star",
)

# Fixed panels. The five themes of the original script count as development data.
TRAIN_THEMES = (
    *CULTURAL_THEMES,
    "hinamatsuri (Girls' Day) dolls and the hope of spring",
    "chanoyu (tea ceremony) and ichi-go ichi-e, one time one meeting",
    "bon odori dance and the return of ancestral spirits",
    "kintsugi repair and the beauty of imperfection",
    "shogatsu (New Year) first shrine visit",
)
VALIDATION_THEMES = (
    "setsubun bean-throwing and the turn of the season",
    "ayame (iris) blooming in the rainy season",
    "ukai cormorant fishing on a summer night",
    "momiji-gari (autumn leaf viewing) at a mountain temple",
    "mochitsuki rice-cake pounding at year end",
)
TEST_THEMES = (
    "hanabi (fireworks) over a summer river",
    "shichi-go-san shrine blessings for children",
    "kodomo no hi carp streamers in the wind",
    "suzumushi (bell cricket) and autumn evenings",
    "furin (wind chimes) in the summer heat",
    "noren curtains at the door of an old shop",
    "ikebana and the beauty of empty space",
    "onsen steam in a snowy village",
    "toro nagashi (floating lanterns) for the dead",
    "shakuhachi flute and distant temple bells",
    "uguisu (bush warbler) and early plum blossom",
    "taue rice-planting songs in flooded paddies",
    "sumi-e ink and a single brush stroke",
    "yatai ramen stall on a winter night",
    "daruma doll and the single painted eye",
)
THEME_SPLITS = {"train": TRAIN_THEMES, "validation": VALIDATION_THEMES, "test": TEST_THEMES}

SEED_SYSTEM_PROMPTS: tuple[str, ...] = (
    "You are a haiku poet. Write three-line poems with seasonal imagery.",
    (
        "You are a student of Matsuo Basho. Write haiku in English that honor "
        "mono no aware and use vivid kigo (season words)."
    ),
    (
        "You are a guide to Japanese aesthetics. Compose haiku that weave "
        "cultural tradition, nature, and wabi-sabi into spare language."
    ),
    (
        "You teach classical haiku. Each poem must have three lines in a "
        "5-7-5 syllable rhythm and reference a living cultural practice."
    ),
    (
        "You are a temple gardener and poet. Write haiku where every image "
        "carries seasonal and spiritual significance from Japanese culture."
    ),
    (
        "You preserve folk haiku traditions. Ground each poem in a specific "
        "custom, festival, or craft and let silence between lines breathe."
    ),
    (
        "You write for a cultural anthology. Haiku must feel poetic, precise, "
        "and rooted in Japanese heritage rather than generic nature verse."
    ),
    (
        "You channel the Shiki-era discipline of haiku. Use concrete sensory "
        "detail and a culturally meaningful turn in the final line."
    ),
)

MUTATE_PROMPT = """\
You evolve system prompts for a haiku-writing assistant.

Improve the prompt below so the model produces more poetic haiku with deeper \
cultural significance: stronger kigo, clearer references to Japanese customs, \
and language that feels spare yet resonant.

Current system prompt:
{system_prompt}

Return one improved system prompt. Keep it concise and actionable."""

CROSSOVER_PROMPT = """\
You combine two system prompts for a haiku-writing assistant.

Merge the best ideas from both into a single prompt that encourages poetic \
haiku with authentic cultural significance.

Prompt A:
{prompt_a}

Prompt B:
{prompt_b}

Return one unified system prompt."""

RUBRIC_VERSION = "haiku-rubric-v2"
RUBRIC_WEIGHTS = {
    "poetic_quality": 0.4,
    "cultural_relevance": 0.3,
    "theme_fit": 0.2,
    "originality": 0.1,
}
FITNESS_RANGE = (0.0, 100.0)

EVALUATE_PROMPT = """\
You are a haiku judge. The poem was written for a given topic.

Give every criterion an integer from 0 to 100:
- poetic_quality: imagery, rhythm, restraint
- cultural_relevance: authentic kigo, tradition and aesthetics of Japanese culture
- theme_fit: how well the poem answers the stated topic
- originality: freshness, rather than cliche nature verse

Also list the cultural references you recognise. Judge only the poem."""


class HaikuOutput(BaseModel):
    line_one: str = Field(description="First line (~5 syllables)")
    line_two: str = Field(description="Second line (~7 syllables)")
    line_three: str = Field(description="Third line (~5 syllables)")


class HaikuEvaluation(BaseModel):
    cultural_reference: list[str] = Field(
        description="List of the Japanese tradition, festival, aesthetic, or symbol referenced"
    )
    poetic_quality: int = Field(description="Imagery, rhythm and restraint, 0 to 100", ge=0, le=100)
    cultural_relevance: int = Field(description="Authenticity of the cultural context, 0 to 100", ge=0, le=100)
    theme_fit: int = Field(description="How well the poem fits the stated topic, 0 to 100", ge=0, le=100)
    originality: int = Field(description="Freshness of the poem, 0 to 100", ge=0, le=100)


def rubric_score(evaluation: HaikuEvaluation) -> float:
    """Weighted 0-100 fitness from the four judged criteria."""
    return sum(weight * getattr(evaluation, name) for name, weight in RUBRIC_WEIGHTS.items())


def _is_valid_haiku_structure(invocation: HaikuOutput) -> bool:
    return (
        line_can_have_syllables(invocation.line_one, 5)
        and line_can_have_syllables(invocation.line_two, 7)
        and line_can_have_syllables(invocation.line_three, 5)
    )


_THEME_IN_TASK = re.compile(r"Write a haiku about (.+?)\. The poem should")


def haiku_theme(task: HumanMessage) -> str:
    """The topic of a task built by :func:`build_haiku_task_message`."""
    text = str(task.content)
    match = _THEME_IN_TASK.search(text)
    return match.group(1) if match else text


def evaluate_haiku_function(
    llm: BaseChatModel,
    theme: str | None = None,
) -> Callable[[HaikuOutput], Awaitable[float | AdapterResult[float]]]:
    """Score a haiku from 0 to 100. A wrong syllable pattern scores 0 without a judge call."""

    async def evaluate(invocation: HaikuOutput) -> float | AdapterResult[float]:
        if not _is_valid_haiku_structure(invocation):
            return AdapterResult(0.0, diagnostics={"valid_structure": False, "syllable_backend": SYLLABLE_BACKEND})

        haiku = f"{invocation.line_one}\n{invocation.line_two}\n{invocation.line_three}"
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", EVALUATE_PROMPT),
                ("human", "Topic: {topic}\n\nPoem:\n{haiku}"),
            ]
        )
        structured_llm = llm.with_structured_output(HaikuEvaluation, include_raw=True)
        result = await tracked_ainvoke(
            llm, prompt_template | structured_llm, {"haiku": haiku, "topic": theme or "any Japanese cultural theme"}
        )
        evaluation = extract_parsed(result)
        return AdapterResult(
            rubric_score(evaluation),
            raw=result,
            diagnostics={
                "valid_structure": True,
                "syllable_backend": SYLLABLE_BACKEND,
                "poetic_quality": evaluation.poetic_quality,
                "cultural_relevance": evaluation.cultural_relevance,
                "theme_fit": evaluation.theme_fit,
                "originality": evaluation.originality,
                "reference_count": len(evaluation.cultural_reference),
            },
        )

    return evaluate


def build_haiku_task_message(theme: str | None = None) -> HumanMessage:
    topic = theme or choice(CULTURAL_THEMES)
    return HumanMessage(
        content=(
            f"Write a haiku about {topic}. "
            "The poem should feel poetic, observe 5-7-5 syllable rhythm in English, "
            "and carry genuine cultural significance rather than generic nature imagery."
        )
    )


def create_haiku_genome(
    llm: BaseChatModel,
    system_prompt: SystemPrompt,
    *,
    task_message: HumanMessage | None = None,
) -> SimpleSystemPromptGenome[HaikuOutput]:
    task = task_message or build_haiku_task_message()
    phenotype = SimpleSystemPromptPhenotype(system_prompt=system_prompt, llm=llm)
    return SimpleSystemPromptGenome(
        phenotype=phenotype,
        invocation_schema=HaikuOutput,
        invoke_function=invoke_task_message_function(task, HaikuOutput),
        evaluate_function=evaluate_haiku_function(llm, haiku_theme(task)),
        mutate_function=mutate_prompt_function(MUTATE_PROMPT, llm),
        crossover_function=crossover_prompt_function(CROSSOVER_PROMPT, llm),
    )


def haiku_checkpoint_restore_context(
    llm: BaseChatModel,
    task_message: HumanMessage,
) -> dict[str, Any]:
    """Collaborators a checkpointed haiku genome needs but cannot serialize."""
    return {
        "invocation_schema": HaikuOutput,
        "invoke_function": invoke_task_message_function(task_message, HaikuOutput),
        "evaluate_function": evaluate_haiku_function(llm, haiku_theme(task_message)),
        "mutate_function": mutate_prompt_function(MUTATE_PROMPT, llm),
        "crossover_function": crossover_prompt_function(CROSSOVER_PROMPT, llm),
        "llm": llm,
    }


def create_initial_population(
    llm: BaseChatModel,
    population_size: int = DEFAULT_POPULATION_SIZE,
    *,
    shared_task: HumanMessage | None = None,
) -> Population[SimpleSystemPromptPhenotype, HaikuOutput]:
    task_message = shared_task or build_haiku_task_message()
    return cycle_seeds_initial_population(
        SEED_SYSTEM_PROMPTS,
        lambda seed: create_haiku_genome(llm, seed, task_message=task_message),
        population_size=population_size,
    )


def haiku_panel(
    split: str = "train",
    *,
    repeats: int = 1,
    themes: tuple[str, ...] | None = None,
) -> CasePanel:
    """A fixed panel with one case per cultural theme. Every candidate sees the same themes."""
    chosen = themes if themes is not None else THEME_SPLITS[split]
    cases = tuple(Case(case_id=f"{split}-theme-{n}", text=theme, group=theme) for n, theme in enumerate(chosen))
    return CasePanel(name="haiku-themes", split=split, cases=cases, repeats=repeats, version=RUBRIC_VERSION)  # type: ignore[arg-type]


def create_haiku_panel_genome(
    llm: BaseChatModel,
    system_prompt: SystemPrompt,
    panel: CasePanel,
) -> PanelPromptGenome:
    """A haiku prompt scored on every theme of ``panel`` (cases weigh equally)."""
    return PanelPromptGenome(
        SimpleSystemPromptPhenotype(system_prompt=system_prompt, llm=llm),
        **haiku_panel_functions(llm, panel),
    )


def haiku_panel_functions(llm: BaseChatModel, panel: CasePanel) -> dict[str, Any]:
    """Collaborators of a panel genome, also needed to restore one from a checkpoint."""

    async def invoke(phenotype: SimpleSystemPromptPhenotype, case: Case):
        return await invoke_task_message_function(build_haiku_task_message(case.text), HaikuOutput)(phenotype)

    async def evaluate(invocation: HaikuOutput, case: Case):
        return await evaluate_haiku_function(llm, case.text)(invocation)

    return {
        "panel": panel,
        "case_invoke_function": invoke,
        "case_evaluate_function": evaluate,
        "mutate_function": mutate_prompt_function(MUTATE_PROMPT, llm),
        "crossover_function": crossover_prompt_function(CROSSOVER_PROMPT, llm),
    }


def _panel_context(llm: BaseChatModel, panel: CasePanel) -> EvaluationContext:
    config = llm_to_config(llm)
    return EvaluationContext(
        task_id=f"haiku-panel-{panel.fingerprint()}",
        task_text=" | ".join(case.text for case in panel.cases),
        dataset_version=panel.version,
        split=panel.split,
        model=config.get("model", llm._llm_type),
        temperature=config.get("temperature"),
        max_tokens=config.get("max_tokens"),
        judge=config.get("model", llm._llm_type),
        rubric_version=f"{RUBRIC_VERSION}+{SYLLABLE_BACKEND}",
        schema_version="HaikuOutput-v1",
    )


def build_haiku_panel_experiment(
    llm: BaseChatModel,
    *,
    panel: CasePanel | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    checkpoint_dir: str | Path | None = None,
    budget: ExperimentBudget | None = None,
    prices: PriceBook | None = None,
    evaluation_policy: EvaluationPolicy | None = None,
    replacement_policy: ReplacementPolicy | None = None,
) -> ExperimentBuilder[SimpleSystemPromptPhenotype, Any]:
    """Assemble a panel experiment: every genome is scored on the same themes.

    Combine ``BoundedEvaluation()`` with ``truncation_replacement(k)`` to skip
    themes for candidates that provably cannot reach the survivors.
    """
    panel = panel or haiku_panel()
    functions = haiku_panel_functions(llm, panel)
    return ExperimentBuilder(
        evaluation_context=_panel_context(llm, panel),
        budget=budget,
        prices=prices,
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: PanelPromptGenome(
                SimpleSystemPromptPhenotype(system_prompt=seed, llm=llm),
                **functions,
            ),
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


def _haiku_context(llm: BaseChatModel, task: HumanMessage) -> EvaluationContext:
    config = llm_to_config(llm)
    return EvaluationContext(
        task_id="haiku",
        task_text=str(task.content),
        model=config.get("model", llm._llm_type),
        temperature=config.get("temperature"),
        max_tokens=config.get("max_tokens"),
        judge=config.get("model", llm._llm_type),
        rubric_version=f"{RUBRIC_VERSION}+{SYLLABLE_BACKEND}",
        schema_version="HaikuOutput-v1",
    )


def _task(shared: HumanMessage | None, saved: EvaluationContext | None) -> HumanMessage:
    if shared is not None:
        return shared
    if saved is not None:
        return HumanMessage(content=saved.task_text)
    return build_haiku_task_message()


def build_haiku_experiment(
    llm: BaseChatModel,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    shared_task: HumanMessage | None = None,
    checkpoint_dir: str | Path | None = None,
    budget: ExperimentBudget | None = None,
    prices: PriceBook | None = None,
    reuse_evaluations: bool = False,
    replacement_policy: ReplacementPolicy | None = None,
) -> ExperimentBuilder[SimpleSystemPromptPhenotype, HaikuOutput]:
    """Assemble the experiment without running it.

    Prefer this with a stub or recorded chat model: it takes the model as an
    argument and restores the task from an optional checkpoint. Pass ``elitist_replacement(1)`` as
    ``replacement_policy`` to retain the best parent in every generation.
    """
    saved = FilesystemCheckpointer(checkpoint_dir).saved_context() if checkpoint_dir else None
    task_message = _task(shared_task, saved)
    return ExperimentBuilder(
        evaluation_context=_haiku_context(llm, task_message),
        budget=budget,
        prices=prices,
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_haiku_genome(llm, seed, task_message=task_message),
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
            restore_context=haiku_checkpoint_restore_context(llm, task_message),
        )
        if checkpoint_dir
        else None,
        experiment_controller=TerminalController(),
        reuse_evaluations=reuse_evaluations,
        replacement_policy=replacement_policy,
    )


def run_haiku_experiment(
    llm: BaseChatModel | None = None,
    *,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    checkpoint_db: str = CHECKPOINT_DB,
    budget: ExperimentBudget | None = None,
    prices: PriceBook | None = None,
    shared_task: HumanMessage | None = None,
    experiment_id: str | None = None,
    websocket_host: str = "localhost",
    websocket_port: int = 8765,
    launch_ui: bool = False,
    reuse_evaluations: bool = False,
    replacement_policy: ReplacementPolicy | None = None,
) -> Population[SimpleSystemPromptPhenotype, HaikuOutput]:
    chat_model = llm or init_chat_model(
        model,
        temperature=0.8,
        api_key=load_openai_api_key(api_key=api_key),
        **({"max_retries": 0, "max_tokens": 512} if budget else {}),
    )
    resolved_experiment_id = experiment_id or str(uuid.uuid4())
    saved = SqliteCheckpointer(checkpoint_db, resolved_experiment_id).saved_context()
    task_message = _task(shared_task, saved)

    builder = ExperimentBuilder(
        evaluation_context=_haiku_context(chat_model, task_message),
        budget=budget,
        prices=prices,
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_haiku_genome(chat_model, seed, task_message=task_message),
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
            restore_context=haiku_checkpoint_restore_context(chat_model, task_message),
        ),
        experiment_controller=WebSocketExperimentController(host=websocket_host, port=websocket_port),
        reuse_evaluations=reuse_evaluations,
        replacement_policy=replacement_policy,
    )
    if launch_ui:
        builder.start_dashboard()

    engine = builder.build().from_checkpoint()
    return engine.run()


def format_haiku(haiku: HaikuOutput) -> str:
    return f"{haiku.line_one}\n{haiku.line_two}\n{haiku.line_three}"


def print_best_result(population: Population[SimpleSystemPromptPhenotype, HaikuOutput]) -> None:
    best_genome, best_fitness = max(
        population.get_genome_fitness(),
        key=lambda item: item[1],
    )
    haiku = best_genome.invocation
    print("\n=== Best evolved system prompt ===")
    print(render_system_prompt(best_genome.phenotype.system_prompt))
    print(f"\nFitness: {best_fitness:.2f}")
    print("\n=== Sample haiku ===")
    print(format_haiku(haiku))


def main() -> None:
    population = run_haiku_experiment(
        iterations=DEFAULT_ITERATIONS,
        population_size=DEFAULT_POPULATION_SIZE,
        launch_ui=True,
    )
    print_best_result(population)


if __name__ == "__main__":
    main()
