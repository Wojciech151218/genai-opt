from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate
from pydantic import BaseModel

from genai_opt.adapters.simple_system_prompt_genome.helpers import (
    AdapterResult,
    build_invoke_chat_prompt,
    ensure_prompt_template,
    extract_parsed,
    extract_score,
    format_invocation_for_evaluation,
    render_system_prompt,
)
from genai_opt.adapters.simple_system_prompt_genome.types import (
    EvaluationScore,
    InvSchema,
    SimpleSystemPromptPhenotype,
    SystemPromptMutation,
)
from genai_opt.optimizer_engine.budget import BudgetExceeded, tracked_ainvoke, tracked_invoke
from genai_opt.optimizer_engine.history import experiment_random


def llm_mutate_function(
    llm_with_probabilities: dict[BaseChatModel, float],
) -> Callable[[SimpleSystemPromptPhenotype], SimpleSystemPromptPhenotype]:
    if not llm_with_probabilities:
        raise ValueError("llm_with_probabilities must not be empty")
    if abs(sum(llm_with_probabilities.values()) - 1.0) > 1e-9:
        raise ValueError("llm_with_probabilities must sum to 1")

    def mutate(phenotype: SimpleSystemPromptPhenotype) -> SimpleSystemPromptPhenotype:
        llm = experiment_random().choices(
            list(llm_with_probabilities.keys()),
            weights=list(llm_with_probabilities.values()),
        )[0]
        return SimpleSystemPromptPhenotype(
            system_prompt=phenotype.system_prompt,
            llm=llm,
        )

    return mutate


def mutate_prompt_function(
    prompt_message_str: str,
    llm: BaseChatModel,
) -> Callable[[SimpleSystemPromptPhenotype], AdapterResult[SimpleSystemPromptPhenotype]]:
    def mutate(phenotype: SimpleSystemPromptPhenotype) -> AdapterResult[SimpleSystemPromptPhenotype]:
        prompt = ChatPromptTemplate.from_messages([SystemMessagePromptTemplate.from_template(prompt_message_str)])
        structured_llm = llm.with_structured_output(SystemPromptMutation, include_raw=True)
        result = tracked_invoke(
            llm, prompt | structured_llm, {"system_prompt": render_system_prompt(phenotype.system_prompt)}
        )
        mutation = extract_parsed(result)
        return AdapterResult(
            SimpleSystemPromptPhenotype(
                system_prompt=mutation.system_prompt,
                llm=phenotype.llm,
            ),
            raw=result,
        )

    return mutate


def crossover_prompt_function(
    prompt_message_str: str,
    llm: BaseChatModel,
) -> Callable[
    [SimpleSystemPromptPhenotype, SimpleSystemPromptPhenotype],
    AdapterResult[SimpleSystemPromptPhenotype],
]:
    def crossover(
        self_phenotype: SimpleSystemPromptPhenotype,
        other_phenotype: SimpleSystemPromptPhenotype,
    ) -> AdapterResult[SimpleSystemPromptPhenotype]:
        prompt = ensure_prompt_template(prompt_message_str)
        structured_llm = llm.with_structured_output(SystemPromptMutation, include_raw=True)
        result = tracked_invoke(
            llm,
            prompt | structured_llm,
            {
                "prompt_a": render_system_prompt(self_phenotype.system_prompt),
                "prompt_b": render_system_prompt(other_phenotype.system_prompt),
            },
        )
        mutation = extract_parsed(result)
        return AdapterResult(
            SimpleSystemPromptPhenotype(
                system_prompt=mutation.system_prompt,
                llm=self_phenotype.llm,
            ),
            raw=result,
        )

    return crossover


def evaluate_prompt_function(
    prompt_message_str: str,
    llm: BaseChatModel,
    evaluation_schema: type[BaseModel] = EvaluationScore,
) -> Callable[[BaseModel], Awaitable[AdapterResult[float]]]:
    async def evaluate(invocation: BaseModel) -> AdapterResult[float]:
        prompt = ensure_prompt_template(prompt_message_str)
        structured_llm = llm.with_structured_output(evaluation_schema, include_raw=True)
        chain = prompt | structured_llm
        result = await tracked_ainvoke(llm, chain, {"output": format_invocation_for_evaluation(invocation)})
        return AdapterResult(extract_score(extract_parsed(result)), raw=result)

    return evaluate


def invoke_task_message_function(
    task_message: BaseMessage,
    invocation_schema: type[InvSchema],
) -> Callable[[SimpleSystemPromptPhenotype], Awaitable[AdapterResult[InvSchema]]]:
    async def invoke(phenotype: SimpleSystemPromptPhenotype) -> AdapterResult[InvSchema]:
        prompt = build_invoke_chat_prompt(phenotype.system_prompt)
        structured_llm = phenotype.llm.with_structured_output(invocation_schema, include_raw=True)
        chain = prompt | structured_llm
        result = await tracked_ainvoke(phenotype.llm, chain, {"task_messages": [task_message]})
        return AdapterResult(extract_parsed(result), raw=result)

    return invoke


def mixed_mutate_function(
    mutate_functions: list[
        Callable[
            [SimpleSystemPromptPhenotype],
            SimpleSystemPromptPhenotype | AdapterResult[SimpleSystemPromptPhenotype],
        ]
    ],
) -> Callable[
    [SimpleSystemPromptPhenotype],
    SimpleSystemPromptPhenotype | AdapterResult[SimpleSystemPromptPhenotype],
]:
    if len(mutate_functions) == 0:
        raise ValueError("mutate_functions must not be empty")

    def mutate(
        phenotype: SimpleSystemPromptPhenotype,
    ) -> SimpleSystemPromptPhenotype | AdapterResult[SimpleSystemPromptPhenotype]:
        for mutate_function in mutate_functions:
            try:
                return mutate_function(phenotype)
            except BudgetExceeded:
                raise
            except Exception:
                continue
        raise ValueError("No mutate function succeeded")

    return mutate
