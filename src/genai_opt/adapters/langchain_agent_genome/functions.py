"""Composable invoke / evaluate / mutate / crossover factories for agent genomes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, TypeVar, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate
from pydantic import BaseModel

from genai_opt.adapters.langchain_agent_genome.helpers import (
    AdapterResult,
    AgentBuilder,
    cosine_similarity,
    extract_parsed,
    extract_structured_response,
)
from genai_opt.adapters.langchain_agent_genome.types import (
    AgentSystemPromptMutation,
    InvSchema,
    LangchainAgentPhenotype,
)
from genai_opt.adapters.simple_system_prompt_genome.helpers import (
    ensure_prompt_template,
    extract_score,
    format_invocation_for_evaluation,
)
from genai_opt.adapters.simple_system_prompt_genome.types import EvaluationScore
from genai_opt.optimizer_engine.utils.timed_operation import Outcome

ItemSchema = TypeVar("ItemSchema", bound=BaseModel)


def count_usage_tokens(payload: Any) -> int:
    """Sum tokens reported on agent results, messages, or usage metadata."""
    if payload is None or isinstance(payload, str | bytes):
        return 0
    if isinstance(payload, AdapterResult):
        return count_usage_tokens(payload.raw)
    if isinstance(payload, dict):
        if "messages" in payload:
            return count_usage_tokens(payload["messages"])
        if "usage_metadata" in payload:
            return _usage_total(payload["usage_metadata"])
        if "raw" in payload:
            return count_usage_tokens(payload["raw"])
        if any(key in payload for key in ("total_tokens", "input_tokens", "output_tokens")):
            return _usage_total(payload)
        return 0
    if isinstance(payload, list | tuple):
        return sum(count_usage_tokens(item) for item in payload)
    usage = getattr(payload, "usage_metadata", None)
    if usage is not None:
        return _usage_total(usage)
    return 0


def _usage_total(usage: Any) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total is None:
            total = (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
        return int(total or 0)
    total = getattr(usage, "total_tokens", None)
    if total is None:
        total = (getattr(usage, "input_tokens", 0) or 0) + (getattr(usage, "output_tokens", 0) or 0)
    return int(total or 0)


def _record_tokens_used(value: BaseModel, raw: Any) -> BaseModel:
    if "tokens_used" not in type(value).model_fields:
        return value
    return value.model_copy(update={"tokens_used": count_usage_tokens(raw)})


def invoke_agent_function(
    question: str,
    response_schema: type[ItemSchema],
    *,
    recursion_limit: int | None = None,
) -> Callable[[LangchainAgentPhenotype], Awaitable[AdapterResult[ItemSchema]]]:
    """Invoke the phenotype's agent once with a user question.

    ``recursion_limit`` caps the agent's tool-call loop.
    """

    async def invoke(phenotype: LangchainAgentPhenotype) -> AdapterResult[ItemSchema]:
        config = {"recursion_limit": recursion_limit} if recursion_limit is not None else None
        result = await phenotype.agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]},
            config=config,
        )
        parsed = cast(ItemSchema, extract_structured_response(result, response_schema))
        parsed = cast(ItemSchema, _record_tokens_used(parsed, result))
        return AdapterResult(parsed, raw=result)

    return invoke


def invoke_many_function(
    invoke_functions: Sequence[Callable[[LangchainAgentPhenotype], Awaitable[AdapterResult[ItemSchema]]]],
    suite_schema: type[InvSchema],
    *,
    answers_field: str = "answers",
) -> Callable[[LangchainAgentPhenotype], Awaitable[AdapterResult[InvSchema]]]:
    """Run each invoke concurrently and pack the values into ``suite_schema``.

    Results stay in ``invoke_functions`` order. A suite with a ``tokens_used``
    field is filled with the summed token usage of every invoke.
    """

    async def invoke(phenotype: LangchainAgentPhenotype) -> AdapterResult[InvSchema]:
        results = await asyncio.gather(*(invoke_one(phenotype) for invoke_one in invoke_functions))
        answers = [result.value for result in results]
        raws = [result.raw for result in results]
        suite = suite_schema.model_validate({answers_field: answers})
        suite = cast(InvSchema, _record_tokens_used(suite, raws))
        return AdapterResult(suite, raw=raws)

    return invoke


def mutate_agent_prompt_function(
    prompt_message_str: str,
    llm: BaseChatModel,
    agent_builder: AgentBuilder,
) -> Callable[[LangchainAgentPhenotype], AdapterResult[LangchainAgentPhenotype]]:
    """Rewrite the agent system prompt and rebuild the agent runnable."""

    def mutate(phenotype: LangchainAgentPhenotype) -> AdapterResult[LangchainAgentPhenotype]:
        prompt = ChatPromptTemplate.from_messages(
            [SystemMessagePromptTemplate.from_template(prompt_message_str)],
        )
        structured_llm = llm.with_structured_output(AgentSystemPromptMutation, include_raw=True)
        result = (prompt | structured_llm).invoke({"system_prompt": phenotype.system_prompt})
        mutation = extract_parsed(result)
        child = agent_builder(mutation.system_prompt, phenotype.llm)
        return AdapterResult(child, raw=result)

    return mutate


def crossover_agent_prompt_function(
    prompt_message_str: str,
    llm: BaseChatModel,
    agent_builder: AgentBuilder,
) -> Callable[
    [LangchainAgentPhenotype, LangchainAgentPhenotype],
    AdapterResult[LangchainAgentPhenotype],
]:
    """Merge two agent system prompts and rebuild an agent for the child."""

    def crossover(
        self_phenotype: LangchainAgentPhenotype,
        other_phenotype: LangchainAgentPhenotype,
    ) -> AdapterResult[LangchainAgentPhenotype]:
        prompt = ensure_prompt_template(prompt_message_str)
        structured_llm = llm.with_structured_output(AgentSystemPromptMutation, include_raw=True)
        result = (prompt | structured_llm).invoke(
            {
                "prompt_a": self_phenotype.system_prompt,
                "prompt_b": other_phenotype.system_prompt,
            }
        )
        mutation = extract_parsed(result)
        child = agent_builder(mutation.system_prompt, self_phenotype.llm)
        return AdapterResult(child, raw=result)

    return crossover


def evaluate_invocation_function(
    prompt_message_str: str,
    llm: BaseChatModel,
    evaluation_schema: type[BaseModel] = EvaluationScore,
) -> Callable[[BaseModel], Awaitable[AdapterResult[float]]]:
    """Judge an invocation with a structured evaluation schema that has ``score``."""

    async def evaluate(invocation: BaseModel) -> AdapterResult[float]:
        prompt = ensure_prompt_template(prompt_message_str)
        structured_llm = llm.with_structured_output(evaluation_schema, include_raw=True)
        result = await (prompt | structured_llm).ainvoke(
            {"output": format_invocation_for_evaluation(invocation)},
        )
        return AdapterResult(extract_score(extract_parsed(result)), raw=result)

    return evaluate


def evaluate_embedding_proximity_function(
    embeddings: Embeddings,
    target_texts: Sequence[str],
    *,
    source_texts: Callable[[InvSchema], Sequence[str]],
    scale: float = 100.0,
    similarity_function: Callable[[Sequence[float], Sequence[float]], float] = cosine_similarity,
) -> Callable[[InvSchema], Awaitable[AdapterResult[float]]]:
    """Score an invocation by mean cosine similarity of source texts to target texts.

    Target embeddings are computed once when the factory is created. Fitness is
    ``mean(max(0, cosine)) * scale`` so typical scores land in ``[0, scale]``.
    """
    if not target_texts:
        raise ValueError("target_texts must not be empty")
    target_vectors = embeddings.embed_documents(list(target_texts))

    async def evaluate(invocation: InvSchema) -> AdapterResult[float]:
        sources = list(source_texts(invocation))
        if len(sources) != len(target_vectors):
            raise ValueError(f"Expected {len(target_vectors)} source texts, got {len(sources)}")
        source_vectors = await embeddings.aembed_documents(sources)
        similarities = [
            max(0.0, similarity_function(source_vector, target_vector))
            for source_vector, target_vector in zip(source_vectors, target_vectors, strict=True)
        ]
        score = (sum(similarities) / len(similarities)) * scale
        return AdapterResult(score, raw={"similarities": similarities})

    return evaluate


def _invocation_tokens_used(invocation: BaseModel) -> float:
    tokens = getattr(invocation, "tokens_used", None)
    if tokens is None:
        raise ValueError("invocation has no tokens_used")
    return float(tokens)


def evaluate_token_usage_function(
    extract_tokens: Callable[[InvSchema], float] | None = None,
) -> Callable[[InvSchema], Awaitable[AdapterResult[float]]]:
    """Return the number of tokens spent producing an invocation.

    By default this reads ``tokens_used``, which ``invoke_many_function`` fills
    when the suite schema declares that field.
    """
    read_tokens = extract_tokens or _invocation_tokens_used

    async def evaluate(invocation: InvSchema) -> AdapterResult[float]:
        tokens = float(read_tokens(invocation))
        return AdapterResult(tokens, raw={"tokens_used": tokens})

    return evaluate


def _sum_scores(scores: dict[str, float]) -> float:
    return float(sum(scores.values()))


def evaluate_many_function(
    evaluators: Mapping[str, Callable[[InvSchema], Awaitable[Outcome[float]]]],
    combiner: Callable[[dict[str, float]], float] = _sum_scores,
) -> Callable[[InvSchema], Awaitable[AdapterResult[float]]]:
    """Run named evaluators on one invocation and combine their scores.

    The combiner receives a dict of scores keyed like ``evaluators`` and
    returns the fitness value. The default combiner sums those scores.
    """
    if not evaluators:
        raise ValueError("evaluators must not be empty")

    async def evaluate(invocation: InvSchema) -> AdapterResult[float]:
        names = list(evaluators)
        outcomes = await asyncio.gather(*(evaluators[name](invocation) for name in names))
        scores: dict[str, float] = {}
        raws: dict[str, Any] = {}
        for name, outcome in zip(names, outcomes, strict=True):
            if isinstance(outcome, AdapterResult):
                scores[name] = outcome.value
                raws[name] = outcome.raw
            else:
                scores[name] = outcome
                raws[name] = None
        return AdapterResult(combiner(scores), raw={"scores": scores, "raws": raws})

    return evaluate
