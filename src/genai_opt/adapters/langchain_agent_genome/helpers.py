"""Helpers for building and reading LangChain agent phenotypes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from genai_opt.adapters.langchain_agent_genome.types import LangchainAgentPhenotype
from genai_opt.adapters.simple_system_prompt_genome.helpers import (
    AdapterResult,
    extract_parsed,
    llm_from_config,
    llm_to_config,
)

AgentBuilder = Callable[[str, BaseChatModel], LangchainAgentPhenotype]
"""Rebuild a phenotype from an evolved system prompt and chat model."""

__all__ = [
    "AdapterResult",
    "AgentBuilder",
    "build_agent_phenotype",
    "cosine_similarity",
    "extract_parsed",
    "extract_structured_response",
    "llm_from_config",
    "llm_to_config",
    "make_agent_builder",
]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity in ``[-1, 1]`` (``0`` for zero vectors)."""
    if len(left) != len(right):
        raise ValueError(f"Embedding lengths differ: {len(left)} vs {len(right)}")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def extract_structured_response(result: Any, schema: type[BaseModel]) -> BaseModel:
    """Pull a validated structured response from an agent invoke result."""
    structured = result.get("structured_response") if isinstance(result, dict) else None
    if isinstance(structured, schema):
        return structured
    if isinstance(structured, BaseModel):
        return schema.model_validate(structured.model_dump())
    if isinstance(structured, dict):
        return schema.model_validate(structured)
    raise RuntimeError(f"Agent did not return structured_response for {schema.__name__}: {result!r}")


def build_agent_phenotype(
    system_prompt: str,
    llm: BaseChatModel,
    *,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]],
    response_schema: type[BaseModel],
) -> LangchainAgentPhenotype:
    """Create a phenotype whose agent returns ``response_schema`` via tool strategy."""
    agent = create_agent(
        llm,
        tools=list(tools),
        system_prompt=system_prompt,
        response_format=ToolStrategy(response_schema),
    )
    return LangchainAgentPhenotype(system_prompt=system_prompt, llm=llm, agent=agent)


def make_agent_builder(
    *,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]],
    response_schema: type[BaseModel],
) -> AgentBuilder:
    """Return a builder that reconstructs phenotypes after mutate/crossover."""

    def build(system_prompt: str, llm: BaseChatModel) -> LangchainAgentPhenotype:
        return build_agent_phenotype(
            system_prompt,
            llm,
            tools=tools,
            response_schema=response_schema,
        )

    return build
