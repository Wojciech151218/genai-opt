"""Types for genomes whose phenotype is a LangChain agent."""

from __future__ import annotations

from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

InvSchema = TypeVar("InvSchema", bound=BaseModel)
"""The pydantic model an agent invocation is parsed into."""


class AgentSystemPromptMutation(BaseModel):
    """Schema used when an LLM rewrites an agent's system prompt."""

    system_prompt: str = Field(description="The evolved agent system prompt")


class LangchainAgentPhenotype(BaseModel):
    """What is being optimized: a LangChain agent plus the prompt that built it.

    ``agent`` is typically a ``create_agent`` compiled graph. It is not
    serializable; checkpoints store ``system_prompt`` / ``llm`` and rebuild.

    Attributes:
        system_prompt: Instructions passed to ``create_agent``.
        llm: Chat model bound into the agent.
        agent: Runnable agent graph that answers questions (often with tools).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    system_prompt: str = Field(description="System prompt used to construct the agent")
    llm: BaseChatModel = Field(description="Chat model used by the agent", exclude=True)
    agent: Any = Field(description="LangChain / LangGraph agent runnable", exclude=True)
