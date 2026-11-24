"""An adapter that evolves the system prompt of a LangChain tool-using agent.

The phenotype holds a ``create_agent`` runnable. Invoking it asks a question;
mutation and crossover rewrite the system prompt and rebuild the agent via an
``agent_builder``. Compose experiments from the ``*_function`` factories here.
"""

from genai_opt.adapters.langchain_agent_genome.functions import (
    crossover_agent_prompt_function,
    evaluate_embedding_proximity_function,
    evaluate_invocation_function,
    evaluate_many_function,
    evaluate_token_usage_function,
    invoke_agent_function,
    invoke_many_function,
    mutate_agent_prompt_function,
)
from genai_opt.adapters.langchain_agent_genome.genome import LangchainAgentGenome
from genai_opt.adapters.langchain_agent_genome.helpers import (
    AdapterResult,
    AgentBuilder,
    build_agent_phenotype,
    cosine_similarity,
    extract_structured_response,
    make_agent_builder,
)
from genai_opt.adapters.langchain_agent_genome.types import (
    AgentSystemPromptMutation,
    InvSchema,
    LangchainAgentPhenotype,
)

__all__ = [
    "AdapterResult",
    "AgentBuilder",
    "AgentSystemPromptMutation",
    "InvSchema",
    "LangchainAgentGenome",
    "LangchainAgentPhenotype",
    "build_agent_phenotype",
    "cosine_similarity",
    "crossover_agent_prompt_function",
    "evaluate_embedding_proximity_function",
    "evaluate_invocation_function",
    "evaluate_many_function",
    "evaluate_token_usage_function",
    "extract_structured_response",
    "invoke_agent_function",
    "invoke_many_function",
    "make_agent_builder",
    "mutate_agent_prompt_function",
]
