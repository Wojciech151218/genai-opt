"""Runnable example experiments.

``simple_experiment`` needs no credentials and evolves a float toward a target.
``haiku_experiment`` and ``synthetic_data_experiment`` evolve system prompts and
call a real LLM. Their names are re-exported lazily here so that importing this
package never pulls in the LLM stack unless you ask for them.
"""

from experiments.float_genome import FloatGenome

_HAIKU_EXPORTS = frozenset(
    {
        "HaikuEvaluation",
        "HaikuOutput",
        "build_haiku_experiment",
        "create_initial_population",
        "haiku_checkpoint_restore_context",
        "run_haiku_experiment",
    }
)

_SYNTHETIC_DATA_EXPORTS = frozenset(
    {
        "SyntheticBatchEvaluation",
        "SyntheticTransaction",
        "SyntheticTransactionsBatch",
        "build_synthetic_data_experiment",
        "create_synthetic_data_initial_population",
        "run_synthetic_data_experiment",
        "synthetic_data_checkpoint_restore_context",
    }
)

__all__ = [
    "FloatGenome",
    *sorted(_HAIKU_EXPORTS),
    *sorted(_SYNTHETIC_DATA_EXPORTS),
]


def __getattr__(name: str):
    if name in _HAIKU_EXPORTS:
        from experiments import haiku_experiment

        return getattr(haiku_experiment, name)
    if name in _SYNTHETIC_DATA_EXPORTS:
        from experiments import synthetic_data_experiment

        return getattr(synthetic_data_experiment, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
