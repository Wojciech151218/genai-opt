# API Reference

This page is generated from the docstrings in the source, so it cannot drift
away from the code. See [API Stability](api-stability.md) for what is covered by
the compatibility promise.

## Package

::: genai_opt

## Engine

::: genai_opt.optimizer_engine.engine.Engine

::: genai_opt.optimizer_engine.experiment_builder.ExperimentBuilder

::: genai_opt.optimizer_engine.engine_state

::: genai_opt.optimizer_engine.history

## Provider usage and budgets

::: genai_opt.optimizer_engine.budget.manager

::: genai_opt.optimizer_engine.budget.pricing

## Candidates

::: genai_opt.optimizer_engine.genome.Genome

::: genai_opt.optimizer_engine.population.Population

::: genai_opt.optimizer_engine.operation

## Iteration Metadata

::: genai_opt.optimizer_engine.iteration_metadata

## Policies and Criteria

::: genai_opt.optimizer_engine.evaluation_policy.evaluation_policy

::: genai_opt.optimizer_engine.evaluation_policy.bounded

::: genai_opt.optimizer_engine.evaluation_policy.adaptive

::: genai_opt.optimizer_engine.convergence_criterion.convergence_criterion

::: genai_opt.optimizer_engine.mutation_policy.mutation_policy

::: genai_opt.optimizer_engine.reproduction_policy.reproduction_policy

::: genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy

::: genai_opt.optimizer_engine.reproduction_policy.parent_selection

::: genai_opt.optimizer_engine.initial_population.initial_population_strategy

## Checkpointing

::: genai_opt.optimizer_engine.checkpointer.checkpointer

::: genai_opt.optimizer_engine.checkpointer.filesystem.FilesystemCheckpointer

::: genai_opt.optimizer_engine.serialization

## Experiment Control

::: genai_opt.optimizer_engine.experiment_controller.experiment_controller

::: genai_opt.optimizer_engine.experiment_controller.terminal_controller.TerminalController

::: genai_opt.optimizer_engine.experiment_controller.key_reader

## Metrics

::: genai_opt.optimizer_engine.metrics_collector.metrics_collector.MetricsCollector

::: genai_opt.optimizer_engine.metrics_collector.terminal_logger.TerminalLoggerMetricsCollector

## System Prompt Adapter

::: genai_opt.adapters.simple_system_prompt_genome.genome.SimpleSystemPromptGenome

::: genai_opt.adapters.simple_system_prompt_genome.types

::: genai_opt.adapters.simple_system_prompt_genome.functions

::: genai_opt.adapters.simple_system_prompt_genome.helpers

## Example Experiments

Example runners live in the repository's top-level [`experiments/`](https://github.com/Wojciech151218/genai-opt/tree/main/experiments)
package. They are not installed with the wheel — clone the repo (or copy the
files) to run them. See [Getting Started](getting-started.md).

## Environment

::: genai_opt.env
