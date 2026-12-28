"""A scripted, deterministic chat model for offline runs and tests.

Replies depend on the *prompt text*, the *case* (everything in the input) and the
*sample number* (how many times that exact input was asked before), never on
wall-clock or call order between different inputs. Two runs of the same study
therefore see the same answers even when calls interleave differently.

Quality is latent in the system prompt: each known clause adds a fixed amount
(:data:`CLAUSES`), mutation appends clauses (some useless), and crossover merges
them. That gives evolution a real signal while no model is ever called. The
numbers it produces are software checks, **not** evidence about real LLMs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from experiments.haiku_experiment import HaikuEvaluation, HaikuOutput
from experiments.synthetic_data_experiment import (
    ALL_PAYMENT_METHODS,
    COUNTRY_CURRENCY_MAP,
    SyntheticBatchEvaluation,
    SyntheticTransaction,
    SyntheticTransactionsBatch,
)
from genai_opt.adapters.simple_system_prompt_genome.types import SystemPromptMutation

CLAUSES: dict[str, float] = {
    "Name one concrete tradition in every poem.": 0.18,
    "Count syllables aloud before answering.": 0.22,
    "End on a quiet seasonal turn.": 0.12,
    "Verify every total with quantity times unit price minus discount.": 0.2,
    "Vary merchants, categories and countries across the batch.": 0.18,
    "Write specific, distinct fraud rationales.": 0.12,
    "Be creative.": 0.0,
    "Use many adjectives.": -0.05,
    "Answer as fast as possible.": -0.08,
}

_BANK: list[tuple[HaikuOutput, float]] = [
    (
        HaikuOutput(
            line_one="Cherry blossoms fall",
            line_two="friends share tea beneath the boughs",
            line_three="spring holds one more day",
        ),
        82.0,
    ),
    (
        HaikuOutput(
            line_one="Lanterns on the stream",
            line_two="carry whispered names to sea",
            line_three="night forgets its dark",
        ),
        78.0,
    ),
    (
        HaikuOutput(
            line_one="Snow fills the temple",
            line_two="a monk sweeps the silent steps",
            line_three="bells answer the white",
        ),
        74.0,
    ),
    (
        HaikuOutput(
            line_one="Autumn moon rises",
            line_two="rice dumplings wait on the porch",
            line_three="crickets keep the hour",
        ),
        66.0,
    ),
    (
        HaikuOutput(
            line_one="A bright summer day", line_two="people walk along the road", line_three="the wind is blowing"
        ),
        38.0,
    ),
    (
        HaikuOutput(
            line_one="Old pond in the dusk", line_two="a green frog leaps into it", line_three="ripples fade away"
        ),
        46.0,
    ),
]
_BAD_HAIKU = [
    HaikuOutput(line_one="Blossoms", line_two="fall down onto the quiet", line_three="ground"),
    HaikuOutput(
        line_one="The moon is out tonight", line_two="over the very old temple", line_three="so quiet and calm"
    ),
]
_QUALITY_BY_FIRST_LINE = {h.line_one: s for h, s in _BANK}

_MERCHANTS = [
    "Nordlicht Audio",
    "Tatami Home",
    "Kraków Books",
    "Mesa Outfitters",
    "Aurora Travel",
    "Pixel Garden",
    "Union Grocers",
    "Harbor Watches",
    "Kinoko Games",
    "Lumen Lighting",
    "Alpine Cycles",
    "Sakura Stationery",
]
_CATEGORIES = ["electronics", "books", "travel", "grocery", "fashion", "gaming", "home office", "luxury"]
_NORMAL_NOTES = [
    "routine weekly purchase for home use",
    "repeat customer reordering usual items",
    "gift order shipped to a family address",
    "standard seasonal shopping with a coupon",
]
_RISK_NOTES = [
    "card used in three countries within one hour",
    "unusually large order from a brand new account",
    "shipping address differs sharply from billing country",
    "many small orders with sequential card numbers",
]
_COUNTRIES = list(COUNTRY_CURRENCY_MAP)
_METHODS = sorted(ALL_PAYMENT_METHODS)


def prompt_quality(text: str) -> float:
    """Latent quality in [0, 1] of a system prompt: a hash offset plus its known clauses."""
    base = 0.2 + 0.15 * (int(hashlib.sha256(text.split("\n")[0][:60].encode()).hexdigest(), 16) % 1000) / 1000
    return max(0.0, min(1.0, base + sum(w for clause, w in CLAUSES.items() if clause in text)))


def _rng(seed: str, key: str, nth: int) -> random.Random:
    return random.Random(f"{seed}|{key}|{nth}")


def make_batch(level: str, rng: random.Random) -> SyntheticTransactionsBatch:
    """A batch of eight records. ``good`` is diverse and valid, ``ok`` repetitive, ``bad`` breaks the maths."""
    records = []
    for index in range(8):
        country = _COUNTRIES[index % 5] if level == "good" else _COUNTRIES[0 if level == "ok" else index % 5]
        quantity, unit_price = rng.randint(1, 6), round(rng.uniform(5, 400), 2)
        discount = round(quantity * unit_price * rng.choice([0, 0, 0.05, 0.1]), 2)
        total = round(quantity * unit_price - discount, 2)
        if level == "bad":
            total = round(total * 1.5 + 3, 2)
        suspicious = index in (2, 6) if level != "ok" else False
        if level == "good":
            pool = _RISK_NOTES if suspicious else _NORMAL_NOTES
            direction, tag = rng.choice(["north", "south", "east", "west"]), rng.randint(10, 99)
            note = f"{rng.choice(pool)} case {index} {direction} {tag}"
        else:
            note = "routine purchase for home use today"
        records.append(
            SyntheticTransaction(
                transaction_id=f"T{rng.randint(10_000, 99_999)}{index}",
                customer_id=f"C{index}" if level == "good" else "C1",
                merchant_name=_MERCHANTS[(index * 2 + rng.randint(0, 1)) % len(_MERCHANTS)]
                if level == "good"
                else _MERCHANTS[0],
                category=_CATEGORIES[index % len(_CATEGORIES)] if level == "good" else _CATEGORIES[0],
                country=country,
                currency=COUNTRY_CURRENCY_MAP[country],
                payment_method=_METHODS[index % 4] if level == "good" else "card",
                quantity=quantity,
                unit_price=unit_price,
                discount=discount,
                total_amount=total,
                is_suspicious=suspicious,
                risk_note=note,
            )
        )
    return SyntheticTransactionsBatch(records=records)


class OfflineChatModel(BaseChatModel):
    """Deterministic scripted replies for every structured schema the studies use.

    Attributes:
        model: Reported model name.
        seed: Study seed mixed into every reply, so seeds give independent worlds.
        noise: Judge noise (standard deviation, in rubric points).
        tokens_per_char: Prompt tokens are estimated from the input length.
    """

    model: str = "offline-sim"
    max_retries: int = 0
    max_tokens: int = 512
    temperature: float = 0.0
    seed: str = "0"
    noise: float = 8.0
    counts: dict[str, int] = Field(default_factory=dict)
    report_usage: bool = True
    parse_failures: list[str] = Field(default_factory=list)
    cancel_after: int | None = None
    calls_made: int = 0

    @property
    def _llm_type(self) -> str:
        return "offline-sim"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("OfflineChatModel only supports structured output")

    def with_structured_output(self, schema, **kwargs):
        """Return a runnable producing an ``include_raw`` payload for ``schema``."""

        async def arespond(prompt_value: Any) -> dict[str, Any]:
            if self.cancel_after is not None and self.calls_made >= self.cancel_after:
                raise asyncio.CancelledError
            return respond(prompt_value)

        def respond(prompt_value: Any) -> dict[str, Any]:
            self.calls_made += 1
            text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
            key = f"{schema.__name__}|{text}"
            nth = self.counts.get(key, 0)
            self.counts[key] = nth + 1
            parsed = self._reply(schema, text, _rng(self.seed, key, nth))
            completion = max(20, len(parsed.model_dump_json()) // 4)
            usage = {"prompt_tokens": max(1, len(text) // 4), "completion_tokens": completion}
            metadata = {"model_name": self.model, **({"token_usage": usage} if self.report_usage else {})}
            raw = AIMessage(content="", response_metadata=metadata)
            if schema.__name__ in self.parse_failures:
                return {"raw": raw, "parsed": None, "parsing_error": ValueError("scripted parse failure")}
            return {"raw": raw, "parsed": parsed, "parsing_error": None}

        return RunnableLambda(respond, afunc=arespond)

    def _reply(self, schema: Any, text: str, rng: random.Random):
        if schema is SystemPromptMutation:
            return SystemPromptMutation(system_prompt=self._evolve(text, rng))
        if schema is HaikuOutput:
            return self._haiku(text, rng)
        if schema is HaikuEvaluation:
            return self._haiku_judge(text, rng)
        if schema is SyntheticTransactionsBatch:
            quality = prompt_quality(text) + rng.gauss(0, 0.08)
            level = "good" if quality > 0.62 else "ok" if quality > 0.4 else "bad"
            return make_batch(level, rng)
        if schema is SyntheticBatchEvaluation:
            return self._batch_judge(text, rng)
        raise AssertionError(f"No offline reply for schema {schema!r}")

    @staticmethod
    def _evolve(text: str, rng: random.Random) -> str:
        crossover = re.search(r"Prompt A:\n(.*?)\n\nPrompt B:\n(.*?)\n\nReturn", text, re.S)
        if crossover:
            first, second = crossover.group(1).strip(), crossover.group(2).strip()
            extra = [c for c in CLAUSES if c in second and c not in first]
            return " ".join([first, *extra]).strip()
        mutation = re.search(r"Current system prompt:\n(.*?)\n\nReturn", text, re.S)
        current = mutation.group(1).strip() if mutation else text.strip()
        unused = [c for c in CLAUSES if c not in current]
        return f"{current} {rng.choice(unused)}".strip() if unused else current

    def _haiku(self, text: str, rng: random.Random) -> HaikuOutput:
        quality = prompt_quality(text)
        if rng.random() > 0.35 + 0.6 * quality:
            return rng.choice(_BAD_HAIKU)
        weights = [max(0.05, s / 100 * (0.4 + quality) + (0.5 - quality) * 0.2) for _, s in _BANK]
        return rng.choices([h for h, _ in _BANK], weights=weights, k=1)[0]

    def _haiku_judge(self, text: str, rng: random.Random) -> HaikuEvaluation:
        first_line = text.split("Poem:\n", 1)[-1].split("\n", 1)[0].strip()
        base = _QUALITY_BY_FIRST_LINE.get(first_line, 40.0)

        def part(shift: float) -> int:
            return int(max(0, min(100, round(base + shift + rng.gauss(0, self.noise)))))

        return HaikuEvaluation(
            cultural_reference=["kigo"],
            poetic_quality=part(0),
            cultural_relevance=part(4),
            theme_fit=part(-2),
            originality=part(-6),
        )

    def _batch_judge(self, text: str, rng: random.Random) -> SyntheticBatchEvaluation:
        start = text.find("{")
        try:
            records = json.loads(text[start:])["records"]
        except (ValueError, KeyError):
            records = []
        merchants = len({r["merchant_name"] for r in records}) / max(len(records), 1)
        notes = len({r["risk_note"] for r in records}) / max(len(records), 1)

        def part(base: float) -> int:
            return int(max(0, min(100, round(base + rng.gauss(0, self.noise)))))

        return SyntheticBatchEvaluation(
            domain_realism=part(35 + 55 * merchants), anomaly_plausibility=part(30 + 60 * notes)
        )
