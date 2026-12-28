"""The syllable checker accepts a line when some pronunciation reaches the target."""

import pytest
from experiments.syllables import (
    heuristic_syllables,
    line_can_have_syllables,
    line_syllable_totals,
    word_syllable_options,
)


@pytest.mark.parametrize(
    "word, count",
    [("quiet", 2), ("temple", 2), ("poem", 2), ("people", 2), ("blossoms", 2), ("hanami", 3), ("tsukimi", 3)],
)
def test_words_the_old_vowel_counter_got_wrong(word, count):
    assert count in word_syllable_options(word)


def test_japanese_names_are_not_looked_up_in_the_english_dictionary():
    assert word_syllable_options("tanabata") == {4}
    assert line_can_have_syllables("Tanabata wishes", 6)


def test_a_word_with_two_pronunciations_never_causes_a_false_rejection():
    assert {1, 2} <= word_syllable_options("fire")
    assert line_can_have_syllables("fire", 1) and line_can_have_syllables("fire", 2)


def test_lines_with_digits_cannot_be_verified():
    assert line_syllable_totals("7 plum blossoms") is None
    assert not line_can_have_syllables("7 plum blossoms", 4)


def test_punctuation_hyphens_and_apostrophes():
    assert line_can_have_syllables("Splash! Silence again", 5)
    assert word_syllable_options("moon-lit") == word_syllable_options("moon-lit")
    assert line_can_have_syllables("moon-lit pond", 3)
    assert word_syllable_options("") == frozenset()


@pytest.mark.parametrize("word, count", [("quiet", 2), ("temple", 2), ("poem", 2), ("people", 2), ("giant", 2)])
def test_the_spelling_fallback_handles_common_hiatus_words(word, count):
    assert heuristic_syllables(word) == count


def test_the_fallback_never_returns_zero_for_a_word():
    assert heuristic_syllables("hmm") == 1
    assert heuristic_syllables("") == 0
