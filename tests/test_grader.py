"""Tests for the typed answer grader (`evidencequest/grader.py`)."""

import pytest

from evidencequest.grader import (
    ANSWER_TYPES,
    AnswerSpec,
    compare_answer,
    grade_answer,
    normalize_unit,
    parse_date,
    parse_float,
    parse_integer,
)


def spec(ground_truth, **kwargs):
    return AnswerSpec(ground_truth=ground_truth, **kwargs)


def test_no_substring_containment_integer():
    assert not compare_answer("15", "5", answer_type="integer")


@pytest.mark.parametrize("answer", ["1234567890" * 820, "1" * 8192, "0" * 5000])
def test_degenerate_digit_run_is_a_wrong_answer_not_a_crash(answer):
    # A greedy-decoding loop can fill max_new_tokens with digits; Python's
    # int() raises ValueError above 4300 digits.
    assert parse_integer(answer) is None
    assert not compare_answer(answer, "11807280", answer_type="integer")
    assert not compare_answer(answer, "4136.57", answer_type="float")


def test_no_substring_containment_text():
    assert not compare_answer("o vermelho", "vermelho", answer_type="exact")
    assert not compare_answer("vermelho", "o vermelho", answer_type="exact")


def test_no_global_numeric_tolerance():
    assert not compare_answer("12.91", "13", answer_type="integer")
    assert not compare_answer("13", "12.91", answer_type="float")


def test_none_final_answer_is_wrong():
    assert not grade_answer(None, spec("5"))


class TestInteger:
    def test_exact(self):
        assert compare_answer("29", "29", answer_type="integer")

    def test_rejects_wrong_value(self):
        assert not compare_answer("15", "5", answer_type="integer")
        assert not compare_answer("6", "5", answer_type="integer")

    def test_strips_unit_text(self):
        assert compare_answer("29 anos", "29", answer_type="integer")
        assert compare_answer("112 anos", "112", answer_type="integer")

    def test_integer_valued_float(self):
        assert compare_answer("42.0", "42", answer_type="integer")
        assert compare_answer("118.0", "118", answer_type="integer")

    def test_thousands_separator(self):
        assert compare_answer("25,000", "25000", answer_type="integer")
        assert compare_answer("1.234.567", "1234567", answer_type="integer")

    def test_grouped_thousands_inside_unit_text(self):
        # pt-BR writes thousands with a dot; `float()` would read it as decimal.
        assert compare_answer("50.068 habitantes", "50068", answer_type="integer")
        assert compare_answer("1.234.567 habitantes", "1234567", answer_type="integer")
        assert compare_answer("50,068 habitantes", "50068", answer_type="integer")
        assert not compare_answer("50.068 habitantes", "50069", answer_type="integer")

    def test_grouped_thousands_beat_the_decimal_reading(self):
        assert compare_answer("5.000", "5000", answer_type="integer")
        assert not compare_answer("5.000", "5", answer_type="integer")

    def test_decimal_comma_is_not_an_integer(self):
        assert not compare_answer("84,79", "84", answer_type="integer")
        assert not compare_answer("84,79", "85", answer_type="integer")

    def test_leading_zero_decimals_are_not_grouped(self):
        assert not compare_answer("0.012", "12", answer_type="integer")
        assert not compare_answer("0.012 cm2", "12 cm²", answer_type="quantity", units=["cm2"])

    def test_roman_numerals_both_directions(self):
        assert compare_answer("CDXXV", "425", answer_type="integer")
        assert compare_answer("425", "CDXXV", answer_type="integer")
        assert compare_answer("cdxxv", "CDXXV", answer_type="integer")
        assert compare_answer("MCMLXXXIII", "1983", answer_type="integer")

    def test_multiple_numbers_are_not_guessed(self):
        assert not compare_answer("29 e 30", "29", answer_type="integer")
        assert not compare_answer("15-10=5", "5", answer_type="integer")

    def test_signed_integer(self):
        assert compare_answer("-37", "-37", answer_type="integer")
        assert not compare_answer("37", "-37", answer_type="integer")


class TestFloat:
    def test_exact_by_default(self):
        assert compare_answer("5.4", "5.4", answer_type="float")
        assert not compare_answer("5.3", "5.4", answer_type="float")

    def test_no_implicit_tolerance(self):
        assert not compare_answer("26.93", "26.9", answer_type="float")

    def test_explicit_absolute_tolerance(self):
        assert compare_answer("26.93", "26.9", answer_type="float", precision=0.05)

    def test_explicit_relative_tolerance(self):
        assert compare_answer("101", "100", answer_type="float", rtol=0.01)
        assert not compare_answer("102", "100", answer_type="float", rtol=0.01)

    def test_strips_unit_text(self):
        assert compare_answer("5.4 cm2", "5.4", answer_type="float")

    def test_decimal_comma_with_unit_text(self):
        assert compare_answer("84,79 hab/km²", "84.79", answer_type="float")
        assert compare_answer("84,79", "84.79", answer_type="float")
        assert compare_answer("1.500,5 hab", "1500.5", answer_type="float")
        assert not compare_answer("84,79 hab/km²", "84.78", answer_type="float")

    def test_scientific_notation(self):
        assert compare_answer("9.2e-06", "0.0000092", answer_type="float")

    def test_integer_valued_floats_match(self):
        assert compare_answer("118", "118.0", answer_type="float")
        assert compare_answer("6", "6.0", answer_type="float")

    def test_multiple_numbers_are_not_guessed(self):
        assert not compare_answer("5.4 e 9.2", "5.4", answer_type="float")


class TestQuantity:
    def test_superscript_units(self):
        assert compare_answer("12 cm2", "12 cm²", answer_type="quantity")

    def test_missing_unit_rejected(self):
        assert not compare_answer("12", "12 cm²", answer_type="quantity")

    def test_wrong_unit_rejected(self):
        assert not compare_answer("12 cm", "12 cm²", answer_type="quantity")

    def test_allowed_alternative_units(self):
        assert compare_answer("12 cm", "12 cm²", answer_type="quantity", units=["cm"])
        assert not compare_answer("0.012 cm2", "12 cm²", answer_type="quantity", units=["cm2"])

    def test_value_tolerance(self):
        assert compare_answer("12.02 cm2", "12 cm²", answer_type="quantity", precision=0.05)

    def test_gold_without_unit_accepts_declared_units(self):
        assert compare_answer("5.4 cm2", "5.4", answer_type="quantity", units=["cm2"])
        assert not compare_answer("5.4 m", "5.4", answer_type="quantity", units=["cm2"])

    def test_decimal_comma_value(self):
        assert compare_answer("84,79 hab/km²", "84.79 hab/km²", answer_type="quantity")
        assert compare_answer("84,79 hab/km2", "84.79 hab/km²", answer_type="quantity")
        assert compare_answer("84,79 hab/km²", "84.79", answer_type="quantity", units=["hab/km²"])
        assert compare_answer(
            "84,79 hab/km²", "84.79", answer_type="quantity", precision=0.01, units=["hab/km2"]
        )
        assert not compare_answer("84,78 hab/km²", "84.79 hab/km²", answer_type="quantity")
        assert not compare_answer("84,79", "84.79 hab/km²", answer_type="quantity")

    def test_thousands_and_decimal_comma(self):
        assert compare_answer("1.234,56 m", "1234.56 m", answer_type="quantity")
        assert compare_answer("1,234.56 m", "1234.56 m", answer_type="quantity")

    def test_grouped_thousands_with_unit(self):
        assert compare_answer(
            "78.838 espectadores",
            "78838 espectadores",
            answer_type="quantity",
            units=["espectadores"],
        )
        assert compare_answer(
            "78,838 espectadores",
            "78838 espectadores",
            answer_type="quantity",
            units=["espectadores"],
        )
        assert not compare_answer(
            "78.839 espectadores",
            "78838 espectadores",
            answer_type="quantity",
            units=["espectadores"],
        )


class TestEntity:
    def test_case_and_accent_insensitive(self):
        assert compare_answer("anchieta", "Anchieta", answer_type="entity")
        assert compare_answer("Sao Paulo", "São Paulo", answer_type="entity")
        assert compare_answer("Cao Menor", "Cão Menor", answer_type="entity")

    def test_aliases(self):
        assert compare_answer(
            "Canis Minor",
            "Cão Menor",
            answer_type="entity",
            aliases=["Canis Minor"],
        )

    def test_punctuation_folding(self):
        assert compare_answer("Kings College", "King's College", answer_type="entity")
        assert compare_answer("BRA Santos Dumont", "BRA-Santos Dumont", answer_type="entity")

    def test_no_substring_match(self):
        assert not compare_answer("o Anchieta", "Anchieta", answer_type="entity")


class TestExact:
    def test_case_accent_insensitive(self):
        assert compare_answer(
            "nao sei, so sei que foi assim",
            "Não sei, só sei que foi assim",
            answer_type="exact",
        )

    def test_no_substring_match(self):
        assert not compare_answer("não sei", "Não sei, só sei que foi assim", answer_type="exact")

    def test_trailing_punctuation_ignored(self):
        assert compare_answer("1250 a 850 a.c", "1250 a 850 a.C.", answer_type="exact")


class TestDate:
    def test_same_format(self):
        assert compare_answer("28/08/1993", "28/08/1993", answer_type="date")

    def test_iso_format(self):
        assert compare_answer("1993-08-28", "28/08/1993", answer_type="date")

    def test_wrong_date_rejected(self):
        assert not compare_answer("28/08/1994", "28/08/1993", answer_type="date")

    def test_invalid_date_rejected(self):
        assert not compare_answer("31/02/1993", "28/08/1993", answer_type="date")


class TestList:
    def test_ordered_match(self):
        assert compare_answer("1, 2, 3", "1, 2, 3", answer_type="list")

    def test_ordered_rejects_reorder(self):
        assert not compare_answer("3, 2, 1", "1, 2, 3", answer_type="list")

    def test_unordered_accepts_reorder(self):
        assert compare_answer("3, 2, 1", "1, 2, 3", answer_type="list", ordered=False)

    def test_semicolon_delimiter(self):
        assert compare_answer("a; b; c", "a, b, c", answer_type="list")


class TestInference:
    def test_integer(self):
        assert compare_answer("29", "29")
        assert compare_answer("CDXXV", "425")

    def test_float(self):
        assert compare_answer("5.4", "5.4")
        assert not compare_answer("5.3", "5.4")

    def test_date(self):
        assert compare_answer("1993-08-28", "28/08/1993")

    def test_exact_text(self):
        assert compare_answer("Anchieta", "Anchieta")
        assert not compare_answer("o Anchieta", "Anchieta")


class TestAnswerSpec:
    def test_from_row_reads_schema_fields(self):
        row = {
            "id": "x",
            "prompt": "p",
            "ground_truth": "Cão Menor",
            "answer_type": "entity",
            "answer_aliases": ["Canis Minor"],
            "answer_units": ["m", "cm"],
            "answer_precision": 0.05,
            "answer_rtol": 0.01,
            "answer_ordered": False,
        }
        s = AnswerSpec.from_row(row)
        assert s.type == "entity"
        assert s.aliases == ("Canis Minor",)
        assert s.units == ("m", "cm")
        assert s.precision == pytest.approx(0.05)
        assert s.rtol == pytest.approx(0.01)
        assert s.ordered is False

    def test_from_row_defaults(self):
        s = AnswerSpec.from_row({"ground_truth": "42"})
        assert s.type is None
        assert s.aliases == ()
        assert s.units == ()
        assert s.precision is None
        assert s.rtol is None
        assert s.ordered is True

    def test_from_row_requires_ground_truth(self):
        with pytest.raises(ValueError):
            AnswerSpec.from_row({"prompt": "p"})

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            grade_answer("42", spec("42", type="bogus"))

    @pytest.mark.parametrize(
        "fields",
        [
            {"answer_precision": "0,005"},
            {"answer_rtol": "abc"},
            {"answer_ordered": "nope"},
            {"answer_ordered": 1},
            {"answer_type": "bogus"},
        ],
    )
    def test_from_row_rejects_unparseable_fields(self, fields):
        with pytest.raises(ValueError):
            AnswerSpec.from_row({"ground_truth": "42", **fields})

    def test_from_row_accepts_string_booleans_and_none(self):
        assert (
            AnswerSpec.from_row({"ground_truth": "x", "answer_ordered": "false"}).ordered is False
        )
        assert AnswerSpec.from_row({"ground_truth": "x", "answer_ordered": None}).ordered is True
        assert (
            AnswerSpec.from_row({"ground_truth": "x", "answer_precision": "0.5"}).precision == 0.5
        )


class TestLargeIntegers:
    def test_integers_above_2_53_are_exact(self):
        gold = 2**53 + 1
        assert parse_integer(gold) == gold
        assert parse_integer(str(gold)) == gold
        assert compare_answer(gold, str(gold), answer_type="integer")
        assert not compare_answer(gold - 1, str(gold), answer_type="integer")
        assert not compare_answer(str(gold - 1), str(gold), answer_type="integer")


class TestSingleLetterRoman:
    def test_single_letter_gold_is_not_inferred_as_integer(self):
        assert not compare_answer(500, "D")
        assert compare_answer("D", "D")
        assert not compare_answer(1, "I")

    def test_explicit_integer_still_reads_roman(self):
        assert compare_answer("D", "500", answer_type="integer")
        assert compare_answer(500, "D", answer_type="integer")

    def test_multi_letter_roman_is_still_inferred(self):
        assert compare_answer(1009, "MIX")


class TestFloatSeparatorAmbiguity:
    def test_three_decimal_pt_br_float(self):
        assert compare_answer("84,795", "84.795", answer_type="float")
        assert compare_answer("84.795", "84,795", answer_type="float")
        assert compare_answer("84,795 hab/km²", "84.795", answer_type="float")

    def test_plain_digits_never_match_a_decimal_gold(self):
        assert not compare_answer("84795", "84.795", answer_type="float")
        assert not compare_answer("84.795", "84795", answer_type="float")

    def test_wrong_value_still_rejected(self):
        assert not compare_answer("84,796", "84.795", answer_type="float")

    def test_raw_float_within_declared_precision(self):
        assert compare_answer(13610.0893757503, "13610.09", answer_type="float", precision=0.005)
        assert not compare_answer(13610.0893757503, "13610.09", answer_type="float")

    def test_comma_with_long_or_zero_prefixed_fraction_is_decimal(self):
        # A comma is decimal when four or more digits follow it (no thousands
        # group has four digits) or when the integer part is a bare zero.
        assert compare_answer("3,14159", "3.14159", answer_type="float")
        assert compare_answer("0,012", "0.012", answer_type="float")
        assert compare_answer("0,0125", "0.0125", answer_type="float")
        assert compare_answer("0,012 cm²", "0.012 cm²", answer_type="quantity")
        assert not compare_answer("3,14159", "314159", answer_type="float")
        assert not compare_answer("0,012", "12", answer_type="float")


class TestPtBrDates:
    def test_long_form(self):
        assert parse_date("1.º de julho de 2019") == (2019, 7, 1)
        assert parse_date("1º de julho de 2019") == (2019, 7, 1)
        assert parse_date("15 de março de 1990") == (1990, 3, 15)
        assert parse_date("31 de fevereiro de 1990") is None
        assert parse_date("1 de juli de 2019") is None

    def test_long_form_matches_numeric(self):
        assert compare_answer("01/07/2019", "1.º de julho de 2019", answer_type="date")
        assert not compare_answer("02/07/2019", "1.º de julho de 2019", answer_type="date")

    def test_long_form_gold_is_inferred_as_date(self):
        assert compare_answer("2019-07-01", "1.º de julho de 2019")


class TestListConjunction:
    def test_pt_br_conjunction(self):
        assert compare_answer("A e B", "A, B", answer_type="list")
        assert compare_answer("A, B e C", "A, B, C", answer_type="list")
        assert compare_answer("A, B, e C", "A, B, C", answer_type="list")

    def test_commas_stay_inside_items_with_semicolons(self):
        assert compare_answer(
            "Belo Horizonte, MG; Recife, PE",
            "Belo Horizonte, MG; Recife, PE",
            answer_type="list",
        )
        assert not compare_answer(
            "Belo Horizonte; MG; Recife; PE", "Belo Horizonte, MG; Recife, PE", answer_type="list"
        )


class TestQualifiers:
    def test_entity_with_parenthetical_qualifier(self):
        assert compare_answer("São Paulo (SP)", "São Paulo", answer_type="entity")
        assert not compare_answer("Georgia (estado)", "Georgia (país)", answer_type="entity")
        assert not compare_answer("Rio (SP)", "São Paulo", answer_type="entity")

    def test_quantity_with_trailing_qualifier(self):
        assert compare_answer("1.500 hab/km² em 2022", "1500 hab/km²", answer_type="quantity")
        assert compare_answer("12 cm² (Censo 2022)", "12 cm²", answer_type="quantity")
        assert not compare_answer("12 cm em 2022", "12 cm²", answer_type="quantity")
        assert not compare_answer("12 m2", "12 m", answer_type="quantity")


class TestParsers:
    def test_parse_integer(self):
        assert parse_integer("42") == 42
        assert parse_integer("42.0") == 42
        assert parse_integer("CDXXV") == 425
        assert parse_integer("25,000") == 25000
        assert parse_integer("29 anos") == 29
        assert parse_integer("5.4") is None
        assert parse_integer("15-10") is None

    def test_parse_float(self):
        assert parse_float("5.4") == pytest.approx(5.4)
        assert parse_float("1/2") == pytest.approx(0.5)
        assert parse_float("5.4 cm2") == pytest.approx(5.4)
        assert parse_float("abc") is None

    def test_parse_date(self):
        assert parse_date("28/08/1993") == (1993, 8, 28)
        assert parse_date("1993-08-28") == (1993, 8, 28)
        assert parse_date("31/02/1993") is None
        assert parse_date("nope") is None

    def test_normalize_unit(self):
        assert normalize_unit("cm²") == "cm2"
        assert normalize_unit("µM") == "uM"
        assert normalize_unit("m / s^2") == "m/s2"


def test_all_answer_types_are_known():
    assert {
        "integer",
        "float",
        "quantity",
        "entity",
        "date",
        "list",
        "exact",
    } == ANSWER_TYPES
