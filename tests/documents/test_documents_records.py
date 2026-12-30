import datetime as dt
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from thesischeck import facts

from .contract import DAY, DRAFT, LITERALS, MOMENT, NOTE, get_names, load

FIELDS: dict[tuple[str, str], dict[str, str]] = {
    ("filings", "Document"): {
        "doc_id": "str",
        "ticker": "str",
        "doc_type": "str",
        "title": "str",
        "url": "str | None",
        "period_end": "date | None",
        "known_at": "date",
        "private": "bool",
        "sha256": "str",
        "chars": "int",
        "fetched_at": "datetime",
    },
    ("passages", "Passage"): {
        "passage_id": "str",
        "ticker": "str",
        "doc_id": "str",
        "doc_type": "str",
        "section": "str",
        "seq": "int",
        "text": "str",
        "offset": "int",
        "is_table": "bool",
        "known_at": "date",
        "private": "bool",
    },
    ("quotes", "NumberToken"): {
        "text": "str",
        "value": "Decimal",
        "decimals": "int",
        "scale": "Scale",
        "currency": "bool",
        "percent": "bool",
        "bps": "bool",
        "start": "int",
        "end": "int",
    },
    ("quotes", "NumberClaim"): {"value_text": "str", "scale": "Scale", "unit": "Unit"},
    ("quotes", "QuoteCheck"): {
        "ok": "bool",
        "reason": "QuoteReason | None",
        "start": "int | None",
        "end": "int | None",
        "numbers": "list[NumberToken]",
    },
    ("digest", "NoteDraft"): {
        "kind": "NoteKind",
        "metric": "str | None",
        "direction": "Direction | None",
        "value_text": "str | None",
        "value_high_text": "str | None",
        "scale": "Scale",
        "unit": "Unit",
        "fiscal_year": "int | None",
        "fiscal_period": "FiscalPeriod | None",
        "label": "str | None",
        "quote": "str",
    },
    ("digest", "NoteDrafts"): {"notes": "list[NoteDraft]"},
    ("digest", "Note"): {
        "note_id": "str",
        "ticker": "str",
        "kind": "NoteKind",
        "metric": "str | None",
        "direction": "Direction | None",
        "value": "float | None",
        "value_high": "float | None",
        "value_text": "str | None",
        "scale": "Scale",
        "unit": "Unit",
        "fiscal_year": "int | None",
        "fiscal_period": "FiscalPeriod | None",
        "year_in_quote": "bool",
        "label": "str | None",
        "quote": "str",
        "quote_start": "int",
        "quote_end": "int",
        "passage_id": "str",
        "doc_id": "str",
        "known_at": "date",
        "private": "bool",
        "verified": "bool",
        "fact_id": "str | None",
        "fact_value": "float | None",
        "mismatch": "bool",
        "superseded": "bool",
        "model": "str",
        "prompt_version": "str",
        "created_at": "datetime",
    },
    ("digest", "Drop"): {
        "passage_id": "str",
        "reason": "DropReason",
        "draft": "NoteDraft | None",
        "model": "str",
        "prompt_version": "str",
    },
    ("digest", "DigestResult"): {
        "ticker": "str",
        "run_id": "str | None",
        "documents": "int",
        "passages": "int",
        "skipped": "dict[str, int]",
        "drafts": "int",
        "notes": "int",
        "dropped": "int",
        "drops_by_reason": "dict[str, int]",
        "mismatches": "int",
    },
    ("search", "SearchHit"): {
        "passage": "Passage",
        "score": "float",
        "text_rank": "int | None",
        "vector_rank": "int | None",
        "url": "str | None",
    },
    ("risks", "RiskChange"): {
        "change": "Literal['added', 'removed']",
        "passage": "Passage",
        "known_at": "date",
    },
}
DEFAULTS = {("quotes", "NumberClaim"): {"scale": "one", "unit": "none"}}
ALIASES = [
    ("quotes", "Scale"),
    ("quotes", "Unit"),
    ("quotes", "QuoteReason"),
    ("digest", "NoteKind"),
    ("digest", "Direction"),
    ("digest", "DropReason"),
]
TOKEN: dict[str, Any] = {
    "text": "43.0",
    "value": Decimal("43.0"),
    "decimals": 1,
    "scale": "billion",
    "currency": True,
    "percent": False,
    "bps": False,
    "start": 0,
    "end": 4,
}
CLAIM = {"value_text": "43.0", "scale": "billion", "unit": "USD"}
CHECK = {"ok": False, "reason": "quote_not_found", "start": None, "end": None, "numbers": []}
DROP = {
    "passage_id": "p#00000",
    "reason": "duplicate",
    "draft": None,
    "model": "fake/extract",
    "prompt_version": "1",
}
CLOSED_FIELDS: list[tuple[str, str, dict[str, Any], str]] = [
    ("quotes", "NumberToken", TOKEN, "scale"),
    ("quotes", "NumberClaim", CLAIM, "scale"),
    ("quotes", "NumberClaim", CLAIM, "unit"),
    ("quotes", "QuoteCheck", CHECK, "reason"),
    ("digest", "NoteDraft", DRAFT, "kind"),
    ("digest", "NoteDraft", DRAFT, "direction"),
    ("digest", "NoteDraft", DRAFT, "scale"),
    ("digest", "NoteDraft", DRAFT, "unit"),
    ("digest", "NoteDraft", DRAFT, "fiscal_period"),
    ("digest", "Note", NOTE, "kind"),
    ("digest", "Note", NOTE, "direction"),
    ("digest", "Note", NOTE, "scale"),
    ("digest", "Note", NOTE, "unit"),
    ("digest", "Note", NOTE, "fiscal_period"),
    ("digest", "Drop", DROP, "reason"),
]


def get_record(module: str, name: str) -> type[BaseModel]:
    return getattr(load(module), name)


class TestFields:
    @pytest.mark.parametrize(
        ("key", "fields"), FIELDS.items(), ids=[record for _, record in FIELDS]
    )
    def test_record_has_the_contract_fields_when_inspected(
        self, key: tuple[str, str], fields: dict[str, str]
    ):
        names = get_names()

        actual = {name: f.annotation for name, f in get_record(*key).model_fields.items()}

        assert actual == {name: eval(text, names) for name, text in fields.items()}

    @pytest.mark.parametrize("key", FIELDS, ids=[record for _, record in FIELDS])
    def test_only_contract_defaults_exist_when_a_field_is_absent(self, key: tuple[str, str]):
        fields = get_record(*key).model_fields

        defaults = {name: f.get_default() for name, f in fields.items() if not f.is_required()}

        assert defaults == DEFAULTS.get(key, {})

    @pytest.mark.parametrize(("module", "name"), ALIASES, ids=[name for _, name in ALIASES])
    def test_literal_has_the_contract_values_when_imported(self, module: str, name: str):
        assert getattr(load(module), name) == LITERALS[name]

    @pytest.mark.parametrize(
        ("module", "name", "field"),
        [("filings", "Document", "fetched_at"), ("digest", "Note", "created_at")],
    )
    def test_datetime_is_utc_when_store_returns_a_naive_value(
        self, module: str, name: str, field: str
    ):
        document = {
            "doc_id": "d1",
            "ticker": "TEST",
            "doc_type": "10-K",
            "title": "Annual report",
            "url": None,
            "period_end": None,
            "known_at": DAY,
            "private": False,
            "sha256": "0" * 64,
            "chars": 1,
        }
        values = document if name == "Document" else NOTE

        record = get_record(module, name).model_validate(
            {**values, field: MOMENT.replace(tzinfo=None)}
        )

        assert getattr(record, field) == MOMENT
        assert getattr(record, field).tzinfo is dt.UTC


class TestClosedValues:
    @pytest.mark.parametrize(
        ("module", "name", "values", "field"),
        CLOSED_FIELDS,
        ids=[f"{name}-{field}" for _, name, _, field in CLOSED_FIELDS],
    )
    def test_record_fails_when_value_is_not_in_the_closed_list(
        self, module: str, name: str, values: dict[str, Any], field: str
    ):
        record = get_record(module, name)
        record.model_validate(values)

        with pytest.raises(ValidationError) as caught:
            record.model_validate({**values, field: "bogus"})

        assert {error["loc"][0] for error in caught.value.errors()} == {field}

    def test_risk_change_fails_when_change_is_unknown(self, filing_passages):
        record = get_record("risks", "RiskChange")
        values = {"change": "added", "passage": filing_passages[0], "known_at": DAY}
        record.model_validate(values)

        with pytest.raises(ValidationError) as caught:
            record.model_validate({**values, "change": "edited"})

        assert {error["loc"][0] for error in caught.value.errors()} == {"change"}


class TestNoteDrafts:
    @pytest.mark.parametrize("count", [0, 5])
    def test_accepts_notes_when_count_is_at_most_five(self, count: int):
        drafts = load("digest").NoteDrafts.model_validate({"notes": [DRAFT] * count})

        assert len(drafts.notes) == count

    def test_fails_when_count_is_six(self):
        record = get_record("digest", "NoteDrafts")

        with pytest.raises(ValidationError) as caught:
            record.model_validate({"notes": [DRAFT] * 6})

        assert [error["loc"] for error in caught.value.errors()] == [("notes",)]


class TestConstants:
    def test_note_metrics_are_fact_metrics_and_ratios_when_imported(self):
        metrics = load("digest").NOTE_METRICS

        assert isinstance(metrics, frozenset)
        assert metrics == {metric.name for metric in facts.list_metrics()} | {
            "gross_margin",
            "operating_margin",
            "tax_rate",
        }

    def test_section_groups_match_the_contract_when_imported(self):
        assert load("passages").SECTION_GROUPS == {
            "mdna": ("item_7", "part1_item2"),
            "risk_factors": ("item_1a", "part2_item1a"),
            "exhibit_99": ("ex_99_1", "ex_99_2"),
        }

    def test_risk_labels_match_the_contract_when_imported(self):
        assert load("risks").LABELS == (
            "demand",
            "supply",
            "competition",
            "regulatory",
            "legal",
            "financial",
            "technology",
            "macro",
            "people",
            "other",
        )
