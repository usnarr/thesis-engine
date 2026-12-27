import hashlib
import unicodedata
from itertools import pairwise


def test_passage_text_is_the_slice_at_its_offset_when_read_from_the_fixture(
    filing_text, filing_passages
):
    slices = [filing_text[p.offset : p.offset + len(p.text)] for p in filing_passages]

    assert len(slices) >= 3
    assert all(slices)
    assert slices == [p.text for p in filing_passages]


def test_passages_do_not_overlap_when_read_in_seq_order(filing_passages):
    assert [p.seq for p in filing_passages] == list(range(len(filing_passages)))
    for before, after in pairwise(filing_passages):
        assert before.offset + len(before.text) <= after.offset


def test_passages_carry_the_document_values_when_read_from_the_fixture(filing, filing_passages):
    for passage in filing_passages:
        assert passage.passage_id == f"{filing.doc_id}#{passage.seq:05d}"
        for name in ("doc_id", "ticker", "doc_type", "known_at", "private"):
            assert getattr(passage, name) == getattr(filing, name)


def test_document_describes_its_text_when_read_from_the_fixture(filing, filing_text):
    assert filing.chars == len(filing_text)
    assert filing.sha256 == hashlib.sha256(filing_text.encode()).hexdigest()
    assert unicodedata.is_normalized("NFC", filing_text)
    assert len(filing_text.encode()) > len(filing_text)
