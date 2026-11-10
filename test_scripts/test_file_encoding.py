"""Tests for UTF-8 text file handling on Windows."""
from geneknow.utils.helpers import write_text_utf8


def test_write_text_utf8_handles_non_ascii(tmp_path):
    path = tmp_path / "synopsis.txt"
    text = "SOX9 signaling involves TGF-β and β-catenin."

    write_text_utf8(path, text)

    assert path.read_text(encoding="utf-8") == text
    assert "β" in path.read_text(encoding="utf-8")


def test_write_text_utf8_overwrites_existing_file(tmp_path):
    path = tmp_path / "summary.txt"
    path.write_text("old", encoding="utf-8")

    write_text_utf8(path, "new β value")

    assert path.read_text(encoding="utf-8") == "new β value"
