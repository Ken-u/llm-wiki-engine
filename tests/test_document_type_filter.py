"""Tests for source document type filtering.

Figures (png/jpg/svg), diagrams (puml) and other assets live in a repository
checkout but are referenced from markdown documents. They must never be listed,
queued or compiled as documents of their own: reading them as text feeds binary
bytes to the LLM and produces fabricated wiki pages.
"""

import pytest

from app.documents.parser import (
    UnsupportedDocumentType,
    is_supported_document,
    parse_document,
)
from app.ingest.files import (
    is_project_source_asset,
    is_project_source_file,
    list_project_source_files,
)


def test_parse_document_rejects_unsupported_types(tmp_path):
    image = tmp_path / "diagram.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    with pytest.raises(UnsupportedDocumentType):
        parse_document(image)


def test_parse_document_rejects_files_without_extension(tmp_path):
    bare = tmp_path / "Makefile"
    bare.write_text("all:\n\techo hi\n", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentType):
        parse_document(bare)


def test_parse_document_still_reads_markdown(tmp_path):
    md = tmp_path / "guide.md"
    md.write_text("# 标题\n正文\n", encoding="utf-8")

    assert parse_document(md) == "# 标题\n正文\n"


def test_is_supported_document_covers_documents_only(tmp_path):
    assert is_supported_document(tmp_path / "a.md")
    assert is_supported_document(tmp_path / "a.MARKDOWN")
    assert is_supported_document(tmp_path / "a.pdf")
    assert is_supported_document(tmp_path / "a.docx")
    assert is_supported_document(tmp_path / "a.txt")

    assert not is_supported_document(tmp_path / "a.png")
    assert not is_supported_document(tmp_path / "a.jpg")
    assert not is_supported_document(tmp_path / "a.svg")
    assert not is_supported_document(tmp_path / "a.puml")
    assert not is_supported_document(tmp_path / "a.ttf")
    assert not is_supported_document(tmp_path / "a.py")
    assert not is_supported_document(tmp_path / "Makefile")


def test_is_project_source_file_rejects_figures_but_keeps_assets_previewable(tmp_path):
    source_root = tmp_path / "repo"
    source_root.mkdir()
    md = source_root / "guide.md"
    md.write_text("# guide\n", encoding="utf-8")
    png = source_root / "diagram.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    puml = source_root / "diagram.puml"
    puml.write_text("@startuml\n@enduml\n", encoding="utf-8")

    assert is_project_source_file(md, source_root) is True
    assert is_project_source_file(png, source_root) is False
    assert is_project_source_file(puml, source_root) is False

    # Preview stays read-only friendly so embedded figures remain viewable.
    assert is_project_source_asset(png, source_root) is True
    assert is_project_source_asset(puml, source_root) is True
    assert is_project_source_asset(md, source_root) is True


def test_list_project_source_files_skips_figures(tmp_path):
    project = tmp_path / "project"
    (project / "raw" / "sources" / "DISPLAY").mkdir(parents=True)
    (project / "raw" / "sources" / "DISPLAY" / "guide.md").write_text("# guide\n", encoding="utf-8")
    (project / "raw" / "sources" / "DISPLAY" / "layout.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (project / "raw" / "sources" / "DISPLAY" / "layout.svg").write_text("<svg/>", encoding="utf-8")
    (project / "raw" / "sources" / "DISPLAY" / "flow.puml").write_text("@startuml", encoding="utf-8")

    source_root, files = list_project_source_files(str(project))

    assert source_root == project / "raw" / "sources"
    assert [path.relative_to(source_root).as_posix() for path in files] == ["DISPLAY/guide.md"]


def test_list_project_source_files_offers_nothing_when_only_figures_exist(tmp_path):
    project = tmp_path / "project"
    provider = project / ".llm-wiki" / "source-repos" / "default"
    (provider / "figures").mkdir(parents=True)
    (provider / "figures" / "only-image.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    _source_root, files = list_project_source_files(str(project))

    assert files == []
