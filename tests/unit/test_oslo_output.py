"""OUTPUT_MODEL=oslo: text and language on the document, no LLM, and the input fixes that apply to both modes."""
import os
from unittest.mock import MagicMock, patch, mock_open
import pytest

import src.task as task_module
from src.task import PdfContentExtractionTask, share_uri_to_path


class ConcretePdfTask(PdfContentExtractionTask):
    pass


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setenv("MOUNTED_SHARE_FOLDER", "/share")
    monkeypatch.setenv("APACHE_TIKA_URL", "http://apache-tika:9998/tika")
    monkeypatch.setattr(task_module, "OUTPUT_MODEL", "oslo")
    with patch("src.task.PdfContentExtractionTask.__init__", return_value=None):
        t = ConcretePdfTask.__new__(ConcretePdfTask)
        t.logger = MagicMock()
        t.task_uri = "http://task/1"
        t.results_container_uris = []
        return t


DOC = "http://data.lblod.info/id/documents/bijlage-1"


def test_oslo_writes_text_and_language_on_the_document_without_an_llm(task):
    result = {
        "content": "Gemeentelijk subsidiereglement voor het gebruik van herbruikbare luiers. Artikel 1. Doel.",
        "pdf_url": "share://attachments-tasks/t1/a.pdf",
        "byte_size": 512,
        "filename": "/share/attachments-tasks/t1/a.pdf",
        "document": DOC,
    }
    with patch.object(task, "fetch_data_from_input_container",
                      return_value={"filenames": ["a.pdf"], "download_urls": [result["pdf_url"]], "documents": [DOC]}), \
         patch.object(task, "extract_content_from_pdf", return_value=[result]), \
         patch.object(task, "create_output_container", return_value="http://container/1") as mock_container, \
         patch.object(task, "create_manifestation") as mock_manif, \
         patch.object(task, "create_eli_expression") as mock_expr, \
         patch("src.task.langdetect.detect", return_value="nl"), \
         patch("src.task.get_segmentor") as mock_segmentor, \
         patch("src.task.update") as mock_update:
        task.process()

    mock_segmentor.assert_not_called()
    mock_manif.assert_not_called()
    mock_expr.assert_not_called()
    mock_container.assert_called_once_with(DOC)
    assert task.results_container_uris == ["http://container/1"]

    query = mock_update.call_args[0][0]
    assert f"<{DOC}> prov:value" in query
    assert '@nl' in query
    assert f"<{task_module.LANGUAGE_CODE_TO_URI['nl']}>" in query
    assert "DELETE WHERE" in query  # an earlier text is replaced
    assert f"GRAPH <{task_module.OSLO_OUTPUT_GRAPH}>" in query


def test_oslo_with_no_pdfs_succeeds_without_doing_anything(task):
    with patch.object(task, "fetch_data_from_input_container",
                      return_value={"filenames": [], "download_urls": [], "documents": []}), \
         patch.object(task, "extract_content_from_pdf") as mock_extract, \
         patch("src.task.get_segmentor") as mock_segmentor:
        task.process()
    mock_extract.assert_not_called()
    mock_segmentor.assert_not_called()
    assert task.results_container_uris == []


def test_oslo_skipped_pdf_writes_no_text(task):
    skipped = {"skipped": True, "pdf_url": "share://x.pdf", "byte_size": 9, "filename": "/share/x.pdf", "document": DOC}
    with patch.object(task, "fetch_data_from_input_container",
                      return_value={"filenames": ["x.pdf"], "download_urls": ["share://x.pdf"], "documents": [DOC]}), \
         patch.object(task, "extract_content_from_pdf", return_value=[skipped]), \
         patch.object(task, "create_output_container") as mock_container, \
         patch("src.task.update") as mock_update:
        task.process()
    mock_update.assert_not_called()
    mock_container.assert_not_called()


def test_local_files_without_pdfs_are_not_an_error(task):
    with patch("src.task.query", return_value={"results": {"bindings": []}}) as mock_query:
        result = task._fetch_local_files("http://container/1")
    assert result == {"filenames": [], "download_urls": [], "documents": []}
    # only PDFs are taken from the container
    assert 'STR(?format) = "application/pdf"' in mock_query.call_args[0][0]


def test_remote_files_use_the_linked_document_or_else_the_pdf_url(task):
    linked, unlinked = "https://example.com/a.pdf", "https://example.com/GetPublication/?filename=b.pdf"
    bindings = [
        {"fileUrl": {"value": linked}, "uuid": {"value": "a"}, "document": {"value": DOC}},
        {"fileUrl": {"value": unlinked}, "uuid": {"value": "b"}},
    ]
    with patch("src.task.query", return_value={"results": {"bindings": bindings}}) as mock_query:
        result = task._fetch_remote_files("http://container/1")
    assert result == {
        "filenames": ["a.pdf", "b.pdf"],
        "download_urls": [linked, unlinked],
        "documents": [DOC, unlinked],
    }
    assert "OPTIONAL { ?remote nie:dataSource ?document . }" in mock_query.call_args[0][0]


@patch("src.task.os.makedirs")
@patch("src.task.os.path.isfile", return_value=True)
@patch("src.task.os.path.getsize", return_value=1024)
@patch("builtins.open", mock_open(read_data=b"pdf bytes"))
def test_oslo_processes_a_remote_pdf_from_input_to_output(mock_getsize, mock_isfile, mock_makedirs, task):
    url = "https://example.com/a.pdf"
    query_results = [
        {"results": {"bindings": [{"container": {"value": "http://container/in"}}]}},
        {"boolean": True},
        {"results": {"bindings": [{"fileUrl": {"value": url}, "uuid": {"value": "a"}}]}},
    ]
    meta = MagicMock()
    meta.json.return_value = {"xmpTPg:NPages": "2"}
    content = MagicMock()
    content.content = "tekst".encode("utf-8")
    with patch("src.task.query", side_effect=query_results), \
         patch("src.task.requests.get") as mock_get, \
         patch("src.task.requests.put", side_effect=[meta, content]), \
         patch("src.task.langdetect.detect", return_value="nl"), \
         patch.object(task, "create_output_container", return_value="http://container/out") as mock_container, \
         patch("src.task.update") as mock_update:
        task.process()
    assert mock_get.call_args[0][0] == url
    assert f"<{url}> prov:value" in mock_update.call_args[0][0]
    mock_container.assert_called_once_with(url)


def test_share_uri_maps_onto_the_mounted_share_folder():
    assert share_uri_to_path("share://attachments-tasks/t1/a.pdf", "/share") == "/share/attachments-tasks/t1/a.pdf"
    assert share_uri_to_path("share://extract/a.pdf", "/mnt/share") == "/mnt/share/extract/a.pdf"
    with pytest.raises(ValueError):
        share_uri_to_path("share://../etc/passwd", "/share")


@patch("src.task.requests.get")
@patch("src.task.os.path.isfile", return_value=True)
@patch("src.task.os.path.getsize", return_value=1024)
@patch("builtins.open", mock_open(read_data=b"pdf bytes"))
def test_local_share_file_is_read_from_the_share_folder_not_downloaded(mock_getsize, mock_isfile, mock_get, task):
    meta = MagicMock()
    meta.json.return_value = {"xmpTPg:NPages": "2"}
    content = MagicMock()
    content.content = "tekst".encode("utf-8")
    with patch("src.task.requests.put", side_effect=[meta, content]):
        results = task.extract_content_from_pdf({
            "filenames": ["a.pdf"],
            "download_urls": ["share://attachments-tasks/t1/a.pdf"],
            "documents": [DOC],
        })
    mock_get.assert_not_called()
    mock_isfile.assert_called_with("/share/attachments-tasks/t1/a.pdf")
    assert results[0]["content"] == "tekst"
    assert results[0]["document"] == DOC


@pytest.mark.parametrize("output_model, operation", [("eli", "pdf-to-eli"), ("oslo", "pdf-to-oslo")])
def test_task_operation_follows_the_output_model(output_model, operation):
    assert task_module.task_operation(output_model) == f"http://lblod.data.gift/id/jobs/concept/TaskOperation/{operation}"
