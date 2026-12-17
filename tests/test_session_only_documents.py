import io
import unittest
from unittest.mock import Mock, patch

from ingestion.document_loader import load_document_bytes
from tools.dataframe_tool import load_dataframe
from utils.validator import validate_upload_bytes


class SessionOnlyDocumentTests(unittest.TestCase):
    def test_document_processing_keeps_bytes_in_session_without_disk_file(self):
        from app import main as app_main
        from memory.file_memory_manager import FileMemoryManager

        class State(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        state = State(multi_docs=[], multi_chat=[], fmm=FileMemoryManager(),
                      chat=[], quiz_store={}, doc_ready=False)
        upload = Mock(name="note.txt")
        upload.name = "note.txt"
        upload.getvalue.return_value = b"Private evidence stays in memory"
        index = Mock()
        deps = {"validate_upload_bytes": validate_upload_bytes,
                "load_document_bytes": load_document_bytes,
                "chunk_text": lambda text: [text]}
        with patch.object(app_main.st, "session_state", state), \
             patch.object(app_main.st, "progress", return_value=Mock()), \
             patch.object(app_main.st, "empty", return_value=Mock()), \
             patch.object(app_main, "_build_indexes", return_value=index), \
             patch.object(app_main, "_schedule_prompts"), \
             patch("app.prompt_suggestions.suggested_questions", return_value=[]), \
             patch("tempfile.NamedTemporaryFile", side_effect=AssertionError("disk write")):
            self.assertTrue(app_main.process_doc(upload, deps))
        self.assertEqual(state.file_bytes, upload.getvalue.return_value)
        self.assertEqual(state.multi_docs[0]["bytes"], upload.getvalue.return_value)
        self.assertEqual(state.file_path, "note.txt")

    def test_pdf_is_loaded_from_bytes(self):
        import pymupdf

        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((50, 50), "Private PDF evidence")
        data = document.tobytes()
        document.close()
        self.assertIn("Private PDF evidence", load_document_bytes("evidence.pdf", data))

    def test_text_and_csv_are_loaded_without_a_file(self):
        self.assertEqual(load_document_bytes("note.txt", b"hello\nworld"), "hello\nworld")
        csv = b"name,score\nAsha,9\nRavi,7\n"
        self.assertIn("Asha | 9", load_document_bytes("scores.csv", csv))
        frame = load_dataframe("scores.csv", file_bytes=csv)
        self.assertEqual(frame.loc[0, "score"], 9)

    def test_office_documents_are_loaded_from_bytes(self):
        from docx import Document
        from pptx import Presentation
        import openpyxl

        doc = Document()
        doc.add_paragraph("Private document text")
        buffer = io.BytesIO()
        doc.save(buffer)
        self.assertIn("Private document text", load_document_bytes("private.docx", buffer.getvalue()))

        slides = Presentation()
        slide = slides.slides.add_slide(slides.slide_layouts[5])
        slide.shapes.title.text = "Private slide text"
        buffer = io.BytesIO()
        slides.save(buffer)
        self.assertIn("Private slide text", load_document_bytes("slides.pptx", buffer.getvalue()))

        workbook = openpyxl.Workbook()
        workbook.active.append(["name", "score"])
        workbook.active.append(["Asha", 9])
        buffer = io.BytesIO()
        workbook.save(buffer)
        self.assertIn("Asha | 9", load_document_bytes("scores.xlsx", buffer.getvalue()))
        self.assertEqual(load_dataframe("scores.xlsx", file_bytes=buffer.getvalue()).loc[0, "score"], 9)

    def test_session_limits_are_enforced_before_processing(self):
        existing = [{"name": f"doc-{i}.txt", "bytes": b"x"} for i in range(10)]
        self.assertFalse(validate_upload_bytes("another.txt", b"new", existing)[0])
        self.assertTrue(validate_upload_bytes("doc-0.txt", b"replacement", existing)[0])
        self.assertFalse(validate_upload_bytes("empty.txt", b"", [])[0])
        self.assertFalse(validate_upload_bytes("bad.exe", b"bad", [])[0])


if __name__ == "__main__":
    unittest.main()
