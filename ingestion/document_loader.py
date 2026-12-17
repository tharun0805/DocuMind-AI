import os
import io
from loguru import logger

from ingestion.pdf_loader import load_pdf
from ingestion.docx_loader import load_docx
from ingestion.pptx_loader import load_pptx
from ingestion.xlsx_loader import load_xlsx
from ingestion.csv_loader import load_csv
from ingestion.text_loader import load_txt


def load_document(file_path: str) -> str:
    extension = os.path.splitext(file_path)[1].lower()

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".pptx": load_pptx,
        ".xlsx": load_xlsx,
        ".csv": load_csv,
        ".txt": load_txt,
    }

    if extension not in loaders:
        logger.error(f"Unsupported file type: {extension}")
        raise ValueError(f"Unsupported file type: {extension}")

    logger.info(f"Loading document: {file_path}")
    return loaders[extension](file_path)


def load_document_bytes(name: str, data: bytes) -> str:
    """Extract uploaded content directly from memory, without a server file."""
    extension = os.path.splitext(name)[1].lower()
    if extension == ".pdf":
        try:
            import pymupdf
            with pymupdf.open(stream=data, filetype="pdf") as document:
                return "\n".join(page.get_text() for page in document)
        except ImportError:
            from pypdf import PdfReader
            return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if extension == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs if p.text.strip())
    if extension == ".pptx":
        from pptx import Presentation
        return "\n".join(p.text for slide in Presentation(io.BytesIO(data)).slides
                         for shape in slide.shapes if shape.has_text_frame
                         for p in shape.text_frame.paragraphs if p.text.strip())
    if extension == ".xlsx":
        import openpyxl
        workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            return "\n".join(line for sheet in workbook for line in
                             ([f"Sheet: {sheet.title}"] + [" | ".join(str(cell) for cell in row if cell is not None)
                                                       for row in sheet.iter_rows(values_only=True)]))
        finally:
            workbook.close()
    if extension == ".csv":
        import pandas as pd
        frame = pd.read_csv(io.BytesIO(data), low_memory=False)
        return "\n".join([" | ".join(str(c) for c in frame.columns)] +
                         [" | ".join("" if cell is None or (isinstance(cell, float) and pd.isna(cell))
                                     else str(cell) for cell in row)
                          for row in frame.itertuples(index=False, name=None)])
    if extension == ".txt":
        return data.decode("utf-8-sig")
    raise ValueError(f"Unsupported file type: {extension}")
