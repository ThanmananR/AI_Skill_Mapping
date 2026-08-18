"""
modules/resume_parser.py

Extracts raw text from an uploaded resume file (PDF or DOCX). This module
has no Streamlit dependency -- it works on a file-like object (anything with
a .read() -- Streamlit's UploadedFile satisfies this) and a filename so it
can dispatch on extension, which makes it independently unit-testable.

Used by: modules/skill_extractor.py (consumes the returned text),
called from app.py's Skill Input page.
"""

import io
from pathlib import Path

import pdfplumber
from docx import Document


class ResumeParsingError(Exception):
    """Raised when a resume file cannot be parsed (corrupt, empty, unsupported)."""
    pass


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF file's raw bytes using pdfplumber."""
    text_chunks = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            if len(pdf.pages) == 0:
                raise ResumeParsingError("The uploaded PDF has no pages.")
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text:
                    text_chunks.append(page_text)
    except ResumeParsingError:
        raise
    except Exception as e:
        raise ResumeParsingError(f"Could not read the PDF file. It may be corrupted, "
                                  f"password-protected, or a scanned image without "
                                  f"selectable text. Details: {e}")
    return "\n".join(text_chunks)


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract all text (paragraphs + table cells) from a DOCX file's raw bytes."""
    text_chunks = []
    try:
        document = Document(io.BytesIO(file_bytes))
        for para in document.paragraphs:
            if para.text.strip():
                text_chunks.append(para.text)
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text_chunks.append(cell.text)
    except Exception as e:
        raise ResumeParsingError(f"Could not read the DOCX file. It may be corrupted "
                                  f"or not a valid Word document. Details: {e}")
    return "\n".join(text_chunks)


def extract_resume_text(uploaded_file, filename: str = None) -> str:
    """
    Extract raw text from an uploaded resume file.

    Parameters
    ----------
    uploaded_file : file-like object with .read() (e.g. Streamlit's UploadedFile)
                    or raw bytes.
    filename : str, optional. If uploaded_file doesn't expose a `.name`
               attribute, pass the filename explicitly so the extension
               can be detected.

    Returns
    -------
    str : the extracted plain text (may be empty if the document had no
          extractable text, e.g. a scanned/image-only PDF).

    Raises
    ------
    ResumeParsingError : if the file type is unsupported, unreadable, or
                         the extracted text is empty/too short to be useful.
    """
    if isinstance(uploaded_file, (bytes, bytearray)):
        file_bytes = bytes(uploaded_file)
        name = filename or ""
    else:
        name = filename or getattr(uploaded_file, "name", "") or ""
        # Streamlit's UploadedFile supports getvalue(); fall back to read().
        if hasattr(uploaded_file, "getvalue"):
            file_bytes = uploaded_file.getvalue()
        else:
            file_bytes = uploaded_file.read()

    if not file_bytes:
        raise ResumeParsingError("The uploaded file appears to be empty.")

    extension = Path(name).suffix.lower().lstrip(".")

    if extension == "pdf":
        text = _extract_text_from_pdf(file_bytes)
    elif extension == "docx":
        text = _extract_text_from_docx(file_bytes)
    elif extension == "doc":
        raise ResumeParsingError(
            "Legacy .doc files are not supported. Please save/export the resume "
            "as .docx or .pdf and upload again."
        )
    else:
        raise ResumeParsingError(
            f"Unsupported file type '.{extension}'. Please upload a PDF or DOCX resume."
        )

    cleaned = text.strip()
    if len(cleaned) < 20:
        raise ResumeParsingError(
            "No usable text could be extracted from this file. If it's a "
            "scanned/image-based PDF, try exporting a text-based version instead."
        )

    return cleaned
