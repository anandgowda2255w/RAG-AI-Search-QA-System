"""Read an uploaded file and add it to the store."""

import io
import logging

from PIL import Image
from pypdf import PdfReader

from ..guardrails.redaction import redact
from ..models import embeddings
from ..models.client import LLMError
from ..storage.exists import DocumentExists
from .chunk import Chunk
from .images import read_image
from ..config import env
from ..retrieval.strategies import chunk


def split(text):
    return chunk(text, env("CHUNK_MODE", "original"))


TEXT_TYPES = ("txt", "md", "csv")
IMAGE_TYPES = ("png", "jpg", "jpeg", "webp")
FILE_TYPES = ["pdf", *TEXT_TYPES, *IMAGE_TYPES]
MAX_PDF_IMAGES, MIN_IMAGE_PX = 20, 200
MAX_PAGES, MAX_CHARS = 1000, 3_000_000
Image.MAX_IMAGE_PIXELS = 50_000_000  # Pillow refuses images over twice this size

log = logging.getLogger(__name__)


def read_pdf(name: str, data: bytes) -> tuple[list, list, bool]:
    """(pages, images, whether images were left out). Any broken file is a ValueError."""
    pages, images, skipped, size = [], [], False, 0
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"{name}: the PDF is password protected")
        if len(reader.pages) > MAX_PAGES:
            raise ValueError(f"{name}: PDFs can have up to {MAX_PAGES} pages")
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            size += len(text)
            if size > MAX_CHARS:
                raise ValueError(f"{name}: there is too much text, split the file")
            pages.append((number, text))
            for key in [] if skipped else page.images.keys():
                if len(images) == MAX_PDF_IMAGES:
                    skipped = True
                    break
                try:
                    item = page.images[key]
                    if item.image and min(item.image.size) >= MIN_IMAGE_PX:
                        images.append((number, item.data))
                except Exception:  # one odd picture shouldn't lose the document
                    log.info("skipped an unreadable image on page %s", number)
    except ValueError:
        raise
    except Exception as e:  # pypdf raises many types for damaged files
        log.warning("PDF could not be read: %s", type(e).__name__)
        raise ValueError(f"{name}: the PDF is damaged or can't be read") from None
    return pages, images, skipped


def load(name: str, data: bytes) -> tuple[list[Chunk], list[str]]:
    """(chunks, warnings) for one uploaded file."""
    kind = name.rsplit(".", 1)[-1].lower()
    pages: list[tuple[int, str]] = []
    images: list[tuple[int, bytes]] = []
    warnings = []

    if kind in TEXT_TYPES:
        pages = [(1, data.decode("utf-8-sig", errors="replace"))]
    elif kind in IMAGE_TYPES:
        images = [(1, data)]
    elif kind == "pdf":
        pages, images, skipped = read_pdf(name, data)
        if skipped:
            warnings.append(f"{name}: only the first {MAX_PDF_IMAGES} images were read")
    else:
        raise ValueError(f"{name}: this file type isn't supported")

    if sum(len(body) for _, body in pages) > MAX_CHARS:
        raise ValueError(f"{name}: there is too much text, split the file")
    # PostgreSQL text can't hold NUL characters
    pages = [(number, body.replace("\0", "")) for number, body in pages]

    chunks = [
        Chunk(text, number) for number, body in pages for text in split(redact(body))
    ]
    for number, raw in images:
        try:
            description, jpeg = read_image(raw)
        except LLMError as e:
            warnings.append(f"{name}: images were skipped. {e}")
            break
        except (OSError, ValueError, Image.DecompressionBombError):
            warnings.append(f"{name}: an image on page {number} couldn't be opened")
            continue
        chunks += [Chunk(text, number, jpeg) for text in split(redact(description))]
    return chunks, warnings


MAX_NAME = 200


def add_file(store, name: str, data: bytes, replace: bool = False) -> tuple[int, list[str]]:
    """Read, embed and save a file. Returns (number of chunks, warnings).

    A document with the same name is only replaced when asked to, and only once the new file
    has been read.
    """
    if not name.strip() or len(name) > MAX_NAME:
        raise ValueError(f"File names can have up to {MAX_NAME} characters")
    if not replace and any(name == existing for existing, _ in store.documents()):
        raise DocumentExists(name)  # before the slow part; the store checks again
    chunks, warnings = load(name, data)
    if not chunks:
        return 0, warnings + [f"{name}: no readable text was found"]
    model, vectors = embeddings.embed_model(), None
    try:
        vectors = embeddings.embed([c.text for c in chunks], model)
    except LLMError as e:
        warnings.append(f"{name}: added with keyword search only. {e}")
    store.add(name, chunks, vectors, model, replace)
    return len(chunks), warnings
