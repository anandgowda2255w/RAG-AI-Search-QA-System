"""Read an uploaded file and add it to the store."""

import io

from pypdf import PdfReader

from ..guardrails.redaction import redact
from ..models import embeddings
from ..models.client import LLMError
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
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            pages.append((number, page.extract_text() or ""))
            for item in page.images:
                if item.image and min(item.image.size) >= MIN_IMAGE_PX:
                    images.append((number, item.data))
    else:
        raise ValueError(f"{name}: this file type isn't supported")

    if len(images) > MAX_PDF_IMAGES:
        warnings.append(
            f"{name}: only the first {MAX_PDF_IMAGES} of {len(images)} images were read"
        )

    chunks = [
        Chunk(text, number) for number, body in pages for text in split(redact(body))
    ]
    for number, raw in images[:MAX_PDF_IMAGES]:
        try:
            description, jpeg = read_image(raw)
        except LLMError as e:
            warnings.append(f"{name}: images were skipped. {e}")
            break
        except OSError:
            warnings.append(f"{name}: an image on page {number} couldn't be opened")
            continue
        chunks += [Chunk(text, number, jpeg) for text in split(redact(description))]
    return chunks, warnings


def add_file(store, name: str, data: bytes) -> tuple[int, list[str]]:
    """Read, embed and save a file. Returns (number of chunks, warnings)."""
    chunks, warnings = load(name, data)
    if not chunks:
        return 0, warnings + [f"{name}: no readable text was found"]
    model, vectors = embeddings.embed_model(), None
    try:
        vectors = embeddings.embed([c.text for c in chunks], model)
    except LLMError as e:
        warnings.append(f"{name}: added with keyword search only. {e}")
    store.add(name, chunks, vectors, model)
    return len(chunks), warnings
