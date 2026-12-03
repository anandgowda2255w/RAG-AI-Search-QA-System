from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    page: int = 1
    image: bytes | None = None
    id: int = 0
    document: str = ""
