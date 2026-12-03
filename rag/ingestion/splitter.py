"""Cut long text into overlapping chunks."""
import re

CHUNK_SIZE, OVERLAP = 900, 150


def split(text: str) -> list[str]:
    """Pack whole sentences and lines into chunks, repeating a little text between them."""
    parts = []
    for line in filter(str.strip, text.splitlines()):
        parts += re.split(r"(?<=[.!?。！？])(?=\s*\S)", line.strip() + "\n")
    # A "sentence" can still be huge, for example a table without full stops
    parts = [p[i:i + CHUNK_SIZE] for p in parts for i in range(0, len(p), CHUNK_SIZE)]
    chunks, current = [], []
    for part in parts:
        if current and sum(map(len, current)) + len(part) > CHUNK_SIZE:
            chunks.append("".join(current).strip())
            tail = []
            while current and sum(map(len, tail)) + len(current[-1]) <= OVERLAP:
                tail.insert(0, current.pop())
            current = tail
        current.append(part)
    return chunks + ["".join(current).strip()] if current else chunks
