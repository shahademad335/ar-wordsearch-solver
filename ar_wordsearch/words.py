
from __future__ import annotations

from pathlib import Path
from typing import List


def load_words(path: str | Path) -> List[str]:
    
    words: List[str] = []
    seen = set()
    text = Path(path).read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        word = "".join(ch for ch in line if ch.isalpha()).upper()
        if word and word not in seen:
            seen.add(word)
            words.append(word)
    if not words:
        raise ValueError(f"No words found in {path}")
    return words
