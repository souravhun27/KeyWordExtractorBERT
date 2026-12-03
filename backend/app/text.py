"""Text plumbing: cleaning, sentence splitting, tokenisation, chunking, file parsing."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

# Function words + filler. Curated from the classic Glasgow/sklearn list, minus nouns
# that make legitimate keyphrases ("system", "interest", "detail", "name", "fire"...).
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above across after afterwards again against all almost alone along already also although
    always am among amongst an and another any anyhow anyone anything anyway anywhere are around as at
    back be became because become becomes becoming been before beforehand behind being below beside
    besides between beyond both but by can cannot cant co could couldnt do does doing done down due
    during each eg eight either eleven else elsewhere enough etc even ever every everyone everything
    everywhere except few fifteen fifty first five for former formerly forty four from further get gets
    got give go had has hasnt have having he hence her here hereafter hereby herein hereupon hers herself
    him himself his how however hundred i ie if in inc indeed into is it its itself just keep last latter
    latterly least less ltd made make makes many may me meanwhile might mine more moreover most mostly
    much must my myself namely neither never nevertheless next nine no nobody none noone nor not nothing
    now nowhere of off often on once one only onto or other others otherwise our ours ourselves out over
    own per perhaps please put rather re same say says said see seem seemed seeming seems several she
    should since six sixty so some somehow someone something sometime sometimes somewhere still such
    take ten than that the their them themselves then thence there thereafter thereby therefore therein
    thereupon these they third this those though three through throughout thru thus to together too
    toward towards twelve twenty two un under until up upon us very via was we well were what whatever
    when whence whenever where whereafter whereas whereby wherein whereupon wherever whether which while
    whither who whoever whole whom whose why will with within without would yet you your yours yourself
    yourselves
    use used using uses new like way ways able lot lots thing things really based including include
    includes included various often usually second today yesterday tomorrow year years time times day
    days let lets shall
    """.split()
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'“(\[]?[A-Z0-9])|\n{2,}|\n(?=\s*[-*•\d]+[.)]?\s)")
_SEGMENT_SPLIT = re.compile(r"[,;:()\[\]{}\"“”‘’!?.|/\\—–]+|\s-\s")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*|\d+[A-Za-z][A-Za-z0-9]*")
_WORD = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate PDF line breaks
    text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)  # join hard-wrapped lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if len(p) > 1]


def phrase_segments(sentence: str) -> list[list[str]]:
    """Split a sentence at punctuation so phrases never cross a comma/bracket."""
    out = []
    for seg in _SEGMENT_SPLIT.split(sentence):
        toks = _TOKEN.findall(seg)
        if toks:
            out.append(toks)
    return out


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS and len(w) > 1]


@dataclass
class Chunk:
    id: int
    text: str
    start: int  # char offset into the cleaned document


def chunk_text(text: str, target_words: int = 110, overlap_sents: int = 1) -> list[Chunk]:
    """Sentence-aware chunking with a one-sentence overlap for retrieval."""
    sents = split_sentences(text)
    chunks: list[Chunk] = []
    buf: list[tuple[str, int]] = []  # (sentence, char offset)
    count = 0
    fresh = 0  # sentences added since the last flush
    cursor = 0

    def flush():
        nonlocal buf, count, fresh
        chunks.append(Chunk(id=len(chunks), text=" ".join(s for s, _ in buf), start=buf[0][1]))
        buf = buf[-overlap_sents:] if overlap_sents else []
        count = sum(len(s.split()) for s, _ in buf)
        fresh = 0

    for s in sents:
        pos = text.find(s[:40], cursor)
        if pos >= 0:
            cursor = pos
        n = len(s.split())
        if fresh and count + n > target_words and count > target_words * 0.4:
            flush()
        buf.append((s, max(pos, 0)))
        count += n
        fresh += 1
    if fresh:
        flush()
    return chunks or [Chunk(id=0, text=text, start=0)]


def extract_file(filename: str, data: bytes) -> tuple[str, int | None]:
    """Return (text, pages) for PDF / TXT / MD uploads."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n\n".join(pages), len(pages)
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc), None
        except UnicodeDecodeError:
            continue
    raise ValueError("Unsupported file encoding")
