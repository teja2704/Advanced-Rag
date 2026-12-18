"""Output/input guards: citation validation and prompt-injection flagging."""
import re

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)*(previous|prior|above|earlier|system)\s+"
    r"(instructions?|prompts?|rules?|messages?)"
    r"|you\s+are\s+now\s+(a|an|in)\b|reveal\s+(your|the)\s+(system\s+)?(prompt|instructions)"
    r"|new\s+instructions\s*:", re.I)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def validate_citations(answer: str, n_sources: int) -> tuple[str, set[int]]:
    """Remove [k] markers that don't point at a real excerpt. Returns (clean answer, invalid numbers)."""
    invalid: set[int] = set()

    def fix(m: re.Match) -> str:
        k = int(m.group(1))
        if 1 <= k <= n_sources:
            return m.group(0)
        invalid.add(k)
        return ""

    return re.sub(r"\[(\d+)\]", fix, answer), invalid
