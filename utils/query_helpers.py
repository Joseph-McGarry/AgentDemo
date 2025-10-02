import re

def normalize_query(query: str, aliases: dict[str, str]) -> str:
    q = query
    for acr, full in aliases.items():
        # word-boundary, case-insensitive replace
        q = re.sub(rf"\b{re.escape(acr)}\b", full, q, flags=re.IGNORECASE)
    return q
