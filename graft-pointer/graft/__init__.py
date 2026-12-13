from __future__ import annotations


def default_cross_layers(model_id: str, span_layers: int = 2) -> tuple[int, ...]:
    """Compute default cross-attention layer indices leaving 2 decoder layers after the final gate when span_layers > 2."""
    low = model_id.lower()
    if span_layers <= 2:
        if "1.5b" in low:
            return (3, 8, 13, 18, 23, 27)
        if "3b" in low:
            return (5, 11, 17, 23, 29, 35)
        return (3, 7, 11, 15, 19, 23)
    n_layers = 36 if "3b" in low else (28 if "1.5b" in low else 24)
    lo = min(span_layers, n_layers - 3)
    hi = max(lo, n_layers - 3)
    return tuple(sorted({round(lo + i * (hi - lo) / 5) for i in range(6)}))
