"""Pretty-print a trellis the way it is drawn on the board."""
from __future__ import annotations

import numpy as np


def format_trellis(table, state_names=None, obs=None, fmt: str = "{:.4g}", title: str = "") -> str:
    """``table`` is ``(T, N)`` in the *probability* domain (use ``np.exp`` on log tables)."""
    table = np.asarray(table)
    T, N = table.shape
    names = state_names or [f"q{j}" for j in range(N)]
    head = ["t"] + (["x_t"] if obs is not None else []) + list(names)
    rows = [head]
    for t in range(T):
        rows.append([str(t + 1)] + ([str(obs[t])] if obs is not None else [])
                    + [fmt.format(v) for v in table[t]])
    widths = [max(len(r[c]) for r in rows) for c in range(len(head))]
    lines = [title] if title else []
    for r in rows:
        lines.append("  ".join(s.rjust(w) for s, w in zip(r, widths)))
    return "\n".join(lines)
