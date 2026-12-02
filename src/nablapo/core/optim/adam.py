"""Adam behind global-norm and element-wise gradient clipping."""

import optax


def adam(lr, b1, b2, global_clip=1.0, elem_clip=0.0, eps=1e-8):
    """optax chain: clip_by_global_norm(global_clip), clip(elem_clip) when > 0, adam(lr, b1, b2, eps)."""
    parts = [optax.clip_by_global_norm(global_clip)] if global_clip > 0 else []
    if elem_clip > 0:
        parts.append(optax.clip(elem_clip))
    parts.append(optax.adam(lr, b1=b1, b2=b2, eps=eps))
    return optax.chain(*parts)
