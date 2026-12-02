"""Polyak average of the actor."""


def decay_at(cfg, n):
    """The decay of averaging step n (0-based): cfg.decay, or with warmup min(decay, (1 + n) / (10 + n))."""
    return min(cfg.decay, (1.0 + n) / (10.0 + n)) if cfg.warmup else cfg.decay
