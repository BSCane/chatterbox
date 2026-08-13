"""Helpers for sizing the T3 speech-token generation budget.

Kept dependency-free (no torch/transformers) so it can be unit-tested without
importing the heavy ``chatterbox`` package.
"""

# Extra speech tokens reserved for the stop token / rounding.
_STOP_TOKEN_MARGIN = 16


def compute_max_new_tokens(n_text_tokens, max_speech_tokens, max_text_tokens):
    """Return the speech-token budget for a text sequence.

    The T3 model is trained with a speech-to-text token ratio of
    ``max_speech_tokens / max_text_tokens`` (4096 / 2048 == 2 for the
    multilingual model). Scaling the budget by that ratio keeps short inputs
    fast (few wasted sampling steps) while giving long inputs enough room to
    avoid truncation. The result is clamped to ``max_speech_tokens``.
    """
    ratio = max_speech_tokens / max_text_tokens
    return min(int(n_text_tokens * ratio + _STOP_TOKEN_MARGIN), max_speech_tokens)
