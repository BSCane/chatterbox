"""Unit tests for the dynamic ``max_new_tokens`` speech-token budget.

This guards the T3 speech-generation ceiling introduced to replace the old
hardcoded ``max_new_tokens=1000``: short inputs should get a small budget and
long inputs should not be truncated.

The heavy ``chatterbox`` package is intentionally NOT imported here (its
``__init__`` pulls in torch/transformers). Instead the dependency-free
``token_budget`` module is loaded directly from ``src/chatterbox``, so this
suite runs in well under a second and can be executed in CI without a GPU.
"""

import sys
import unittest
from pathlib import Path

# Load the dependency-free module directly, bypassing the heavy package init.
_SRC_CHATTERBOX = Path(__file__).resolve().parent / "src" / "chatterbox"
sys.path.insert(0, str(_SRC_CHATTERBOX))

import token_budget  # noqa: E402


# Values from T3Config (src/chatterbox/models/t3/modules/t3_config.py).
MAX_SPEECH_TOKENS = 4096
MAX_TEXT_TOKENS = 2048


class ComputeMaxNewTokensTest(unittest.TestCase):
    def _budget(self, n_text_tokens):
        return token_budget.compute_max_new_tokens(
            n_text_tokens,
            max_speech_tokens=MAX_SPEECH_TOKENS,
            max_text_tokens=MAX_TEXT_TOKENS,
        )

    def test_exact_formula(self):
        # ratio == 4096 / 2048 == 2.0, plus a 16-token stop/rounding margin.
        self.assertEqual(self._budget(26), 26 * 2 + 16)
        self.assertEqual(self._budget(857), 857 * 2 + 16)

    def test_short_input_gets_small_budget(self):
        # ~5 and ~10 Chinese characters tokenize to ~26 and ~49 text tokens.
        self.assertLess(self._budget(26), 1000)
        self.assertLess(self._budget(49), 1000)

    def test_benchmark_input_is_not_truncated(self):
        # The 181-character benchmark tokenizes to 855 tokens + SOT/EOT = 857.
        self.assertGreater(self._budget(857), 1000)

    def test_budget_scales_monotonically(self):
        budgets = [self._budget(n) for n in (26, 49, 144, 285, 857, 2000)]
        self.assertEqual(budgets, sorted(budgets))

    def test_clamped_to_max_speech_tokens(self):
        self.assertEqual(self._budget(100_000), MAX_SPEECH_TOKENS)
        self.assertEqual(self._budget(5000), MAX_SPEECH_TOKENS)

    def test_always_positive_and_bounded(self):
        for n in range(1, 6000, 137):
            budget = self._budget(n)
            self.assertGreater(budget, 0)
            self.assertLessEqual(budget, MAX_SPEECH_TOKENS)


if __name__ == "__main__":
    unittest.main()
