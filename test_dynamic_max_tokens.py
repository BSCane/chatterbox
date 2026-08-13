"""Simulate user inputs of different text lengths to verify dynamic max_new_tokens.

This script intentionally does NOT import the heavy `chatterbox` package (which
pulls in the LLM/torch stack and takes minutes to import). Instead it reuses the
exact sizing formula from `src/chatterbox/mtl_tts.py:generate` and feeds it
text-token counts measured from the real tokenizer by `calibrate_tokens.py`.

The goal is to confirm:
  - short texts receive a small speech budget (few wasted sampling steps), and
  - long texts receive a budget large enough to avoid truncation (the previous
    hardcoded value of 1000 truncated ~180-char Chinese input).
"""

# Constants mirroring src/chatterbox/models/t3/modules/t3_config.py
MAX_SPEECH_TOKENS = 4096
MAX_TEXT_TOKENS = 2048

# Ratio measured by calibrate_tokens.py: ~4.72 text tokens per Chinese char
# (Cangjie encoding expands each hanzi into several grapheme tokens).
TEXT_TOKENS_PER_CHAR = 4.72

# Extra SOT + EOT tokens appended to the text sequence in mtl_tts.generate.
SPECIAL_TEXT_TOKENS = 2

# Safety margin added in the production formula.
MARGIN = 16


def compute_max_new_tokens(n_text_tokens: int) -> int:
    """Mirror of the dynamic sizing in `mtl_tts.generate`."""
    return min(
        int(n_text_tokens * (MAX_SPEECH_TOKENS / MAX_TEXT_TOKENS) + MARGIN),
        MAX_SPEECH_TOKENS,
    )


def estimate_text_tokens(n_chars: int) -> int:
    """Estimate text-token count for a Chinese input of `n_chars` characters."""
    return int(round(n_chars * TEXT_TOKENS_PER_CHAR)) + SPECIAL_TEXT_TOKENS


def build_samples():
    """Return (label, n_chars) pairs representing varied user inputs."""
    short = "你好世界啊"
    medium = "今天天气真不错啊哈哈"
    long_paragraph = (
        "人工智能技术的快速发展正在深刻改变着我们的生活方式。"
        "从智能语音助手到自动驾驶汽车，从医疗诊断到金融分析，"
        "AI的应用已经渗透到社会生活的方方面面。"
        "深度学习、自然语言处理、计算机视觉等前沿技术，"
        "正在不断突破人类认知的边界。"
        "与此同时，我们也需要关注AI伦理问题，"
        "确保技术发展始终服务于人类的福祉。"
        "未来，人机协作将成为新的常态，"
        "让我们共同期待这个充满无限可能的智能时代。"
    )
    return [
        ("5 chars", len(short)),
        ("10 chars", len(medium)),
        ("30 chars", 30),
        ("60 chars", 60),
        ("181 chars (benchmark)", len(long_paragraph)),
        ("500 chars", 500),
        ("1000 chars", 1000),
    ]


def main():
    samples = build_samples()

    print(f"{'label':22s} {'chars':>7s} {'text_tokens':>12s} {'max_new_tokens':>15s}")
    print("-" * 60)

    budgets = []
    for label, n_chars in samples:
        n_text_tokens = estimate_text_tokens(n_chars)
        budget = compute_max_new_tokens(n_text_tokens)
        budgets.append((label, budget))
        print(f"{label:22s} {n_chars:7d} {n_text_tokens:12d} {budget:15d}")

    budget_by_label = dict(budgets)

    # 1. Every budget stays within the model's valid speech-token range.
    for label, budget in budgets:
        assert 0 < budget <= MAX_SPEECH_TOKENS, f"{label}: budget {budget} out of range"

    # 2. Budget scales monotonically with input length.
    for (_, prev_budget), (_, cur_budget) in zip(budgets, budgets[1:]):
        assert cur_budget >= prev_budget, "budget must be non-decreasing"

    # 3. Short inputs no longer waste the old fixed 1000-step budget.
    assert budget_by_label["5 chars"] < 1000
    assert budget_by_label["10 chars"] < 1000

    # 4. The 181-char benchmark is no longer truncated (was capped at 1000).
    assert budget_by_label["181 chars (benchmark)"] > 1000

    # 5. Extreme input clamps to the model's hard speech-token limit.
    assert budget_by_label["1000 chars"] == MAX_SPEECH_TOKENS

    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
