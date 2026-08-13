"""Calibrate the text-token vs speech-token ratio for Chinese TTS.

Loads only the tokenizer (not the full model) to measure how many text tokens
are produced per Chinese character, so we can size max_new_tokens correctly.
"""

import glob
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Route pkuseg model cache to a project-local, writable directory
os.environ["PKUSEG_HOME"] = str(PROJECT_ROOT / ".pkuseg")

from chatterbox.models.tokenizers import MTLTokenizer


def find_vocab() -> str:
    pattern = str(
        Path.home()
        / ".cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/*/grapheme_mtl_merged_expanded_v1.json"
    )
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("tokenizer vocab file not found in HF cache")
    return files[0]


def main():
    vocab = find_vocab()
    tok = MTLTokenizer(vocab)

    samples = {
        "5 chars": "你好世界啊",
        "10 chars": "今天天气真不错啊",
        "30 chars": "人工智能技术正在改变世界，让生活更加便捷美好",
        "60 chars": "从智能语音助手到自动驾驶汽车，从医疗诊断到金融分析，AI的应用已经渗透到社会生活的方方面面",
        "181 chars": (
            "人工智能技术的快速发展正在深刻改变着我们的生活方式。"
            "从智能语音助手到自动驾驶汽车，从医疗诊断到金融分析，"
            "AI的应用已经渗透到社会生活的方方面面。"
            "深度学习、自然语言处理、计算机视觉等前沿技术，"
            "正在不断突破人类认知的边界。"
            "与此同时，我们也需要关注AI伦理问题，"
            "确保技术发展始终服务于人类的福祉。"
            "未来，人机协作将成为新的常态，"
            "让我们共同期待这个充满无限可能的智能时代。"
        ),
    }

    print(f"{'label':12s} {'chars':>6s} {'text_tokens':>12s} {'ratio':>8s}")
    print("-" * 44)
    for label, text in samples.items():
        n_chars = len(text)
        t = tok.text_to_tokens(text, language_id="zh")
        n_tokens = t.shape[-1]
        ratio = n_tokens / n_chars
        print(f"{label:12s} {n_chars:6d} {n_tokens:12d} {ratio:8.2f}")


if __name__ == "__main__":
    main()
