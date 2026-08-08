"""Chinese TTS test script using Chatterbox Multilingual V3 model."""

import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS


def main():
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load multilingual V3 model (will download weights on first run)
    print("Loading Chatterbox Multilingual V3 model...")
    model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")

    # Chinese text to synthesize
    text = "你好世界"
    print(f"Synthesizing: {text}")

    wav = model.generate(text, language_id="zh")
    output_path = "output_zh_test.wav"
    ta.save(output_path, wav, model.sr)
    print(f"Audio saved to: {output_path}")


if __name__ == "__main__":
    main()
