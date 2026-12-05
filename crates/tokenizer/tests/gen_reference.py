"""Generates tests/fixtures/reference.json with the Hugging Face tokenizer of Qwen/Qwen4-35B-A3B.

Usage (from the repository root):
    refs/pyref/.venv/bin/python crates/tokenizer/tests/gen_reference.py [path/to/tokenizer.json]

The tokenizer.json lives in `tokenizer-compat/` of the HF repository.
"""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

# <ai-lab>/inference-opti/crates/tokenizer/tests/gen_reference.py -> <ai-lab>/refs/...
DEFAULT_TOKENIZER = Path(__file__).resolve().parents[4] / "refs/qwen4-tokenizer/tokenizer-compat/tokenizer.json"
FIXTURE = Path(__file__).parent / "fixtures" / "reference.json"

CORPUS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    " leading space and trailing space ",
    "I'm sure you've heard they'll say it's what we'd DO, isn'T it?",
    "Le cœur de l'été : où êtes-vous allés ? Ça déçoit, à bientôt !",
    "Élève, garçon, naïve, Noël, façade, ÀÉÎÕÜ.",
    "我们今天去公园散步，天气很好。",
    "日本語のテキストとカタカナ、ひらがな。",
    "한국어 텍스트도 테스트합니다.",
    "Привет, мир! Это тест.",
    "مرحبا بالعالم",
    "def add(a, b):\n    return a + b\n\n\nclass Foo:\n\tdef bar(self):\n\t\tpass\n",
    "fn main() {\n    let x: Vec<u32> = (0..10).collect();\n    println!(\"{x:?}\");\n}\n",
    "if (x != y && z >= 3) { return -1; } // comment\r\n",
    "1234567 3.14159 -42 1e10 0x1F 2024-12-05 1,000,000",
    "Emojis: 😀🎉👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️",
    "multiple   spaces    here\n\n\nand\n \n  newlines\t\ttabs",
    "    \n\n",
    "   ",
    "\n",
    "",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nBonjour, ça va ?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOui !<|im_end|><|endoftext|>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "<|fim_prefix|>def f(x):<|fim_suffix|>\n<|fim_middle|>",
    "text<|im_end|text <|im_start|> <|im_end|>",
    "combining marks: e\u0301 a\u0300 n\u0303 \u0915\u093f\u0924\u093e\u092c",
    "URLs: https://example.com/path?q=1&r=2#frag and mail@example.org",
    "Math: ∑_{i=1}^{n} x_i² ≤ √(π·e) ≈ 4.13 ±0.01 → ∞",
    "Mixed\u00a0nbsp\u2003em-space\u3000ideographic space",
    "!!!??? ... --- === *** ### @@@",
    "\u0000\u0001\u007f control bytes \u200b zero-width",
    "a" * 300,
    "=" * 120 + "\n" + "-" * 64,
]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TOKENIZER
    tokenizer = Tokenizer.from_file(str(path))
    cases = [{"text": text, "ids": tokenizer.encode(text, add_special_tokens=False).ids} for text in CORPUS]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    FIXTURE.write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {FIXTURE}")


if __name__ == "__main__":
    main()
