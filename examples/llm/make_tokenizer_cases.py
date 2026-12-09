"""Record llama.cpp's tokenization of the test texts (the reference for the bench's --tokenize-test).

    python examples/llm/make_tokenizer_cases.py --llama=PATH/llama-tokenize.exe --model=PATH.gguf --out=FILE.json

Run it again only when the test texts change or for a new model.
"""
import argparse
import json
import os
import subprocess
import tempfile

TEXTS = [
    "Hello world",
    "Hello, world! It's a test.",
    "I'm here, you're there, they've gone, we'll see, he'd know. DON'T SHOUT",
    "Numbers: 0 7 42 1234567 3.14159 -12 1e10 0x1F",
    "Prices: 1,250,000 cr, 99.9% off, $5.00",
    "   leading spaces and trailing spaces   ",
    "tabs\tand\t\tmore tabs",
    "line one\nline two\n\nline four\n",
    "windows\r\nline endings\r\n",
    "multiple   spaces   between    words",
    "punctuation!!! ??? ... --- *** ((brackets)) [x] {y}",
    "email@example.com https://example.com/path?q=1&b=2",
    "snake_case camelCase PascalCase kebab-case SCREAMING_CASE",
    "def f(x):\n    return x * 2  # comment\n",
    "if (a <= b && c != d) { x += 1; }",
    "Ünïcödé àccents: café, naïve, Zürich, São Paulo",
    "Русский текст и цифры 123",
    "中文测试：你好，世界！",
    "日本語のテキスト、カタカナとひらがな。",
    "한국어 텍스트입니다.",
    "Emoji: 🚀🌌✨ 👍🏽 ❤️",
    "Mixed: abc123def 456ghi 7j8k9",
    "<|im_start|>system\nYou are a pilot.<|im_end|>\n<|im_start|>user\nWhere is the station?<|im_end|>\n<|im_start|>assistant\n",
    "<think>\n\n</think>\n\nThe station is 3 jumps away.",
    "Not special: <|im_start without closing, < | > <b>bold</b>",
    "Zhondakuux III - Chajei Holdings Treasury",
    "Warp to the Todaes Directorate Guard at 14 km, then dock.",
    "'s 'S 'll 'LL 're 'Re 've 'm 'd 'x",
    "a",
    " ",
    "\n",
    "\n\n\n",
    "  \n  \n  x",
    "end with space ",
    "quote \"double\" and 'single' marks",
    "Ellipsis… em—dash – en dash «guillemets» „low quotes“",
    "Math: ∑ ∫ √2 ≈ 1.414, π > 3, x² + y² = r²",
    "Zero width​joiner and nbsp here",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", required=True, help="llama-tokenize executable")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "text.txt")
        for text in TEXTS:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            out = subprocess.run([args.llama, "-m", args.model, "-f", path, "--ids", "--log-disable"],
                                 capture_output=True, text=True, check=True).stdout
            line = [l for l in out.splitlines() if l.startswith("[")][-1]
            cases.append({"text": text, "ids": json.loads(line)})
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
