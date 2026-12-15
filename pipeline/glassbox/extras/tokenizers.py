"""Compare how different tokenizers cut the same sentences.

    python -m glassbox.extras.tokenizers --out ../traces/extras/tokenizer-compare.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

# PLACEHOLDER Twi pair: replace with a sentence checked by a Twi speaker.
PAIRS = [
    {"lang": "English", "text": "How are you? My name is Kofi. Thank you."},
    {"lang": "Twi", "text": "Wo ho te sɛn? Me din de Kofi. Medaase."},
]
# (label, Hugging Face repo). The site marks the row whose repo matches the recorded model as "used here".
HF_TOKENIZERS = [
    ("Granite 4.0 (IBM, 2025)", "ibm-granite/granite-4.0-1b"),
    ("Qwen2.5 (Alibaba, 2024)", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("GPT-2 (OpenAI, 2019)", "openai-community/gpt2"),
]


def pieces_hf(tok, text: str) -> list[dict]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    # Byte-level tokenizers can split one letter across tokens; decoding a lone piece then yields U+FFFD.
    return [{"id": i, "text": tok.decode([i]), "partial": "�" in tok.decode([i])} for i in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    rows = []
    for name, repo in HF_TOKENIZERS:
        tok = AutoTokenizer.from_pretrained(repo)
        rows.append({"tokenizer": name, "model": repo, "results": [{"lang": p["lang"], "pieces": pieces_hf(tok, p["text"])} for p in PAIRS]})
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        rows.append({"tokenizer": "GPT-4o family (o200k)", "results": [
            {"lang": p["lang"], "pieces": [{"id": i, "text": enc.decode([i]), "partial": "�" in enc.decode([i])}
                                           for i in enc.encode(p["text"])]} for p in PAIRS]})
    except Exception as e:  # network may block the encoding download
        print("tiktoken skipped:", e)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # ensure_ascii keeps U+FFFD as an escape so nothing downstream mistakes it for a corrupted file
    a.out.write_text(json.dumps({"pairs": PAIRS, "placeholder": True, "rows": rows}, ensure_ascii=True))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
