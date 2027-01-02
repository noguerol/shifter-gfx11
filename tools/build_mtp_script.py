#!/usr/bin/env python3
"""Build a corpus-free ENGINE_MTP_VOCAB_FILE shortlist.

Usage:
  python3 tools/build_mtp_script.py --tokenizer tokenizer.json --out mtp.txt \\
      --characters 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ' --prefix 8192

The output is one token id per line. Priority is id 71093 (when present), then
base-vocabulary ids below --prefix, then other base ids whose individual
decoded token contains any requested character, in ascending id order. Added
and known engine special ids are excluded. The tokenizer vocabulary must be
available locally; no corpus or private data is used. This is only a shortlist:
the engine fills remaining capacity in its normal order. Restricting the tail
to tokens containing these literal characters loses coverage for other scripts,
punctuation, and useful multi-character tokens without those characters.
"""

import argparse
from pathlib import Path

DEFAULT_ORDER_FIRST = 71093
SPECIAL = range(248044, 248100)


def build_ids(tokenizer, characters, prefix):
    """Return the ordered shortlist using base vocabulary ids, not assumed ranges."""
    vocab = tokenizer.get_vocab(with_added_tokens=False)
    ids = set(vocab.values())
    matching = set()
    for token_id in ids:
        if token_id in SPECIAL:
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if '\ufffd' not in text and any(char in text for char in characters):
            matching.add(token_id)
    if not matching:
        return []

    ordered = []
    seen = set()

    def add(token_id):
        if token_id in ids and token_id not in SPECIAL and token_id not in seen:
            seen.add(token_id)
            ordered.append(token_id)

    add(DEFAULT_ORDER_FIRST)
    for token_id in sorted(ids):
        if token_id < prefix:
            add(token_id)

    for token_id in sorted(matching):
        add(token_id)
    return ordered


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tokenizer', required=True, help='local tokenizer.json')
    parser.add_argument('--out', required=True, help='new output id-list path')
    parser.add_argument('--characters', required=True, help='literal characters to match in decoded tokens')
    parser.add_argument('--prefix', type=int, default=8192, help='include all existing ids below this value (default: 8192)')
    args = parser.parse_args(argv)
    if not args.characters:
        parser.error('--characters must not be empty')
    if args.prefix < 0:
        parser.error('--prefix must be non-negative')

    # Keep tokenizers optional for help, argument validation, and importing tests.
    from tokenizers import Tokenizer

    tokenizer_path = Path(args.tokenizer).resolve()
    output_path = Path(args.out).resolve()
    if tokenizer_path == output_path:
        parser.error('--out must not overwrite --tokenizer')

    tokenizer = Tokenizer.from_file(args.tokenizer)
    ids = build_ids(tokenizer, args.characters, args.prefix)
    if not ids:
        parser.error('no matching token ids')
    with open(args.out, 'x', encoding='utf-8') as output:
        output.writelines(f'{token_id}\n' for token_id in ids)


if __name__ == '__main__':
    main()
