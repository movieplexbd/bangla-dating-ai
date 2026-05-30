"""
Custom Bengali Tokenizer — built from scratch on your own data.
Supports Bengali script, Banglish (Roman Bengali), and Emoji.
Uses BPE (Byte Pair Encoding) implemented in pure Python.
"""

import os
import re
import json
import collections
from typing import List, Dict, Tuple, Optional


BENGALI_RANGE = r'\u0980-\u09FF'
EMOJI_RANGE = r'\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U00002600-\U000027FF'
BANGLISH_PATTERN = r'[a-zA-Z]+'


class BengaliTokenizer:
    """
    BPE tokenizer built from scratch.
    Handles Bengali Unicode, Banglish, Emoji, punctuation, digits.
    """

    SPECIAL_TOKENS = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<BOS>': 2,
        '<EOS>': 3,
        '<SEP>': 4,
        '<MASK>': 5,
        '<USER>': 6,
        '<BOT>': 7,
    }

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: Dict[Tuple[str, str], str] = {}
        self.is_trained = False
        self._build_special_tokens()

    def _build_special_tokens(self):
        for tok, idx in self.SPECIAL_TOKENS.items():
            self.vocab[tok] = idx
            self.id_to_token[idx] = tok

    # ─────────────────────────── Pre-tokenizer ──────────────────────────────

    def _pre_tokenize(self, text: str) -> List[str]:
        """Split text into words before BPE. Bengali-aware."""
        text = text.strip()
        pattern = (
            r'['
            + BENGALI_RANGE
            + r']+|'
            + BANGLISH_PATTERN
            + r'|\d+|[' + EMOJI_RANGE + r']|[^\w\s]|\s+'
        )
        tokens = re.findall(pattern, text, re.UNICODE)
        return [t for t in tokens if t.strip() or t == ' ']

    def _word_to_chars(self, word: str) -> List[str]:
        """Convert a word to its char sequence (BPE base units)."""
        return list(word) + ['</w>']

    # ─────────────────────────── BPE Training ───────────────────────────────

    def _get_vocab_from_corpus(self, texts: List[str]) -> Dict[str, int]:
        vocab: Dict[str, int] = collections.defaultdict(int)
        for text in texts:
            words = self._pre_tokenize(text)
            for word in words:
                word = word.strip()
                if not word:
                    continue
                chars = ' '.join(self._word_to_chars(word))
                vocab[chars] += 1
        return dict(vocab)

    def _get_stats(self, vocab: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        pairs: Dict[Tuple[str, str], int] = collections.defaultdict(int)
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return dict(pairs)

    def _merge_vocab(self, pair: Tuple[str, str], vocab: Dict[str, int]) -> Dict[str, int]:
        new_vocab: Dict[str, int] = {}
        bigram = re.escape(' '.join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        replacement = ''.join(pair)
        for word, freq in vocab.items():
            new_word = pattern.sub(replacement, word)
            new_vocab[new_word] = freq
        return new_vocab

    def train(self, texts: List[str], vocab_size: int = 16000,
              min_frequency: int = 2, verbose: bool = True):
        """Train BPE tokenizer on a list of text strings."""
        if verbose:
            print(f"[Tokenizer] Training on {len(texts)} texts | target vocab: {vocab_size}")

        bpe_vocab = self._get_vocab_from_corpus(texts)

        # Collect base chars
        char_freq: Dict[str, int] = collections.defaultdict(int)
        for word, freq in bpe_vocab.items():
            for ch in word.split():
                char_freq[ch] += freq

        # Filter low-freq chars
        for ch, freq in char_freq.items():
            if freq >= min_frequency and ch not in self.vocab:
                idx = len(self.vocab)
                self.vocab[ch] = idx
                self.id_to_token[idx] = ch

        target_merges = vocab_size - len(self.vocab)
        if verbose:
            print(f"[Tokenizer] Base vocab size: {len(self.vocab)} | merges to learn: {target_merges}")

        for i in range(target_merges):
            pairs = self._get_stats(bpe_vocab)
            if not pairs:
                break

            best = max(pairs, key=lambda p: pairs[p])
            if pairs[best] < min_frequency:
                break

            merged = ''.join(best)
            self.merges[best] = merged

            if merged not in self.vocab:
                idx = len(self.vocab)
                self.vocab[merged] = idx
                self.id_to_token[idx] = merged

            bpe_vocab = self._merge_vocab(best, bpe_vocab)

            if verbose and (i + 1) % 1000 == 0:
                print(f"[Tokenizer] Merge {i + 1}/{target_merges} | vocab: {len(self.vocab)}")

        self.is_trained = True
        if verbose:
            print(f"[Tokenizer] Training complete | final vocab: {len(self.vocab)}")

    # ─────────────────────────── Encoding / Decoding ────────────────────────

    def _apply_bpe(self, word: str) -> List[str]:
        symbols = self._word_to_chars(word)
        if len(symbols) == 1:
            return symbols

        pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
        while True:
            # Find the highest priority merge
            candidates = [p for p in pairs if p in self.merges]
            if not candidates:
                break
            best = min(candidates, key=lambda p: list(self.merges.keys()).index(p))
            merged = self.merges[best]
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) == 1:
                break
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]

        return symbols

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        tokens = []
        if add_special_tokens:
            tokens.append(self.vocab['<BOS>'])

        words = self._pre_tokenize(text)
        for word in words:
            if not word.strip():
                continue
            bpe_tokens = self._apply_bpe(word.strip())
            for tok in bpe_tokens:
                tokens.append(self.vocab.get(tok, self.vocab['<UNK>']))

        if add_special_tokens:
            tokens.append(self.vocab['<EOS>'])

        return tokens

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        special_ids = set(self.SPECIAL_TOKENS.values()) if skip_special_tokens else set()
        tokens = []
        for i in ids:
            if i in special_ids:
                continue
            tok = self.id_to_token.get(i, '<UNK>')
            tokens.append(tok)

        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        return text.strip()

    def __len__(self):
        return len(self.vocab)

    # ─────────────────────────── Save / Load ────────────────────────────────

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        vocab_path = os.path.join(path, 'vocab.json')
        merges_path = os.path.join(path, 'merges.json')
        config_path = os.path.join(path, 'tokenizer_config.json')

        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

        serialized_merges = {f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()}
        with open(merges_path, 'w', encoding='utf-8') as f:
            json.dump(serialized_merges, f, ensure_ascii=False, indent=2)

        config = {
            'vocab_size': len(self.vocab),
            'special_tokens': self.SPECIAL_TOKENS,
            'is_trained': self.is_trained,
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        print(f"[Tokenizer] Saved to {path} (vocab: {len(self.vocab)})")

    @classmethod
    def load(cls, path: str) -> 'BengaliTokenizer':
        tok = cls()
        vocab_path = os.path.join(path, 'vocab.json')
        merges_path = os.path.join(path, 'merges.json')

        with open(vocab_path, 'r', encoding='utf-8') as f:
            tok.vocab = json.load(f)
        tok.id_to_token = {int(v): k for k, v in tok.vocab.items()}

        with open(merges_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        tok.merges = {tuple(k.split('|||')): v for k, v in raw.items()}

        tok.is_trained = True
        print(f"[Tokenizer] Loaded from {path} (vocab: {len(tok.vocab)})")
        return tok

    def stats(self) -> dict:
        bengali_count = sum(1 for t in self.vocab if re.search(f'[{BENGALI_RANGE}]', t))
        return {
            'vocab_size': len(self.vocab),
            'merge_rules': len(self.merges),
            'special_tokens': len(self.SPECIAL_TOKENS),
            'bengali_tokens': bengali_count,
            'is_trained': self.is_trained,
        }
