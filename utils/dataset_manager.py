"""
Dataset Manager — upload, parse, clean, deduplicate TXT/JSON datasets.
"""

import os
import re
import json
import hashlib
import chardet
from typing import List, Dict, Tuple


UPLOAD_DIR = os.environ.get('UPLOAD_DIR', 'data/uploads')


def ensure_dirs():
    os.makedirs(UPLOAD_DIR, exist_ok=True)


def detect_encoding(raw: bytes) -> str:
    result = chardet.detect(raw)
    return result.get('encoding') or 'utf-8'


def load_txt(file_path: str) -> List[str]:
    with open(file_path, 'rb') as f:
        raw = f.read()
    enc = detect_encoding(raw)
    text = raw.decode(enc, errors='replace')
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines


def load_json(file_path: str) -> List[str]:
    with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
        data = json.load(f)

    texts: List[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                texts.append(item.strip())
            elif isinstance(item, dict):
                for key in ('text', 'content', 'sentence', 'input', 'output',
                            'question', 'answer', 'body', 'message'):
                    if key in item and isinstance(item[key], str):
                        texts.append(item[key].strip())
    elif isinstance(data, dict):
        for key in ('texts', 'data', 'sentences', 'samples'):
            if key in data and isinstance(data[key], list):
                for item in data[key]:
                    if isinstance(item, str):
                        texts.append(item.strip())
    return [t for t in texts if t]


def load_dataset(file_path: str, file_type: str) -> List[str]:
    if file_type == 'txt':
        return load_txt(file_path)
    elif file_type == 'json':
        return load_json(file_path)
    raise ValueError(f"Unsupported file type: {file_type}")


def deduplicate(lines: List[str]) -> Tuple[List[str], int]:
    seen = set()
    unique = []
    for line in lines:
        h = hashlib.md5(line.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(line)
    return unique, len(lines) - len(unique)


def clean_text(text: str) -> str:
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


def clean_dataset(lines: List[str], min_len: int = 5, max_len: int = 2000) -> Tuple[List[str], int]:
    cleaned = []
    removed = 0
    for line in lines:
        c = clean_text(line)
        if min_len <= len(c) <= max_len:
            cleaned.append(c)
        else:
            removed += 1
    return cleaned, removed


def compute_stats(lines: List[str]) -> Dict:
    if not lines:
        return {'total_lines': 0, 'total_chars': 0, 'avg_length': 0,
                'bengali_ratio': 0, 'banglish_ratio': 0}

    total_chars = sum(len(l) for l in lines)
    bengali = sum(1 for l in lines if re.search(r'[\u0980-\u09FF]', l))
    banglish = sum(1 for l in lines if re.match(r'^[a-zA-Z\s]+$', l))

    return {
        'total_lines': len(lines),
        'total_chars': total_chars,
        'avg_length': round(total_chars / len(lines), 1),
        'bengali_lines': bengali,
        'bangla_ratio': round(bengali / len(lines) * 100, 1),
        'banglish_lines': banglish,
        'banglish_ratio': round(banglish / len(lines) * 100, 1),
        'min_length': min(len(l) for l in lines),
        'max_length': max(len(l) for l in lines),
    }


def process_uploaded_file(file_path: str, file_type: str,
                           deduplicate_flag: bool = True,
                           clean_flag: bool = True) -> Dict:
    lines = load_dataset(file_path, file_type)
    original_count = len(lines)

    duplicates_removed = 0
    if deduplicate_flag:
        lines, duplicates_removed = deduplicate(lines)

    cleaned_removed = 0
    if clean_flag:
        lines, cleaned_removed = clean_dataset(lines)

    stats = compute_stats(lines)
    stats['original_count'] = original_count
    stats['duplicates_removed'] = duplicates_removed
    stats['cleaned_removed'] = cleaned_removed
    stats['final_count'] = len(lines)

    # Save processed version
    base = os.path.splitext(os.path.basename(file_path))[0]
    processed_path = os.path.join(UPLOAD_DIR, f"{base}_processed.txt")
    with open(processed_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return {
        'processed_path': processed_path,
        'lines': lines,
        'stats': stats,
    }
