"""
Shared helpers — file size, safe paths, JSON utils.
"""

import os
import re
import uuid
import time


def human_size(n: int) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_number(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


def safe_filename(name: str) -> str:
    name = re.sub(r'[^\w\-.]', '_', name)
    return name[:64]


def new_session_id() -> str:
    return str(uuid.uuid4())


def now_ts() -> float:
    return time.time()


def allowed_file(filename: str, allowed: set = None) -> bool:
    if allowed is None:
        allowed = {'txt', 'json'}
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    return ext in allowed


def validate_config(config: dict) -> list:
    errors = []
    required = ['epochs', 'batch_size', 'd_model', 'n_heads', 'n_layers']
    for key in required:
        if key not in config:
            errors.append(f"Missing field: {key}")

    if config.get('n_heads', 1) > 0 and config.get('d_model', 0) % config.get('n_heads', 1) != 0:
        errors.append("d_model must be divisible by n_heads")

    if config.get('epochs', 0) < 1:
        errors.append("epochs must be >= 1")

    if config.get('batch_size', 0) < 1:
        errors.append("batch_size must be >= 1")

    return errors
