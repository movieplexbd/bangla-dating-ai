"""
Inference — load trained model + tokenizer, generate responses.
"""

import os
import sys
import torch
from typing import Optional, List, Generator

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.language_model import BengaliLM
from tokenizer.bengali_tokenizer import BengaliTokenizer
from database import memory as db


class BengaliGenerator:
    def __init__(self):
        self.model: Optional[BengaliLM] = None
        self.tokenizer: Optional[BengaliTokenizer] = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_info: Optional[dict] = None

    def load_model(self, model_path: str, tokenizer_path: str) -> bool:
        try:
            self.model = BengaliLM.load(model_path, device=str(self.device))
            self.model.to(self.device)
            self.model.eval()
            self.tokenizer = BengaliTokenizer.load(tokenizer_path)
            print(f"[Generator] Model loaded from {model_path}")
            print(f"[Generator] Tokenizer vocab: {len(self.tokenizer)}")
            return True
        except Exception as e:
            print(f"[Generator] Load error: {e}")
            return False

    def load_active_model(self) -> bool:
        record = db.get_active_model()
        if not record:
            return False
        self.model_info = record
        return self.load_model(record['model_path'], record['tokenizer_path'])

    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def generate(self, prompt: str, max_new_tokens: int = 100,
                 temperature: float = 0.8, top_k: int = 50,
                 top_p: float = 0.9, context: List[dict] = None) -> str:
        if not self.is_ready():
            return "কোনো মডেল লোড নেই। প্রথমে একটি মডেল ট্রেন করুন অথবা লোড করুন।"

        # Build context prompt
        full_prompt = self._build_prompt(prompt, context or [])

        try:
            ids = self.tokenizer.encode(full_prompt, add_special_tokens=True)
            idx = torch.tensor([ids], dtype=torch.long, device=self.device)

            with torch.no_grad():
                out = self.model.generate(
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

            new_ids = out[0, len(ids):].tolist()
            response = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            return response.strip() or "..."

        except Exception as e:
            return f"উত্তর তৈরিতে সমস্যা: {str(e)}"

    def _build_prompt(self, user_input: str, context: List[dict]) -> str:
        parts = []
        for msg in context[-6:]:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if role == 'user':
                parts.append(f"ব্যবহারকারী: {content}")
            elif role == 'assistant':
                parts.append(f"সহায়ক: {content}")
        parts.append(f"ব্যবহারকারী: {user_input}")
        parts.append("সহায়ক:")
        return '\n'.join(parts)

    def get_info(self) -> dict:
        if not self.is_ready():
            return {'status': 'no_model'}
        return {
            'status': 'ready',
            'device': str(self.device),
            'vocab_size': len(self.tokenizer),
            'parameters': self.model.num_parameters(),
            'model_info': self.model_info,
        }


# Global singleton
_generator = BengaliGenerator()


def get_generator() -> BengaliGenerator:
    return _generator
