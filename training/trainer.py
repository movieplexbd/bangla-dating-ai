"""
Training loop — train Bengali LM from scratch.
Supports start / stop / pause / resume / checkpoint.
"""

import os
import json
import time
import threading
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Callable
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.language_model import BengaliLM
from tokenizer.bengali_tokenizer import BengaliTokenizer
from database import memory as db


# ─────────────────────────── Dataset ─────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, token_ids: List[int], seq_len: int = 256):
        self.seq_len = seq_len
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        chunk = self.data[idx: idx + self.seq_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


# ─────────────────────────── Trainer ─────────────────────────────────────────

class Trainer:
    """
    Trains BengaliLM from scratch. Thread-safe start/stop/pause.
    Broadcasts progress via a callback so Flask-SSE can stream updates.
    """

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()
        self._pause_flag = threading.Event()
        self._pause_flag.set()  # not paused initially
        self.status = 'idle'
        self.run_id: Optional[int] = None
        self.log_lines: List[str] = []
        self.loss_history: List[dict] = []
        self._callback: Optional[Callable] = None

    # ─────────────────────── Public API ──────────────────────────────────────

    def start(self, config: dict, texts: List[str], run_id: int,
              callback: Optional[Callable] = None):
        if self._thread and self._thread.is_alive():
            return {'error': 'Training is already running'}

        self._stop_flag.clear()
        self._pause_flag.set()
        self.log_lines.clear()
        self.loss_history.clear()
        self.run_id = run_id
        self._callback = callback
        self.status = 'running'

        self._thread = threading.Thread(
            target=self._run, args=(config, texts), daemon=True
        )
        self._thread.start()
        return {'status': 'started', 'run_id': run_id}

    def stop(self):
        self._stop_flag.set()
        self._pause_flag.set()
        self.status = 'stopped'
        self._log("Training stopped by user.")

    def pause(self):
        self._pause_flag.clear()
        self.status = 'paused'
        self._log("Training paused.")

    def resume(self):
        self._pause_flag.set()
        self.status = 'running'
        self._log("Training resumed.")

    def get_state(self) -> dict:
        return {
            'status': self.status,
            'run_id': self.run_id,
            'log': self.log_lines[-50:],
            'loss_history': self.loss_history[-200:],
        }

    # ─────────────────────── Training Loop ───────────────────────────────────

    def _log(self, msg: str):
        ts = time.strftime('%H:%M:%S')
        line = f"[{ts}] {msg}"
        self.log_lines.append(line)
        print(line)
        if self._callback:
            try:
                self._callback({'type': 'log', 'message': line})
            except Exception:
                pass

    def _emit(self, data: dict):
        if self._callback:
            try:
                self._callback(data)
            except Exception:
                pass

    def _run(self, config: dict, texts: List[str]):
        try:
            self._train(config, texts)
        except Exception as e:
            self._log(f"ERROR: {e}")
            self.status = 'error'
            if self.run_id:
                db.update_training_run(self.run_id, status='error')

    def _train(self, config: dict, texts: List[str]):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._log(f"Device: {device}")

        # ── Tokenizer ──
        self._log("Building tokenizer...")
        tokenizer = BengaliTokenizer()
        tokenizer.train(texts, vocab_size=config.get('vocab_size', 16000), verbose=False)

        tok_path = os.path.join('tokenizer', f"run_{self.run_id}")
        tokenizer.save(tok_path)
        self._log(f"Tokenizer vocab: {len(tokenizer)}")

        # ── Encode corpus ──
        self._log("Encoding corpus...")
        all_ids: List[int] = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            all_ids.extend(ids)
            all_ids.append(tokenizer.vocab['<EOS>'])

        self._log(f"Total tokens: {len(all_ids)}")
        if len(all_ids) < config.get('seq_len', 256) + 1:
            self._log("ERROR: Dataset too small. Add more data.")
            self.status = 'error'
            return

        # ── Dataset / Loader ──
        seq_len = config.get('seq_len', 256)
        dataset = TextDataset(all_ids, seq_len)
        loader = DataLoader(
            dataset,
            batch_size=config.get('batch_size', 8),
            shuffle=True,
            drop_last=True,
            num_workers=0,
        )

        # ── Model ──
        model_config = {
            'vocab_size': len(tokenizer),
            'd_model': config.get('d_model', 256),
            'n_heads': config.get('n_heads', 8),
            'n_layers': config.get('n_layers', 6),
            'd_ff': config.get('d_ff', 1024),
            'max_seq_len': seq_len,
            'dropout': config.get('dropout', 0.1),
        }

        resume_path = config.get('resume_checkpoint')
        if resume_path and os.path.exists(resume_path):
            self._log(f"Resuming from {resume_path}")
            model = BengaliLM.load(resume_path, device=str(device))
        else:
            model = BengaliLM(model_config).to(device)

        self._log(f"Parameters: {model.num_parameters():,}")

        # ── Optimizer & Scheduler ──
        lr = config.get('learning_rate', 3e-4)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_epochs = config.get('epochs', 10)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs * len(loader), eta_min=lr * 0.1
        )

        # ── Checkpoint dir ──
        ckpt_dir = os.path.join('checkpoints', f"run_{self.run_id}")
        os.makedirs(ckpt_dir, exist_ok=True)

        best_loss = float('inf')
        step = 0

        for epoch in range(1, total_epochs + 1):
            if self._stop_flag.is_set():
                break

            model.train()
            epoch_loss = 0.0
            n_batches = 0

            for x, y in loader:
                # Handle stop / pause
                if self._stop_flag.is_set():
                    break
                self._pause_flag.wait()

                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                n_batches += 1
                step += 1

                if step % 50 == 0:
                    avg = epoch_loss / n_batches
                    lr_now = scheduler.get_last_lr()[0]
                    msg = f"Epoch {epoch}/{total_epochs} | Step {step} | Loss {avg:.4f} | LR {lr_now:.6f}"
                    self._log(msg)
                    self.loss_history.append({'step': step, 'loss': avg, 'epoch': epoch})
                    self._emit({'type': 'progress', 'step': step, 'loss': avg, 'epoch': epoch})

                    db.update_training_run(
                        self.run_id,
                        current_epoch=epoch,
                        current_loss=avg,
                        best_loss=min(best_loss, avg)
                    )

            if n_batches == 0:
                continue

            avg_loss = epoch_loss / n_batches
            self._log(f"[Epoch {epoch}] avg loss: {avg_loss:.4f}")

            # Save checkpoint every epoch
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pt")
            model.save(ckpt_path)
            self._log(f"Checkpoint saved: {ckpt_path}")

            # Save best
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_path = os.path.join(ckpt_dir, 'best.pt')
                model.save(best_path)
                self._log(f"New best model saved (loss={best_loss:.4f})")

            db.update_training_run(
                self.run_id,
                current_epoch=epoch,
                current_loss=avg_loss,
                best_loss=best_loss,
                checkpoint_path=ckpt_dir
            )

        # ── Final model ──
        final_path = os.path.join(ckpt_dir, 'final.pt')
        model.save(final_path)

        model_id = db.save_model_record(
            name=f"Model (run {self.run_id})",
            model_path=final_path,
            tokenizer_path=tok_path,
            training_run_id=self.run_id,
            vocab_size=len(tokenizer),
            num_parameters=model.num_parameters(),
            config=model_config,
            description=f"Trained {total_epochs} epochs, best loss {best_loss:.4f}"
        )

        db.update_training_run(
            self.run_id,
            status='completed',
            ended_at=time.time(),
            current_loss=best_loss
        )

        self.status = 'completed'
        self._log(f"Training complete! Model ID: {model_id} | Best loss: {best_loss:.4f}")
        self._emit({'type': 'done', 'model_id': model_id, 'best_loss': best_loss})


# Global singleton
_trainer = Trainer()


def get_trainer() -> Trainer:
    return _trainer
