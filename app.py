"""
Bangla AI — Main Flask Application
Bengali-first LLM trained from scratch using PyTorch.
"""

import os
import sys
import time
import json
import datetime
import platform
import torch

from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, redirect)
from flask_cors import CORS
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.dirname(__file__))

from database import memory as db
from utils.dataset_manager import process_uploaded_file, UPLOAD_DIR
from utils.helpers import allowed_file, safe_filename, human_size, validate_config
from training.trainer import get_trainer
from inference.generator import get_generator
from tokenizer.bengali_tokenizer import BengaliTokenizer

# ─────────────────────────── App setup ───────────────────────────────────────

app = Flask(
    __name__,
    template_folder='webui/templates',
    static_folder='webui/static',
)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB
app.secret_key = os.environ.get('SECRET_KEY', 'bangla-ai-secret-2024')
CORS(app)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('logs', exist_ok=True)
os.makedirs('tokenizer', exist_ok=True)
os.makedirs('models', exist_ok=True)

db.init_db()

trainer = get_trainer()
generator = get_generator()

# Auto-load active model on start
try:
    if generator.load_active_model():
        print("[App] Active model loaded successfully.")
except Exception as e:
    print(f"[App] No active model to load: {e}")


# ─────────────────────────── Template filters ────────────────────────────────

@app.template_filter('datetimeformat')
def datetimeformat(ts):
    try:
        return datetime.datetime.fromtimestamp(int(ts)).strftime('%d/%m/%y %H:%M')
    except Exception:
        return '—'


@app.template_filter('filesizeformat')
def filesizeformat(size):
    return human_size(int(size or 0))


# ─────────────────────────── Page routes ─────────────────────────────────────

@app.route('/')
def dashboard():
    conn = db.get_connection()
    stats = {
        'datasets': conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
        'models': conn.execute("SELECT COUNT(*) FROM models").fetchone()[0],
        'training_runs': conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0],
        'conversations': conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
    }
    conn.close()
    recent_runs = db.list_training_runs()[:5]
    active_model = db.get_active_model()
    return render_template('dashboard.html', page='dashboard', stats=stats,
                           recent_runs=recent_runs, active_model=active_model)


@app.route('/chat')
def chat():
    return render_template('chat_full.html', page='chat')


@app.route('/dataset')
def dataset_page():
    datasets = db.list_datasets()
    return render_template('dataset.html', page='dataset', datasets=datasets)


@app.route('/training')
def training_page():
    datasets = db.list_datasets()
    runs = db.list_training_runs()
    return render_template('training.html', page='training', datasets=datasets, runs=runs)


@app.route('/models')
def models_page():
    models = db.list_models()
    return render_template('models.html', page='models', models=models)


@app.route('/inference')
def inference_page():
    return render_template('inference.html', page='inference')


@app.route('/tokenizer')
def tokenizer_page():
    datasets = db.list_datasets()
    tokenizer_info = None
    default_tok = 'tokenizer/default'
    if os.path.exists(os.path.join(default_tok, 'vocab.json')):
        tok = BengaliTokenizer.load(default_tok)
        tokenizer_info = tok.stats()
    return render_template('tokenizer.html', page='tokenizer',
                           datasets=datasets, tokenizer_info=tokenizer_info)


@app.route('/admin')
def admin_page():
    sys_info = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
        'device': 'GPU (CUDA)' if torch.cuda.is_available() else 'CPU',
    }
    conn = db.get_connection()
    sys_info.update({
        'datasets': conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
        'models': conn.execute("SELECT COUNT(*) FROM models").fetchone()[0],
        'training_runs': conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0],
        'conversations': conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
    })
    conn.close()

    fs_info = []
    for d in ['data/uploads', 'checkpoints', 'tokenizer', 'logs']:
        if os.path.exists(d):
            files = [f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
            total = sum(os.path.getsize(os.path.join(d, f)) for f in files)
            fs_info.append({'path': d, 'files': len(files), 'size': human_size(total)})
        else:
            fs_info.append({'path': d, 'files': 0, 'size': '0 B'})

    return render_template('admin.html', page='admin', sys_info=sys_info, fs_info=fs_info)


# ─────────────────────────── API: Dataset ────────────────────────────────────

@app.route('/api/dataset/upload', methods=['POST'])
def api_dataset_upload():
    if 'file' not in request.files:
        return jsonify({'error': 'ফাইল পাওয়া যায়নি'}), 400
    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'ফাইল নির্বাচন করুন'}), 400

    name = request.form.get('name', 'Dataset').strip() or 'Dataset'
    file_type = request.form.get('file_type', 'txt').lower()
    deduplicate = request.form.get('deduplicate', '1') == '1'
    clean = request.form.get('clean', '1') == '1'

    if not allowed_file(file.filename):
        return jsonify({'error': 'শুধুমাত্র TXT এবং JSON সাপোর্টেড'}), 400

    fname = safe_filename(secure_filename(file.filename))
    fpath = os.path.join(UPLOAD_DIR, f"{int(time.time())}_{fname}")
    file.save(fpath)

    try:
        result = process_uploaded_file(fpath, file_type, deduplicate, clean)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    size = os.path.getsize(fpath)
    ds_id = db.save_dataset_record(
        name=name,
        file_path=result['processed_path'],
        file_type=file_type,
        size_bytes=size,
        line_count=result['stats']['final_count'],
        stats=result['stats'],
    )

    return jsonify({'success': True, 'id': ds_id, 'stats': result['stats']})


@app.route('/api/dataset/delete', methods=['POST'])
def api_dataset_delete():
    ds_id = request.json.get('id')
    if not ds_id:
        return jsonify({'error': 'ID প্রয়োজন'}), 400
    db.delete_dataset(int(ds_id))
    return jsonify({'success': True})


@app.route('/api/datasets')
def api_list_datasets():
    return jsonify({'datasets': db.list_datasets()})


# ─────────────────────────── API: Training ───────────────────────────────────

@app.route('/api/training/start', methods=['POST'])
def api_training_start():
    data = request.json or {}
    errors = validate_config(data)
    if errors:
        return jsonify({'error': '; '.join(errors)}), 400

    dataset_id = data.get('dataset_id')
    if not dataset_id:
        return jsonify({'error': 'ডেটাসেট বেছে নিন'}), 400

    datasets = db.list_datasets()
    ds = next((d for d in datasets if d['id'] == int(dataset_id)), None)
    if not ds:
        return jsonify({'error': 'ডেটাসেট পাওয়া যায়নি'}), 404

    # Load lines
    try:
        with open(ds['file_path'], 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]
    except Exception as e:
        return jsonify({'error': f'ডেটাসেট পড়া যায়নি: {e}'}), 500

    run_name = data.get('run_name', f'Run {int(time.time())}')
    total_epochs = int(data.get('epochs', 10))

    run_id = db.create_training_run(
        run_name=run_name,
        model_config=data,
        dataset_id=int(dataset_id),
        total_epochs=total_epochs,
    )

    result = trainer.start(config=data, texts=lines, run_id=run_id)
    return jsonify(result)


@app.route('/api/training/stop', methods=['POST'])
def api_training_stop():
    trainer.stop()
    return jsonify({'status': 'stopped'})


@app.route('/api/training/pause', methods=['POST'])
def api_training_pause():
    trainer.pause()
    return jsonify({'status': 'paused'})


@app.route('/api/training/resume', methods=['POST'])
def api_training_resume():
    trainer.resume()
    return jsonify({'status': 'running'})


@app.route('/api/training/state')
def api_training_state():
    return jsonify(trainer.get_state())


@app.route('/api/training/runs')
def api_training_runs():
    return jsonify({'runs': db.list_training_runs()})


# ─────────────────────────── API: Chat ───────────────────────────────────────

@app.route('/api/conversation/get-or-create', methods=['POST'])
def api_get_or_create_conversation():
    session_id = request.json.get('session_id', 'default')
    conv_id = db.get_or_create_conversation(session_id)
    return jsonify({'conversation_id': conv_id})


@app.route('/api/conversation/new', methods=['POST'])
def api_new_conversation():
    session_id = request.json.get('session_id', 'default')
    conv_id = db.create_conversation(session_id)
    return jsonify({'conversation_id': conv_id})


@app.route('/api/conversations')
def api_list_conversations():
    session_id = request.args.get('session_id', 'default')
    convs = db.list_conversations(session_id)
    return jsonify({'conversations': convs})


@app.route('/api/messages')
def api_get_messages():
    conv_id = request.args.get('conversation_id')
    if not conv_id:
        return jsonify({'messages': []})
    msgs = db.get_conversation_history(int(conv_id), limit=50)
    return jsonify({'messages': msgs})


@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.json or {}
    message = data.get('message', '').strip()
    session_id = data.get('session_id', 'default')
    conv_id = data.get('conversation_id')

    if not message:
        return jsonify({'error': 'বার্তা লিখুন'}), 400
    if len(message) > 2000:
        return jsonify({'error': 'বার্তা অনেক বড়'}), 400

    if not conv_id:
        conv_id = db.get_or_create_conversation(session_id)
    else:
        conv_id = int(conv_id)

    # Save user message
    db.add_message(conv_id, 'user', message)

    # Get context
    history = db.get_conversation_history(conv_id, limit=10)

    # Generate reply
    reply = generator.generate(
        prompt=message,
        max_new_tokens=150,
        temperature=0.85,
        top_k=50,
        top_p=0.9,
        context=history[:-1],
    )

    # Save reply
    db.add_message(conv_id, 'assistant', reply)

    # Auto-update conversation title
    conn = db.get_connection()
    title_row = conn.execute(
        "SELECT title FROM conversations WHERE id=?", (conv_id,)
    ).fetchone()
    if title_row and title_row['title'] == 'নতুন কথোপকথন':
        new_title = message[:40] + ('...' if len(message) > 40 else '')
        conn.execute("UPDATE conversations SET title=? WHERE id=?", (new_title, conv_id))
        conn.commit()
    conn.close()

    return jsonify({'reply': reply, 'conversation_id': conv_id})


# ─────────────────────────── API: Generate ───────────────────────────────────

@app.route('/api/generate', methods=['POST'])
def api_generate():
    data = request.json or {}
    prompt = data.get('prompt', '').strip()
    if not prompt:
        return jsonify({'error': 'প্রম্পট লিখুন'}), 400

    text = generator.generate(
        prompt=prompt,
        max_new_tokens=int(data.get('max_new_tokens', 100)),
        temperature=float(data.get('temperature', 0.8)),
        top_k=int(data.get('top_k', 50)),
        top_p=float(data.get('top_p', 0.9)),
    )
    return jsonify({'text': text, 'tokens': len(text.split())})


# ─────────────────────────── API: Models ─────────────────────────────────────

@app.route('/api/models')
def api_list_models():
    return jsonify({'models': db.list_models()})


@app.route('/api/model/activate', methods=['POST'])
def api_model_activate():
    model_id = request.json.get('id')
    if not model_id:
        return jsonify({'error': 'ID প্রয়োজন'}), 400
    db.set_active_model(int(model_id))
    # Reload generator
    try:
        generator.load_active_model()
    except Exception as e:
        return jsonify({'success': True, 'warning': str(e)})
    return jsonify({'success': True})


@app.route('/api/model/delete', methods=['POST'])
def api_model_delete():
    model_id = request.json.get('id')
    if not model_id:
        return jsonify({'error': 'ID প্রয়োজন'}), 400
    db.delete_model_record(int(model_id))
    return jsonify({'success': True})


@app.route('/api/model/info')
def api_model_info():
    return jsonify(generator.get_info())


@app.route('/api/model/load-file', methods=['POST'])
def api_model_load_file():
    data = request.json or {}
    model_path = data.get('model_path', '').strip()
    tokenizer_path = data.get('tokenizer_path', '').strip()
    name = data.get('name', 'Imported Model').strip()

    if not model_path or not tokenizer_path:
        return jsonify({'error': 'পাথ প্রয়োজন'}), 400
    if not os.path.exists(model_path):
        return jsonify({'error': f'ফাইল পাওয়া যায়নি: {model_path}'}), 404
    if not os.path.exists(tokenizer_path):
        return jsonify({'error': f'টোকেনাইজার পাওয়া যায়নি: {tokenizer_path}'}), 404

    try:
        ok = generator.load_model(model_path, tokenizer_path)
        if not ok:
            return jsonify({'error': 'মডেল লোড হয়নি'}), 500
        from models.language_model import BengaliLM
        ckpt = torch.load(model_path, map_location='cpu')
        config = ckpt.get('config', {})
        tok = BengaliTokenizer.load(tokenizer_path)
        m = BengaliLM(config)
        model_id = db.save_model_record(
            name=name, model_path=model_path, tokenizer_path=tokenizer_path,
            training_run_id=None, vocab_size=len(tok),
            num_parameters=m.num_parameters(), config=config
        )
        db.set_active_model(model_id)
        return jsonify({'success': True, 'model_id': model_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────── API: Tokenizer ──────────────────────────────────

@app.route('/api/tokenizer/build', methods=['POST'])
def api_tokenizer_build():
    data = request.json or {}
    dataset_id = data.get('dataset_id')
    vocab_size = int(data.get('vocab_size', 16000))
    min_frequency = int(data.get('min_frequency', 2))
    save_path = data.get('save_path', 'tokenizer/custom').strip()

    if not dataset_id:
        return jsonify({'error': 'ডেটাসেট বেছে নিন'}), 400

    datasets = db.list_datasets()
    ds = next((d for d in datasets if d['id'] == int(dataset_id)), None)
    if not ds:
        return jsonify({'error': 'ডেটাসেট পাওয়া যায়নি'}), 404

    try:
        with open(ds['file_path'], 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]

        tok = BengaliTokenizer()
        tok.train(lines, vocab_size=vocab_size, min_frequency=min_frequency, verbose=False)
        tok.save(save_path)
        return jsonify({'success': True, 'vocab_size': len(tok), 'path': save_path})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/tokenizer/encode', methods=['POST'])
def api_tokenizer_encode():
    data = request.json or {}
    path = data.get('path', '').strip()
    text = data.get('text', '').strip()

    if not path or not os.path.exists(path):
        return jsonify({'error': f'টোকেনাইজার পাওয়া যায়নি: {path}'}), 404
    try:
        tok = BengaliTokenizer.load(path)
        ids = tok.encode(text)
        return jsonify({'ids': ids, 'count': len(ids)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/tokenizer/decode', methods=['POST'])
def api_tokenizer_decode():
    data = request.json or {}
    path = data.get('path', '').strip()
    ids = data.get('ids', [])

    if not path or not os.path.exists(path):
        return jsonify({'error': f'টোকেনাইজার পাওয়া যায়নি: {path}'}), 404
    try:
        tok = BengaliTokenizer.load(path)
        text = tok.decode(ids)
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────── API: Admin ──────────────────────────────────────

@app.route('/api/admin/clear-logs', methods=['POST'])
def api_clear_logs():
    for f in os.listdir('logs'):
        fpath = os.path.join('logs', f)
        if os.path.isfile(fpath):
            os.remove(fpath)
    return jsonify({'success': True})


@app.route('/api/admin/clear-conversations', methods=['POST'])
def api_clear_conversations():
    conn = db.get_connection()
    conn.execute("DELETE FROM messages")
    conn.execute("DELETE FROM conversations")
    conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/api/admin/reset-db', methods=['POST'])
def api_reset_db():
    db_path = db.DB_PATH
    if os.path.exists(db_path):
        os.remove(db_path)
    db.init_db()
    return jsonify({'success': True})


# ─────────────────────────── Health ──────────────────────────────────────────

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_ready': generator.is_ready(),
        'training_status': trainer.status,
        'time': time.time(),
    })


# ─────────────────────────── Error handlers ──────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api/'):
        return jsonify({'error': 'পথ পাওয়া যায়নি'}), 404
    return redirect('/')


@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'ফাইল অনেক বড় (সর্বোচ্চ 200MB)'}), 413


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'সার্ভার সমস্যা', 'detail': str(e)}), 500


# ─────────────────────────── Entry point ─────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'
    print(f"""
╔══════════════════════════════════════════╗
║          বাংলা AI — চালু হচ্ছে...        ║
║  URL: http://localhost:{port:<5}               ║
║  PyTorch: {torch.__version__:<12}               ║
║  Device: {'GPU' if torch.cuda.is_available() else 'CPU':<12}               ║
╚══════════════════════════════════════════╝
    """)
    app.run(host='0.0.0.0', port=port, debug=debug, threaded=True)
