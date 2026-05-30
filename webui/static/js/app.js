/* ============================================================
   Bengali AI — Main JS
   ============================================================ */

// ── Toast ────────────────────────────────────────────────────

function showToast(message, type = 'info') {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.textContent = message;
  container.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}

// ── Sidebar toggle ────────────────────────────────────────────

function initSidebar() {
  const hamburger = document.querySelector('.hamburger');
  const sidebar = document.querySelector('.sidebar');
  const overlay = document.querySelector('.sidebar-overlay') || (() => {
    const el = document.createElement('div');
    el.className = 'sidebar-overlay';
    document.body.appendChild(el);
    return el;
  })();

  if (hamburger) {
    hamburger.addEventListener('click', () => {
      sidebar.classList.toggle('open');
      overlay.classList.toggle('open');
    });
    overlay.addEventListener('click', () => {
      sidebar.classList.remove('open');
      overlay.classList.remove('open');
    });
  }
}

// ── Fetch helpers ─────────────────────────────────────────────

async function apiPost(url, data) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data)
  });
  return res.json();
}

async function apiGet(url) {
  const res = await fetch(url);
  return res.json();
}

// ── Upload zone ───────────────────────────────────────────────

function initUploadZone(zoneId, inputId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  if (!zone || !input) return;

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length) {
      input.files = files;
      input.dispatchEvent(new Event('change'));
    }
  });
}

// ── Loss chart ────────────────────────────────────────────────

class LossChart {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.data = [];
  }

  push(step, loss) {
    this.data.push({ step, loss });
    if (this.data.length > 300) this.data.shift();
    this.draw();
  }

  draw() {
    if (!this.ctx) return;
    const { canvas, ctx, data } = this;
    const W = canvas.offsetWidth;
    const H = canvas.offsetHeight;
    canvas.width = W;
    canvas.height = H;

    ctx.clearRect(0, 0, W, H);
    if (data.length < 2) return;

    const padding = { top: 20, right: 20, bottom: 30, left: 50 };
    const innerW = W - padding.left - padding.right;
    const innerH = H - padding.top - padding.bottom;

    const losses = data.map(d => d.loss);
    const minL = Math.min(...losses);
    const maxL = Math.max(...losses);
    const lRange = maxL - minL || 1;

    const getX = (i) => padding.left + (i / (data.length - 1)) * innerW;
    const getY = (l) => padding.top + (1 - (l - minL) / lRange) * innerH;

    // Grid
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padding.top + (i / 4) * innerH;
      ctx.beginPath();
      ctx.moveTo(padding.left, y);
      ctx.lineTo(padding.left + innerW, y);
      ctx.stroke();

      const val = maxL - (i / 4) * lRange;
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px monospace';
      ctx.fillText(val.toFixed(3), 4, y + 3);
    }

    // Gradient fill
    const grad = ctx.createLinearGradient(0, padding.top, 0, padding.top + innerH);
    grad.addColorStop(0, 'rgba(37,99,235,0.25)');
    grad.addColorStop(1, 'rgba(37,99,235,0)');

    ctx.beginPath();
    ctx.moveTo(getX(0), getY(data[0].loss));
    data.forEach((d, i) => ctx.lineTo(getX(i), getY(d.loss)));
    ctx.lineTo(getX(data.length - 1), padding.top + innerH);
    ctx.lineTo(getX(0), padding.top + innerH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Line
    ctx.beginPath();
    ctx.strokeStyle = '#2563eb';
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    data.forEach((d, i) => {
      i === 0 ? ctx.moveTo(getX(i), getY(d.loss)) : ctx.lineTo(getX(i), getY(d.loss));
    });
    ctx.stroke();
  }
}

// ── Chat UI ───────────────────────────────────────────────────

class ChatUI {
  constructor() {
    this.messagesEl = document.getElementById('chat-messages');
    this.inputEl = document.getElementById('chat-input');
    this.sendBtn = document.getElementById('send-btn');
    this.sessionId = localStorage.getItem('session_id') || this._newSession();
    this.conversationId = null;
    this.isLoading = false;

    this._bindEvents();
    this._loadOrCreate();
    this._loadHistory();
  }

  _newSession() {
    const id = 'sess_' + Math.random().toString(36).slice(2);
    localStorage.setItem('session_id', id);
    return id;
  }

  _bindEvents() {
    if (this.sendBtn) {
      this.sendBtn.addEventListener('click', () => this._send());
    }
    if (this.inputEl) {
      this.inputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          this._send();
        }
      });
      this.inputEl.addEventListener('input', () => {
        this.inputEl.style.height = 'auto';
        this.inputEl.style.height = this.inputEl.scrollHeight + 'px';
      });
    }
  }

  async _loadOrCreate() {
    const res = await apiPost('/api/conversation/get-or-create', { session_id: this.sessionId });
    if (res.conversation_id) {
      this.conversationId = res.conversation_id;
      this._loadMessages();
    }
  }

  async _loadHistory() {
    const histEl = document.getElementById('chat-history-list');
    if (!histEl) return;
    const res = await apiGet(`/api/conversations?session_id=${this.sessionId}`);
    if (res.conversations) {
      histEl.innerHTML = res.conversations.map(c => `
        <div class="chat-history-item${c.id == this.conversationId ? ' active' : ''}"
             onclick="chatUI.switchConversation(${c.id})">
          ${c.title || 'কথোপকথন'}
        </div>
      `).join('');
    }
  }

  async _loadMessages() {
    if (!this.conversationId) return;
    const res = await apiGet(`/api/messages?conversation_id=${this.conversationId}`);
    if (res.messages) {
      res.messages.forEach(m => this._appendMessage(m.role, m.content, false));
      this._scrollBottom();
    }
  }

  async _send() {
    const text = this.inputEl.value.trim();
    if (!text || this.isLoading) return;

    this.inputEl.value = '';
    this.inputEl.style.height = 'auto';
    this._appendMessage('user', text);
    this._showTyping();
    this.isLoading = true;
    this.sendBtn.disabled = true;

    try {
      const res = await apiPost('/api/chat', {
        message: text,
        session_id: this.sessionId,
        conversation_id: this.conversationId
      });

      this._removeTyping();
      if (res.reply) {
        this._appendMessage('assistant', res.reply);
        if (res.conversation_id) this.conversationId = res.conversation_id;
      } else {
        this._appendMessage('assistant', res.error || 'সমস্যা হয়েছে।');
      }
    } catch (e) {
      this._removeTyping();
      this._appendMessage('assistant', 'সংযোগ সমস্যা। আবার চেষ্টা করুন।');
    }

    this.isLoading = false;
    this.sendBtn.disabled = false;
    this._loadHistory();
  }

  _appendMessage(role, content, scroll = true) {
    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.innerHTML = `
      <div class="message-avatar">${role === 'user' ? '👤' : '🤖'}</div>
      <div class="message-bubble">${this._escapeHtml(content)}</div>
    `;
    this.messagesEl.appendChild(div);
    if (scroll) this._scrollBottom();
  }

  _showTyping() {
    const div = document.createElement('div');
    div.id = 'typing-indicator';
    div.className = 'message assistant';
    div.innerHTML = `
      <div class="message-avatar">🤖</div>
      <div class="message-bubble">
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>
    `;
    this.messagesEl.appendChild(div);
    this._scrollBottom();
  }

  _removeTyping() {
    const el = document.getElementById('typing-indicator');
    if (el) el.remove();
  }

  _scrollBottom() {
    this.messagesEl.scrollTop = this.messagesEl.scrollHeight;
  }

  _escapeHtml(text) {
    return text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/\n/g, '<br>');
  }

  async switchConversation(id) {
    this.conversationId = id;
    this.messagesEl.innerHTML = '';
    await this._loadMessages();
    this._loadHistory();
  }

  async newConversation() {
    const res = await apiPost('/api/conversation/new', { session_id: this.sessionId });
    if (res.conversation_id) {
      this.conversationId = res.conversation_id;
      this.messagesEl.innerHTML = '';
      this._loadHistory();
    }
  }
}

// ── Training Dashboard ────────────────────────────────────────

class TrainingDashboard {
  constructor() {
    this.chart = new LossChart('loss-chart');
    this.statusEl = document.getElementById('training-status-text');
    this.logEl = document.getElementById('training-log');
    this.eventSource = null;
    this._poll();
  }

  _poll() {
    setInterval(() => this._fetchState(), 3000);
    this._fetchState();
  }

  async _fetchState() {
    try {
      const data = await apiGet('/api/training/state');
      this._updateStatus(data);
    } catch (e) {}
  }

  _updateStatus(data) {
    const dot = document.getElementById('status-dot');
    if (dot) {
      dot.className = 'status-dot ' + (data.status || 'idle');
    }
    if (this.statusEl) {
      const labels = {
        idle: 'অপেক্ষমাণ', running: 'চলছে...', paused: 'বিরাম',
        stopped: 'বন্ধ', completed: 'সম্পন্ন', error: 'ত্রুটি'
      };
      this.statusEl.textContent = labels[data.status] || data.status;
    }
    if (this.logEl && data.log) {
      const wasBottom = this.logEl.scrollTop + this.logEl.clientHeight >= this.logEl.scrollHeight - 10;
      this.logEl.innerHTML = data.log.map(l =>
        `<div class="log-line${l.includes('ERROR') ? ' error' : l.includes('complete') ? ' success' : ''}">${l}</div>`
      ).join('');
      if (wasBottom) this.logEl.scrollTop = this.logEl.scrollHeight;
    }
    if (data.loss_history) {
      data.loss_history.slice(-50).forEach(pt => this.chart.push(pt.step, pt.loss));
    }
  }

  async startTraining(form) {
    const data = Object.fromEntries(new FormData(form).entries());
    // parse numbers
    ['epochs','batch_size','d_model','n_heads','n_layers','seq_len'].forEach(k => {
      if (data[k]) data[k] = parseInt(data[k]);
    });
    ['learning_rate','dropout'].forEach(k => {
      if (data[k]) data[k] = parseFloat(data[k]);
    });
    ['vocab_size'].forEach(k => {
      if (data[k]) data[k] = parseInt(data[k]);
    });

    const res = await apiPost('/api/training/start', data);
    if (res.error) {
      showToast(res.error, 'error');
    } else {
      showToast('ট্রেনিং শুরু হয়েছে!', 'success');
    }
  }

  async stopTraining()  { await apiPost('/api/training/stop',   {}); showToast('ট্রেনিং বন্ধ হয়েছে', 'info'); }
  async pauseTraining() { await apiPost('/api/training/pause',  {}); showToast('ট্রেনিং বিরাম', 'info'); }
  async resumeTraining(){ await apiPost('/api/training/resume', {}); showToast('ট্রেনিং চালু হয়েছে', 'success'); }
}

// ── Dataset page ──────────────────────────────────────────────

async function deleteDataset(id) {
  if (!confirm('এই ডেটাসেট মুছে ফেলবেন?')) return;
  const res = await apiPost('/api/dataset/delete', { id });
  if (res.success) {
    showToast('মুছে ফেলা হয়েছে', 'success');
    location.reload();
  }
}

async function deleteModel(id) {
  if (!confirm('এই মডেল মুছে ফেলবেন?')) return;
  const res = await apiPost('/api/model/delete', { id });
  if (res.success) {
    showToast('মডেল মুছে ফেলা হয়েছে', 'success');
    location.reload();
  }
}

async function activateModel(id) {
  const res = await apiPost('/api/model/activate', { id });
  if (res.success) {
    showToast('মডেল সক্রিয় করা হয়েছে', 'success');
    location.reload();
  }
}

// ── Init ──────────────────────────────────────────────────────

let chatUI, trainingDash;

document.addEventListener('DOMContentLoaded', () => {
  initSidebar();

  if (document.getElementById('chat-messages')) {
    chatUI = new ChatUI();
  }
  if (document.getElementById('training-log')) {
    trainingDash = new TrainingDashboard();
  }
  initUploadZone('upload-zone', 'dataset-file');
});
