/* Agent Memory Console: a browser client of the HTTP API (/v1). No build step, no dependencies.
 *
 * Nothing here is simulated. Messages go through POST .../messages/stream, and the
 * pipeline drawer renders the trace events the server emits while it works
 * (server-sent events). The guided demo drives the same endpoints on sample data.
 */
'use strict';

const API = '/v1';
const SAMPLE_USER = 'demo';  // the demo profile: Kalki's sample conversations
const REAL_USER = 'me';
const PROFILES = [
  { id: REAL_USER, label: 'You', hint: 'your own memory', cls: '' },
  { id: SAMPLE_USER, label: 'Demo · Kalki', hint: 'sample data, guided demo, evaluation', cls: 'demo' },
];
/* The single source of truth for what each profile shows. Every navigation goes through setView, which obeys it.
   - Demo · Kalki: a showcase on sample data. No chats of its own: questions go through the guided demo.
   - You: your real data. Chats, memory, and real evaluation against other memory systems. */
const PROFILE_PAGES = {
  [REAL_USER]: { home: 'chat', chats: true, views: ['chat', 'memory', 'dreaming', 'data', 'eval'] },
  [SAMPLE_USER]: { home: 'demo', chats: false, views: ['demo', 'how', 'eval', 'memory', 'dreaming', 'data'] },
};
const pages = () => PROFILE_PAGES[state.user] || PROFILE_PAGES[REAL_USER];
const VIEWS = ['chat', 'demo', 'memory', 'dreaming', 'data', 'eval', 'how'];
const store = {
  get(key, fallback = null) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { value == null ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch { /* private mode */ } },
};
const state = {
  user: PROFILES.some((p) => p.id === store.get('am.user')) ? store.get('am.user') : REAL_USER, session: null, sessions: [], view: 'chat', busy: false, ready: null,
  drawer: store.get('am.drawer', window.innerWidth > 1100 ? '1' : '0') === '1', memTab: 'core', notesAll: false,
};

/* ================================================================== helpers */

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') for (const [p, val] of Object.entries(v)) el.style.setProperty(p.startsWith('--') ? p : p.replace(/[A-Z]/g, (c) => '-' + c.toLowerCase()), val);
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...nodes(kids));
  return el;
}
/** Flatten nested arrays of nodes and drop empty values (for append/replaceChildren). */
function nodes(...items) {
  return items.flat(Infinity).filter((x) => x != null && x !== false && x !== '').map((x) => (x instanceof Node ? x : document.createTextNode(String(x))));
}
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const enc = encodeURIComponent;
const fmtMs = (ms) => (ms == null ? '' : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const short = (text, n = 140) => (text && text.length > n ? text.slice(0, n - 1) + '…' : text || '');
const fmtTime = (iso) => (iso ? iso.replace('T', ' ').replace(/\.\d+/, '').replace(/\+00:00$/, ' UTC') : '');
const pct = (x) => (x == null ? '—' : `${(100 * x).toFixed(1)}%`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const ICONS = {
  edit: ['M12 20h9', 'M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z'],
  spark: ['M12 3l1.8 4.7 4.7 1.8-4.7 1.8L12 16l-1.8-4.7-4.7-1.8 4.7-1.8Z', 'M19 15l.8 2.2 2.2.8-2.2.8L19 21l-.8-2.2-2.2-.8 2.2-.8Z'],
  brain: ['M9 4a3 3 0 0 0-3 3v1a3 3 0 0 0-2 5 3 3 0 0 0 3 4 3 3 0 0 0 5 1V5a3 3 0 0 0-3-1Z', 'M15 4a3 3 0 0 1 3 3v1a3 3 0 0 1 2 5 3 3 0 0 1-3 4 3 3 0 0 1-5 1'],
  moon: ['M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z'],
  database: ['M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3Z', 'M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6', 'M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3'],
  chart: ['M4 20V10', 'M10 20V4', 'M16 20v-7', 'M22 20H2'],
  close: ['M18 6 6 18', 'M6 6l12 12'],
  menu: ['M4 6h16', 'M4 12h16', 'M4 18h16'],
  flow: ['M6 3v12', 'M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z', 'M6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z', 'M18 9a9 9 0 0 1-9 9'],
  calendar: ['M3 5h18v16H3Z', 'M16 3v4', 'M8 3v4', 'M3 10h18'],
  chevron: ['M6 15l6-6 6 6'],
  plus: ['M12 5v14', 'M5 12h14'],
  sidebar: ['M3 4h18v16H3Z', 'M9 4v16'],
  info: ['M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z', 'M12 16v-4', 'M12 8h.01'],
  arrowDown: ['M12 5v14', 'M19 12l-7 7-7-7'],
  expand: ['M15 3h6v6', 'M9 21H3v-6', 'M21 3l-7 7', 'M3 21l7-7'],
  compress: ['M4 14h6v6', 'M20 10h-6V4', 'M14 10l7-7', 'M3 21l7-7'],
  up: ['M12 19V5', 'M5 12l7-7 7 7'],
  trash: ['M3 6h18', 'M8 6V4h8v2', 'M19 6l-1 14H6L5 6'],
  copy: ['M9 9h11v11H9Z', 'M5 15H4V4h11v1'],
  book: ['M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5Z', 'M4 19.5V21h16'],
  play: ['M7 4l13 8-13 8Z'],
  check: ['M20 6 9 17l-5-5'],
  alert: ['M12 9v4', 'M12 17h.01', 'M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z'],
  bot: ['M12 3v3', 'M5 8h14v11H5Z', 'M9 13h.01', 'M15 13h.01'],
};
function icon(name) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  for (const d of ICONS[name] || []) { const p = document.createElementNS(NS, 'path'); p.setAttribute('d', d); svg.append(p); }
  return svg;
}

function toast(message, error = false) {
  const t = $('#toast');
  t.textContent = message;
  t.className = 'toast' + (error ? ' error' : '');
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, error ? 6000 : 2600);
}

/** A small dialog; resolves true when confirmed. */
function confirmDialog(title, body, { confirm = 'Confirm', danger = false } = {}) {
  return new Promise((resolve) => {
    const modal = $('#modal');
    const close = (value) => { modal.hidden = true; resolve(value); };
    $('.modal-card', modal).replaceChildren(...nodes(h('h3', null, title), body,
      h('div', { class: 'actions' }, h('button', { class: 'btn ghost', onclick: () => close(false) }, 'Cancel'),
        h('button', { class: `btn ${danger ? 'danger' : ''}`, onclick: () => close(true) }, confirm))));
    modal.hidden = false;
    modal.onclick = (e) => { if (e.target === modal) close(false); };
  });
}

/* ================================================================== API */

function headers(json = true) {
  const out = json ? { 'content-type': 'application/json' } : {};
  const key = store.get('am.key');
  if (key) out['X-API-Key'] = key;
  return out;
}

async function problem(res) {
  let detail = `${res.status} ${res.statusText}`;
  try { const body = await res.json(); detail = [body.title, body.detail].filter(Boolean).join(': '); } catch { /* not JSON */ }
  if (res.status === 401) askForKey();
  return new Error(detail);
}

async function api(path, { method = 'GET', body } = {}) {
  const res = await fetch(API + path, { method, headers: headers(body !== undefined), body: body === undefined ? undefined : JSON.stringify(body) });
  if (!res.ok) throw await problem(res);
  return res.status === 204 ? null : res.json();
}

/** POST and read a text/event-stream; onStep(event) per pipeline step; resolves with the `done` payload. */
async function streamPost(path, body, onStep) {
  const res = await fetch(API + path, { method: 'POST', headers: headers(), body: JSON.stringify(body) });
  if (!res.ok) throw await problem(res);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let result = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const chunk = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let name = 'message';
      let data = '';
      for (const line of chunk.split('\n')) {
        if (line.startsWith('event: ')) name = line.slice(7);
        else if (line.startsWith('data: ')) data += line.slice(6);
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (name === 'step') onStep(payload);
      else if (name === 'done') result = payload;
      else if (name === 'error') throw new Error([payload.title, payload.detail].filter(Boolean).join(': '));
    }
  }
  if (!result) throw new Error('the stream ended without a result');
  return result;
}

function askForKey() {
  const key = prompt('This server requires an API key (AGENT_MEMORY_API_KEY). It is kept in this browser only.', store.get('am.key') || '');
  if (key !== null) { store.set('am.key', key.trim() || null); toast('API key saved; retry the action'); }
}

const userPath = (suffix = '', user = state.user) => `/users/${enc(user)}${suffix}`;

/* ================================================================== citations: chips and popovers */

function turnChip(id, user) {
  return h('span', { class: 'chip turn', title: 'Show the transcript turn', onclick: (e) => showTurns([id], e, user) }, id);
}
function noteChip(id, user) {
  return h('span', { class: 'chip note', title: 'Show the note', onclick: (e) => showNote(id, e, user) }, id);
}

function openPopover(event, ...content) {
  const pop = $('#popover');
  pop.replaceChildren(...nodes(content));
  pop.hidden = false;
  const x = Math.min(event.clientX + 8, window.innerWidth - pop.offsetWidth - 12);
  const y = Math.min(event.clientY + 12, window.innerHeight - pop.offsetHeight - 12);
  pop.style.left = `${Math.max(8, x)}px`;
  pop.style.top = `${Math.max(8, y)}px`;
  event.stopPropagation();
}
document.addEventListener('click', (e) => { if (!e.target.closest('#popover')) $('#popover').hidden = true; });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('#popover').hidden = true; });

async function showTurns(ids, event, user = state.user) {
  openPopover(event, h('div', { class: 'muted' }, 'Loading…'));
  try {
    const turns = await api(userPath(`/turns?ids=${enc(ids.join(','))}`, user));
    openPopover(event, turns.length ? turns.map((t) => h('div', { class: 'turn-pop' },
      h('div', { class: 'muted mono' }, `${t.id} · ${t.role}${t.ts ? ' · ' + fmtTime(t.ts) : ''}`), h('div', null, t.content)))
      : h('div', { class: 'muted' }, 'Turn not found (forgotten, or another user\'s).'));
  } catch (err) { openPopover(event, h('div', { class: 'muted' }, err.message)); }
}

async function showNote(id, event, user = state.user) {
  openPopover(event, h('div', { class: 'muted' }, 'Loading…'));
  try {
    const d = await api(userPath(`/notes/${enc(id)}`, user));
    const n = d.note;
    openPopover(event,
      h('div', null, h('b', null, `${n.id} · ${n.entity}`), ' ', statusTags(n)),
      h('p', null, n.text),
      h('div', { class: 'label' }, 'Sources'),
      d.sources.map((t) => h('div', { class: 'turn-pop' }, h('span', { class: 'mono muted' }, `${t.id} `), t.content)),
      h('div', { class: 'label' }, 'History'),
      h('ul', null, d.history.map((v) => h('li', null, `v${v.version} ${v.op}${v.run_id ? ' (' + v.run_id + ')' : ''} · ${fmtTime(v.at)}`))));
  } catch (err) { openPopover(event, h('div', { class: 'muted' }, err.message)); }
}

function statusTags(n) {
  return [h('span', { class: `tag ${n.status === 'active' ? 'good' : 'bad'}` }, n.status), ' ',
    h('span', { class: `tag ${n.confidence === 'verified' ? 'acc' : 'warn'}` }, n.confidence),
    ...((n.conflicts_with || []).length ? [' ', h('span', { class: 'tag warn', title: 'Memory holds two versions and the transcripts do not show which is right' },
      `conflicts with ${n.conflicts_with.join(', ')}`)] : [])];
}

/* ================================================================== pipeline timeline */

const NEXT_HINT = {
  logged: 'Starting the pipeline', message: 'Routing to a topic', thread: 'Preparing session context', session: 'Searching memory',
  signals: 'Fusing rankings', fusion: 'Assembling the prompt', context: 'Thinking with memory', tool: 'Thinking with memory',
  model: 'Checking citations', topic: 'Checking citations', check: 'Grounding check', ground: 'Assembling the answer', answer: 'Logging the reply',
  schedule: 'Running the passes it chose', light: 'Extracting notes from each session', extract: 'Extracting notes',
  light_done: 'Next pass', deep: 'Verifying unconfirmed notes', verify_notes: 'Applying verdicts', verify: 'Rebuilding wiki pages',
  pages: 'Learning skills', skills: 'Recompiling the injected context', core: 'Finishing the deep pass',
  deep_done: 'Updating the vector index', index: 'Finishing', adapt: 'Finishing',
};

/* The pipeline as connected stages: each lights up as the server reports its step. */
const FLOWS = {
  answer: [
    { label: 'Log', steps: ['logged'], desc: 'The message is appended to the transcript, which is never rewritten.' },
    { label: 'Topic', steps: ['thread', 'topic'], desc: 'Which topic of this chat the message belongs to (embeddings, no model call). A long chat with several topics shows only this one in full; the answer names the topic and can correct it.' },
    { label: 'Compact', steps: ['session'], desc: 'In a long session, older turns become a cited summary; recent turns stay verbatim.' },
    { label: 'Search', steps: ['signals'], desc: 'BM25 keywords, vector similarity and the memory graph each rank notes, pages and turns.' },
    { label: 'Fuse', steps: ['fusion'], desc: 'The rankings are merged (reciprocal rank fusion) and cut to the evidence token budget.' },
    { label: 'Prompt', steps: ['context'], desc: 'Instructions, injected context, session and message, in cache order.' },
    { label: 'Model', steps: ['model', 'tool'], desc: 'The model answers in segments that cite turns, and may search memory again.' },
    { label: 'Check', steps: ['check'], desc: 'Code drops any claim that cites nothing, or a turn the model was not shown.' },
    { label: 'Ground', steps: ['ground'], desc: 'A second model check: do the cited turns really say it?' },
    { label: 'Answer', steps: ['answer'], desc: 'The surviving segments become the reply, stored with this whole trace.' },
    { label: 'Save', steps: ['saver'], desc: 'The memory saver (plain code) decides whether to save this chat now or in a later batch.' },
  ],
  dream: [
    { label: 'Schedule', steps: ['schedule', 'adapt'], desc: 'Memory debt against the learned threshold decides which passes run.' },
    { label: 'Extract', steps: ['light', 'extract', 'light_done'], desc: 'Light pass: notes and graph relations from each new session, checked by code.' },
    { label: 'Verify', steps: ['deep', 'verify_notes', 'verify', 'deep_submitted', 'deep_waiting', 'verify_batch'], desc: 'Deep pass: unconfirmed notes checked against the transcript, ten per call (scheduled passes can go through the Batch API).' },
    { label: 'Pages', steps: ['storylines', 'links', 'pages'], desc: 'Episodes linked into storylines across sessions (no model call), then wiki pages rebuilt for entities whose notes or storylines changed.' },
    { label: 'Skills', steps: ['skills'], desc: 'Skills learned from rules and preferences, behind a gate.' },
    { label: 'Injected', steps: ['core', 'deep_done'], desc: 'The briefing every prompt starts with, recompiled within its budget.' },
    { label: 'Index', steps: ['index'], desc: 'New notes and turns embedded for vector search.' },
    { label: 'Cost', steps: ['meter'], desc: 'Every model and embedding call this update made, with its tokens.' },
  ],
};
const DREAM_STEPS = new Set(FLOWS.dream.flatMap((s) => s.steps));

const SKIP_REASON = {
  Compact: 'first message of the session: nothing earlier to compact',
  Ground: 'the grounding check is turned off',
  Schedule: 'dreaming was started directly, not by the scheduler',
  Extract: 'no new sessions to extract',
  Verify: 'the scheduler decided the deep pass is not due yet',
  Pages: 'the deep pass did not run', Skills: 'the deep pass did not run', Injected: 'the deep pass did not run',
  Index: 'nothing new to embed',
};

/**
 * The pipeline as one connected view: an overview strip of the stages, then a card per
 * stage, in order, joined by a rail. Each card fills in as the server reports its step,
 * with the key result inline, its timing, and the full details on demand.
 */
class PipelineView {
  constructor(el, { describe = false } = {}) {
    Object.assign(this, { el, describe });
    this.reset();
  }

  reset(note = '', kind = 'answer') {
    Object.assign(this, { kind, note, events: [], started: false, finished: false, error: null, open: new Set() });
    this.stages = FLOWS[kind].map((s) => ({ ...s, state: 'idle', items: [] }));
    this.render();
  }

  add(event, { render = true } = {}) {
    if (!this.started && DREAM_STEPS.has(event.step) && this.kind !== 'dream') this.reset(this.note, 'dream');
    this.started = true;
    const index = this.events.push(event) - 1;
    let i = this.stages.findIndex((s) => s.steps.includes(event.step));
    const answerAt = this.stages.findIndex((s) => s.label === 'Answer');
    if (event.step === 'logged' && answerAt >= 0 && ['done', 'warn'].includes(this.stages[answerAt].state)) i = answerAt;  // the reply is logged after the answer
    if (i < 0) return;
    this.stages.forEach((s, j) => { if (j < i && ['idle', 'active'].includes(s.state)) s.state = 'skipped'; });
    const st = this.stages[i];
    const d = event.data || {};
    if (event.step === 'ground' && d.status === 'off') st.state = 'skipped';
    else if (d.error) st.state = 'failed';
    else if ((event.step === 'check' && d.removed) || (event.step === 'ground' && (d.removed || []).length)) st.state = 'warn';
    else if (!['warn', 'failed'].includes(st.state)) st.state = 'done';
    st.items.push(index);
    const next = this.stages[i + 1];
    if (next && next.state === 'idle') next.state = 'active';
    if (render) this.render();
  }

  finish(note) {
    for (const s of this.stages) if (s.state === 'active' || (s.state === 'idle' && this.started)) s.state = 'skipped';
    this.finished = true;
    if (note != null) this.note = note;
    this.render();
  }

  fail(message) {
    for (const s of this.stages) if (s.state === 'active') s.state = 'failed';
    Object.assign(this, { error: message, finished: true, note: 'failed' });
    this.render();
  }

  showAll(events, note) {
    this.reset(note);
    for (const e of events) this.add(e, { render: false });
    this.finish(note);
  }

  render() {
    const total = Math.max(1, ...this.events.map((e) => e.at_ms));
    const done = this.stages.filter((s) => ['done', 'warn'].includes(s.state)).length;
    const mark = (s, i) => (s.state === 'done' ? icon('check') : s.state === 'warn' ? '!' : s.state === 'failed' ? '×'
      : s.state === 'active' ? h('span', { class: 'spinner' }) : String(i + 1));
    const cards = new Map();
    const status = this.error ? 'failed' : this.finished ? `${this.note || 'done'} · ${fmtMs(this.events.at(-1)?.at_ms)}` : this.started ? 'running…' : (this.note || 'waiting');
    const list = h('ol', { class: 'pcards' }, this.stages.map((s, i) => {
      const evs = s.items.map((k) => [k, this.events[k]]);
      const start = Math.min(...evs.map(([, e]) => e.at_ms - (e.data?.duration_ms || 0)));
      const end = Math.max(...evs.map(([, e]) => e.at_ms));
      const ms = evs.reduce((a, [, e]) => a + (e.data?.duration_ms || 0), 0);
      const card = h('li', { class: `pcard ${s.state}` },
        h('div', { class: 'pc-rail' }, h('div', { class: 'dot2' }, mark(s, i))),
        h('div', { class: 'pc-body' },
          h('div', { class: 'pc-head' }, h('b', null, s.label), h('span', { class: 'pc-desc' }, s.desc), h('span', { class: 'pc-ms' }, ms ? fmtMs(ms) : evs.length ? `@${fmtMs(end)}` : '')),
          evs.length ? h('div', { class: 'pc-time', title: `${fmtMs(start)} → ${fmtMs(end)} of ${fmtMs(total)}` },
            h('div', { style: { left: `${(Math.max(0, start) / total) * 100}%`, width: `${Math.max(0.8, ((end - Math.max(0, start)) / total) * 100)}%` } })) : null,
          s.state === 'skipped' ? h('div', { class: 'pc-note' }, `Skipped: ${SKIP_REASON[s.label] || 'not needed this time'}.`) : null,
          s.state === 'active' ? h('div', { class: 'pc-note' }, 'Working…') : null,
          evs.map(([k, e]) => this.item(k, e, evs.length > 1))));
      cards.set(i, card);
      return card;
    }));
    this.el.replaceChildren(...nodes(
      h('div', { class: 'pipe-head' }, h('span', null, this.kind === 'dream' ? 'Dreaming pipeline' : 'Answer pipeline'),
        h('span', null, this.started ? `${done}/${this.stages.length} stages · ${status}` : status)),
      this.describe && !this.started ? h('p', { class: 'muted small' }, this.kind === 'dream'
        ? 'Each stage fills in as dreaming runs.'
        : 'Send a message: each stage below fills in as the server finishes it, with its result. Click Pipeline under any earlier answer to replay it.') : null,
      list,
      this.error ? h('div', { class: 'notice' }, this.error) : null));
    if (this.el.closest('.drawer') && this.started && !this.finished) this.el.querySelector('.pcard.active, .pcard:last-child')?.scrollIntoView({ block: 'nearest' });
  }

  item(k, e, showTitle) {
    const detail = h('div', { class: 'pc-detail', hidden: !this.open.has(k) });
    if (this.open.has(k)) detail.append(...nodes(stepDetail(e)));
    const toggle = h('button', { class: 'pc-more', onclick: () => {
      if (this.open.has(k)) { this.open.delete(k); detail.hidden = true; toggle.textContent = 'Details'; return; }
      this.open.add(k);
      if (!detail.childNodes.length) detail.append(...nodes(stepDetail(e)));
      detail.hidden = false;
      toggle.textContent = 'Hide details';
    } }, this.open.has(k) ? 'Hide details' : 'Details');
    return h('div', { class: 'pc-item' },
      showTitle ? h('div', { class: 'pc-title' }, e.title) : null,
      h('div', { class: 'pc-sum' }, stepSummary(e)),
      stageVisual(e), toggle, detail);
  }
}

/** A small picture of the step's key result, inline in its card. */
function stageVisual(e) {
  const d = e.data || {};
  switch (e.step) {
    case 'fusion': return h('div', { class: 'meter', title: `${d.used_tokens} of ${d.budget_tokens} evidence tokens` }, h('div', { style: { width: `${Math.min(100, (d.used_tokens / d.budget_tokens) * 100)}%` } }));
    case 'context': {
      const total = d.blocks.reduce((a, b) => a + b.tokens, 0) || 1;
      return h('div', null, h('div', { class: 'stack' }, d.blocks.map((b) => h('div', { title: `${b.name}: ${b.tokens} tokens · ${b.cache}`, style: { width: `${(b.tokens / total) * 100}%`, background: BLOCK_COLORS[b.name] } }))),
        h('div', { class: 'legend' }, d.blocks.map((b) => h('span', { style: { '--c': BLOCK_COLORS[b.name] } }, `${b.name} ${b.tokens}`))));
    }
    case 'check': return h('div', { class: 'tags' }, d.segments.map((s) => h('span', { class: `tag ${s.kept ? 'good' : 'bad'}`, title: s.reason || s.text }, `${s.source} ${s.kept ? 'kept' : 'removed'}`)));
    case 'ground': return (d.verdicts || []).length ? h('div', { class: 'tags' }, d.verdicts.map((v) => h('span', { class: `tag ${v.supported === false || v.about_past ? 'bad' : 'good'}`, title: v.reason || '' }, `#${v.index} ${v.supported === false ? 'unsupported' : v.about_past ? 'uncited past fact' : 'ok'}`))) : null;
    case 'answer': return h('div', { class: 'pc-quote' }, short(d.answer, 220));
    case 'extract': return (d.proposed || []).length ? h('div', { class: 'tags' }, d.proposed.map((o) => h('span', { class: 'tag acc', title: o.text || '' }, `${o.op} ${short(o.entity || '', 14)}`))) : null;
    default: return null;
  }
}

function usageText(u) {
  if (!u || !Object.keys(u).length) return 'no token usage (offline stub)';
  const parts = [];
  if (u.input_tokens != null) parts.push(`${u.input_tokens} in`);
  if (u.cache_read_input_tokens) parts.push(`${u.cache_read_input_tokens} cached`);
  if (u.output_tokens != null) parts.push(`${u.output_tokens} out`);
  if (u.reasoning_tokens) parts.push(`${u.reasoning_tokens} reasoning`);
  return parts.join(' · ');
}

/* Call meter: what an answer or a memory update cost. `requests` counts API requests
   (each tool round is one), which is what is billed. */
const ROUTE_NAMES = {
  answer: 'Answer', ground: 'Grounding check', compact: 'Compaction', extract: 'Save to memory (extract notes)',
  verify: 'Verify notes', page: 'Wiki page', core: 'Injected context', skill: 'Skill proposal', skill_judge: 'Skill A/B judge',
};
function kTokens(n) {
  n = n || 0;
  return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n);
}
function meterText(m) {
  if (!m || m.requests == null) return '';
  const calls = plural(m.requests, 'call');
  return m.input_tokens || m.output_tokens ? `${calls} · ${kTokens(m.input_tokens)} in / ${kTokens(m.output_tokens)} out` : `${calls} · no tokens (offline)`;
}
function meterView(m) {
  const rows = (m.calls || []).map((c) => [ROUTE_NAMES[c.route] || c.route, c.model || '',
    c.requests, kTokens(c.input_tokens + c.cache_read_input_tokens + c.cache_creation_input_tokens),
    kTokens(c.cache_read_input_tokens), kTokens(c.output_tokens)]);
  if (m.embedding_requests) rows.push(['Embeddings', '', m.embedding_requests, kTokens(m.embedding_tokens), '', '']);
  return [
    rows.length ? table(['step', 'model', 'calls', 'in', 'cached', 'out'], rows) : h('p', { class: 'muted small' }, 'No model calls.'),
    h('p', { class: 'muted small' }, `Total: ${meterText(m)}${m.cached_input_tokens ? ` (${kTokens(m.cached_input_tokens)} of the input from the prompt cache)` : ''}`
      + (m.reasoning_tokens ? ` · ${kTokens(m.reasoning_tokens)} of the output was reasoning` : '')
      + '. A step that searches memory again makes one more call, and each call resends the prompt.')];
}

function countBy(items, key) {
  const counts = {};
  for (const item of items || []) counts[key(item)] = (counts[key(item)] || 0) + 1;
  return Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(' · ') || 'nothing to check';
}

function statsLine(s) {
  if (!s) return '';
  const keys = ['sessions', 'added', 'superseded', 'confirmed', 'retracted', 'conflicts', 'relations', 'checked', 'verified', 'corrected', 'unsupported', 'pages', 'skills_proposed', 'skills_activated'];
  const line = keys.filter((k) => s[k]).map((k) => `${k.replace('_', ' ')} ${s[k]}`).join(' · ') || 'nothing changed';
  const sum = s.summary;
  if (!sum) return line;
  const extra = [sum.model_requests && plural(sum.model_requests, 'model call'), sum.failures && plural(sum.failures, 'failure'), sum.tokens_used && `${sum.tokens_used.toLocaleString()} tokens`
    + (sum.token_budget ? ` of ${sum.token_budget.toLocaleString()}` : ''), sum.budget_exhausted && `budget reached, ${sum.skipped_for_budget} left for next run`].filter(Boolean);
  return extra.length ? `${line} · ${extra.join(' · ')}` : line;
}

function stepSummary(e) {
  const d = e.data || {};
  switch (e.step) {
    case 'logged': return `${d.turn_id} → ${d.layer}`;
    case 'message': return short(d.question, 120);
    case 'session': return (d.thread && d.session_turns ? `topic ${d.thread} (${plural(d.session_turns, 'turn')} in the chat): ` : '')
      + `${plural(d.history_turns, 'earlier turn')} (${d.history_tokens} of ${d.budget_tokens} tokens); `
      + (d.compacted_now ? `compacted now: summary covers ${d.summarised_turns}, ${d.window_turns} verbatim`
        : d.summarised_turns ? `summary v${d.version} covers ${d.summarised_turns}, ${d.window_turns} verbatim` : `all ${d.window_turns} verbatim`);
    case 'signals': return `${d.mode}${d.graph ? ' + graph' : ''} · ` + Object.entries(d.rankings || {}).map(([kind, lists]) => `${kind}s: ` + lists.map((r) => `${r.signal} ${r.ids.length}`).join(', ')).join(' · ')
      + ` · ${plural((d.relations || []).length, 'relation')}`;
    case 'fusion': return `${plural(d.notes.length, 'note')}, ${plural(d.pages.length, 'page')}, ${plural(d.turns.length, 'turn')} · ${d.used_tokens}/${d.budget_tokens} tokens`
      + (d.skipped_for_budget ? ` · ${d.skipped_for_budget} skipped for budget` : '');
    case 'context': return d.blocks.map((b) => `${b.name} ${b.tokens}`).join(' · ') + ` tokens · ${plural(d.citable_turns, 'citable turn')}`;
    case 'tool': return d.tool === 'memory_search' ? `query "${short(d.args.query, 60)}" → ${plural((d.log?.new_turn_ids || []).length, 'new turn')}`
      : d.tool === 'load_skill' ? `loaded ${d.args.name}` : short(d.log?.result || '', 100);
    case 'model': return `${d.model} · ${plural((d.segments || []).length, 'segment')}${d.abstain ? ' · abstain' : ''} · ${plural(d.tool_calls || 0, 'tool call')} · ${usageText(d.usage)}`;
    case 'check': return `${plural(d.segments.length, 'segment')} · ${d.removed ? d.removed + ' removed' : 'all citations valid'}`;
    case 'ground': return d.status === 'off' ? 'off' : `${d.status}${d.error ? ': ' + d.error : ''} · ${(d.removed || []).length ? d.removed.length + ' removed' : 'nothing removed'}`;
    case 'answer': return (d.abstained ? 'abstained · ' : '') + `${plural(d.claims.length, 'claim')}, ${d.removed.length} removed · `
      + (d.meter ? meterText(d.meter) : usageText(d.usage));
    case 'meter': return meterText(d);
    case 'saver': return (d.saving ? 'saving in the background · ' : '') + (d.reason || '');
    case 'schedule': return d.signals ? `${d.policy}: debt ${d.signals.debt} vs threshold ${d.threshold} → light ${d.light ? 'yes' : 'no'}, deep ${d.deep ? 'yes' : 'no'}` : `deep ${d.deep ? 'yes' : 'no'}: ${d.reason}`;
    case 'light': return `${plural(d.pending_sessions.length, 'session')} to process` + (d.estimated_tokens ? ` · ~${d.estimated_tokens.toLocaleString()} input tokens` : '')
      + (d.token_budget ? ` · budget ${d.token_budget.toLocaleString()}` : '');
    case 'extract': return d.skipped ? `skipped: ${d.skipped}` : d.error ? `error: ${d.error}` : `${plural((d.proposed || []).length, 'proposed op')} · ${Object.entries(d.applied || {}).map(([k, v]) => `${k} ${v}`).join(', ') || 'nothing applied'}${d.rejected.length ? ` · ${d.rejected.length} rejected` : ''}`;
    case 'light_done': case 'deep_done': return statsLine(d.stats);
    case 'deep': return d.run_id + (d.estimated_tokens ? ` · ~${d.estimated_tokens.toLocaleString()} input tokens` : '') + (d.token_budget ? ` · budget ${d.token_budget.toLocaleString()}` : '');
    case 'verify_notes': return countBy(d.notes, (n) => n.verdict || 'error');
    case 'links': return `${plural(d.links.length, 'episode')}: ` + countBy(d.links, (l) => l.link);
    case 'verify': case 'storylines': case 'pages': case 'skills': case 'core':
      return (Object.entries(d.changes || {}).map(([k, v]) => `${k.replace('_', ' ')} ${v}`).join(', ') || 'no changes') + (d.version ? ` · injected context v${d.version}` : '') + (d.errors?.length ? ` · ${d.errors.length} errors` : '');
    case 'index': return Object.keys(d.embedded || {}).length ? `embedded ${Object.entries(d.embedded).map(([k, v]) => `${v} ${k}s`).join(', ')}` : 'up to date';
    case 'adapt': return `threshold ${d.before} → ${d.after}` + (d.correction_rate != null ? ` (correction rate ${(d.correction_rate * 100).toFixed(0)}%)` : '');
    default: return '';
  }
}

function table(head, rows, rowAttrs) {
  return h('table', { class: 'grid' }, h('thead', null, h('tr', null, head.map((c) => h('th', null, c)))),
    h('tbody', null, rows.map((r, i) => h('tr', rowAttrs ? rowAttrs(i) : null, r.map((c) => h('td', null, c))))));
}
const pre = (text) => h('pre', { class: 'block' }, text ?? '');
const kv = (pairs) => h('div', { class: 'kv' }, pairs.filter(([, v]) => v != null && v !== '').flatMap(([k, v]) => [h('span', { class: 'k' }, k), h('span', null, v)]));
const BLOCK_COLORS = { instructions: 'var(--accent)', injected: 'var(--memory)', session: 'var(--good)', message: 'var(--warn)' };

/** The prompt the model was sent, block by block, in the order prompt caching sees it. */
function promptView(p, coreVersion) {
  const block = (n, title, note, body, open = false) => h('details', { class: 'prompt-block', open },
    h('summary', null, h('b', null, `${n}. ${title}`), ' ', h('span', { class: 'muted small' }, note)), body);
  return h('div', { class: 'prompt-view' },
    block(1, 'Instructions', 'the same for every user and every message: always a cache hit', pre(p.instructions)),
    block(2, 'Injected context', p.injected ? `version ${coreVersion ?? '—'}: changes only when dreaming recompiles it` : 'none yet: the deep pass compiles it', p.injected ? pre(p.injected) : h('p', { class: 'muted small' }, '(empty)'), true),
    block(3, 'This session so far', p.session.length ? `${plural(p.session.length, 'message')}; long sessions are compacted into a cited summary` : 'first message of the session',
      p.session.length ? h('div', null, p.session.map((m) => h('div', { class: `pm-msg ${m.role}` }, h('span', { class: 'tag' }, m.role), ' ', m.content))) : h('p', { class: 'muted small' }, '(empty)')),
    block(4, 'This message', 'the date, the evidence retrieval found, and the question: new every time', pre(p.message), true));
}

function stepDetail(e) {
  const d = e.data || {};
  switch (e.step) {
    case 'message': return kv([['user', d.user_id], ['date used', d.now], ['turn', d.turn_id || '(one-shot question)'], ['question', d.question]]);
    case 'session': return [kv([['session', d.session_id], ['earlier turns', d.history_turns], ['budget', `${d.budget_tokens} tokens`], ['summary version', d.version], ['note', d.note]]),
      d.summary ? [h('div', { class: 'label' }, 'Running summary (each line cites its turns):'), pre(d.summary)] : null,
      h('div', { class: 'label' }, 'Sent verbatim:'), h('div', null, (d.window_turn_ids || []).map((id) => turnChip(id)))];
    case 'signals': return [
      table(['layer', 'signal', 'ranked ids (best first)'], Object.entries(d.rankings || {}).flatMap(([kind, lists]) => lists.map((r) => [kind, r.signal,
        h('div', null, r.ids.length ? r.ids.map((id) => (kind === 'turn' ? turnChip(id) : kind === 'note' ? noteChip(id) : h('span', { class: 'chip' }, id))) : h('span', { class: 'muted' }, 'none'))]))),
      (d.relations || []).length ? [h('div', { class: 'label' }, 'Graph neighbourhood:'), h('ul', null, d.relations.map((r) => h('li', null, r.text, ' ', r.note_id ? noteChip(r.note_id) : null)))] : null];
    case 'fusion': return [
      h('div', { class: 'label' }, `Token budget: ${d.used_tokens} of ${d.budget_tokens} (RRF k=${d.rrf_k}, ${d.candidates} turn candidates)`),
      h('div', { class: 'meter' }, h('div', { style: { width: `${Math.min(100, (d.used_tokens / d.budget_tokens) * 100)}%` } })),
      d.notes.length ? table(['note', 'score', 'text', 'cites'], d.notes.map((n) => [noteChip(n.id), n.score, h('span', { class: n.status === 'active' ? '' : 'muted' }, `${n.entity}: ${n.text}`, n.status !== 'active' ? ` (${n.status})` : ''), h('div', null, n.source_turn_ids.map((t) => turnChip(t)))])) : null,
      d.pages.length ? table(['page', 'score'], d.pages.map((p) => [p.title, p.score])) : null,
      table(['turn', 'score', 'content'], d.turns.map((t) => [turnChip(t.id), t.score, `${t.role}: ${short(t.content, 220)}`]))];
    case 'context': {
      const total = d.blocks.reduce((a, b) => a + b.tokens, 0) || 1;
      const injected = d.blocks.find((b) => b.name === 'injected');
      return [h('div', { class: 'label' }, 'Prompt layout, stable prefix first (prompt caching reuses everything up to the first change):'),
        h('div', { class: 'stack' }, d.blocks.map((b) => h('div', { title: `${b.name}: ${b.tokens} tokens`, style: { width: `${(b.tokens / total) * 100}%`, background: BLOCK_COLORS[b.name] } }))),
        h('div', { class: 'legend' }, d.blocks.map((b) => h('span', { style: { '--c': BLOCK_COLORS[b.name] } }, `${b.name} ${b.tokens}t`))),
        table(['block', 'tokens', 'cache lifetime'], d.blocks.map((b) => [b.name, b.tokens, b.cache])),
        kv([['tools offered', d.tools.join(', ') || 'none'], ['skills offered', d.skills_offered.map((k) => k.name + (k.global ? '' : ' (learned)')).join(', ') || 'none'], ['citable turns', d.citable_turns]]),
        d.prompt ? promptView(d.prompt, injected?.core_version) : injected?.text ? [h('div', { class: 'label' }, `Injected context (version ${injected.core_version ?? '—'}):`), pre(injected.text)] : h('div', { class: 'muted' }, 'No injected context yet (the deep pass compiles it).')];
    }
    case 'tool': return [kv([['tool', d.tool], ['arguments', JSON.stringify(d.args)]]),
      d.log?.new_turn_ids ? [h('div', { class: 'label' }, 'New turns now citable:'), h('div', null, d.log.new_turn_ids.map((t) => turnChip(t)))] : null,
      h('div', { class: 'label' }, 'Result returned to the model:'), pre(d.result)];
    case 'model': return [kv([['model', d.model], ['stop reason', d.stop_reason], ['usage', usageText(d.usage)], ['tool calls', d.tool_calls], ['abstain', String(d.abstain)]]),
      h('div', { class: 'label' }, 'Raw segments, before any check:'),
      table(['#', 'source', 'text', 'cites'], (d.segments || []).map((s, i) => [i, h('span', { class: `tag ${s.source === 'memory' ? 'mem' : ''}` }, s.source), s.text, h('div', null, (s.turn_ids || []).map((t) => turnChip(t)))]))];
    case 'check': return [h('div', { class: 'label' }, 'Code check: a memory segment must cite turns the model was actually shown.'),
      table(['#', 'source', 'text', 'result'], d.segments.map((s) => [s.index, s.source, s.text,
        s.kept ? h('span', { class: 'tag good' }, s.source === 'memory' ? `ok · support ${s.support}` : 'ok') : h('span', { class: 'tag bad' }, s.reason)]))];
    case 'ground': return d.status === 'off' ? h('div', { class: 'muted' }, 'Grounding check disabled.') : [
      h('div', { class: 'label' }, 'Model check: does each cited turn actually say it? Is any "general" text really an uncited fact about the past?'),
      kv([['status', d.status], ['usage', usageText(d.usage)], ['error', d.error]]),
      table(['#', 'verdict', 'reason'], (d.verdicts || []).map((v) => [v.index, h('span', { class: `tag ${v.supported === false || v.about_past ? 'bad' : 'good'}` }, v.supported === false ? 'unsupported' : v.about_past ? 'past fact, uncited' : 'ok'), v.reason || ''])),
      (d.removed || []).length ? [h('div', { class: 'label' }, 'Removed:'), h('ul', null, d.removed.map((r) => h('li', null, r.text, h('div', { class: 'muted' }, r.reason))))] : null];
    case 'answer': return [pre(d.answer),
      d.claims.length ? table(['claim', 'cites'], d.claims.map((c) => [c.text, h('div', null, c.turn_ids.map((t) => turnChip(t)))])) : null,
      d.removed.length ? table(['removed', 'reason'], d.removed.map((c) => [c.text, c.reason])) : null,
      d.meter ? [h('div', { class: 'label' }, 'Calls and tokens for this answer:'), meterView(d.meter)] : null];
    case 'meter': return meterView(d);
    case 'saver': return kv([['mode', d.mode], ['decision', d.reason], ['not saved yet', `${plural(d.unsaved_exchanges, 'exchange')}, ~${d.unsaved_tokens} tokens`],
      ['save job', d.job_id]]);
    case 'logged': return kv([['turn', d.turn_id], ['answer record', d.answer_id], ['layer', d.layer]]);
    case 'schedule': return [kv([['policy', d.policy], ['threshold', d.threshold], ['decision', d.reason]]),
      d.signals ? table(['signal', 'value'], Object.entries(d.signals).filter(([k]) => k !== 'user_id').map(([k, v]) => [k.replaceAll('_', ' '), v])) : null];
    case 'light': return h('div', null, d.pending_sessions.map((s) => h('span', { class: 'chip' }, s)));
    case 'extract': return [kv([['session', d.session_id], ['turns', d.turns], ['error', d.error]]),
      (d.proposed || []).length ? table(['op', 'entity', 'text', 'sources'], d.proposed.map((o) => [h('span', { class: 'tag acc' }, o.op), o.entity || '', [o.text || '', o.note_id ? [' ', noteChip(o.note_id)] : null], h('div', null, (o.source_turn_ids || []).map((t) => turnChip(t)))])) : null,
      d.rejected.length ? [h('div', { class: 'label' }, 'Rejected by staging (plain code):'), table(['reason', 'op', 'text'], d.rejected.map((r) => [r.reason, r.op || '', r.text || '']))] : null];
    case 'verify_notes': return table(['note', 'text', 'verdict'], d.notes.map((n) => [noteChip(n.note_id), n.text,
      n.error ? h('span', { class: 'tag bad' }, n.error) : [h('span', { class: `tag ${n.verdict === 'supported' ? 'good' : 'bad'}` }, n.verdict), n.corrected_text ? ` → ${n.corrected_text}` : '']]));
    case 'links': return `${plural(d.links.length, 'episode')}: ` + countBy(d.links, (l) => l.link);
    case 'verify': case 'storylines': case 'pages': case 'skills': case 'core': return [kv([['changes', JSON.stringify(d.changes)], ['errors', (d.errors || []).join('; ')]]),
      (d.rejected || []).length ? table(['rejected', 'op', 'text'], d.rejected.map((r) => [r.reason, r.op || '', r.text || ''])) : null,
      d.body ? [h('div', { class: 'label' }, `Injected context v${d.version}:`), pre(d.body)] : null];
    case 'light_done': case 'deep_done': return pre(JSON.stringify(d.stats, null, 2));
    default: return pre(JSON.stringify(d, null, 2));
  }
}

/* ================================================================== shell: views, sidebar, drawer, notice */

const drawerTimeline = new PipelineView($('#pipeline'), { describe: true });

/** The panel before anything has run: the stages a message will go through. */
function drawerIdle() {
  $('#pipeline-title').textContent = 'Pipeline';
  drawerTimeline.reset('waiting for a message');
}
const VIEW_TITLES = { demo: 'Guided demo', memory: 'Memory', dreaming: 'Dreaming', data: 'Data', eval: 'Evaluation', how: 'How it works' };
const isDemo = () => state.user === SAMPLE_USER;

/** Show this profile's links only (from PROFILE_PAGES). Called on every view change, so nothing can drift. */
function applyProfileChrome() {
  const p = pages();
  $$('.side-link').forEach((a) => { a.hidden = !p.views.includes(a.dataset.view); });
  for (const id of ['#new-chat', '#chats-label', '#chat-list']) $(id).hidden = !p.chats;
}

/** This profile's start page. */
function goHome() {
  if (pages().home === 'chat') renderHero(); else setView(pages().home);
}

function setView(view) {
  if (!pages().views.includes(view)) { goHome(); return; }  // a page this profile does not have
  state.view = view;
  applyProfileChrome();
  $('#profile-tag').hidden = !isDemo();
  $('#app').classList.toggle('demo-mode', isDemo());
  for (const v of VIEWS) $(`#view-${v}`).hidden = v !== view;
  const hash = `#/${view}${view === 'chat' && state.session ? `/${enc(state.session)}` : ''}`;
  if (location.hash !== hash) history.pushState(null, '', hash);  // every page has its own address
  $$('.side-link').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
  $('#chat-actions').hidden = view !== 'chat';
  applyDrawer();
  $('#app').classList.remove('side-open');
  if (view === 'chat') updateChatTitle();
  else $('#view-title').textContent = VIEW_TITLES[view];
  if (view === 'demo') renderDemo();
  else if (view === 'memory') renderMemory();
  else if (view === 'dreaming') renderDreaming();
  else if (view === 'data') renderData();
  else if (view === 'eval') renderEval();
  else if (view === 'how') renderHow();
  renderChatList();
}

/* ================================================================== routing: #/memory, #/chat/<id>, #/doc/<id>, … */

function parseRoute() {
  const m = location.hash.match(/^#\/([a-z]+)(?:\/(.+))?$/);
  return m ? { view: m[1], id: m[2] ? decodeURIComponent(m[2]) : null } : { view: null, id: null };
}

async function applyRoute() {
  const { view, id } = parseRoute();
  if (view === 'chat' && id) { if (id !== state.session) await openChat(id); return; }
  if (view === 'doc' && id) { const s = state.sessions.find((x) => x.id === id); if (s) await openDocument(s); else goHome(); return; }
  if (view === 'chat' && pages().chats) { if (state.view !== 'chat' || state.session) renderHero(); return; }
  if (view !== state.view || !VIEWS.includes(view)) setView(view);  // setView sends pages this profile lacks home
}
window.addEventListener('hashchange', applyRoute);

/** Hide or show the sidebar (remembered). On phones it slides over the page instead. */
function setSidebar(hidden) {
  $('#app').classList.toggle('side-hidden', hidden);
  store.set('am.sideHidden', hidden ? '1' : '0');
}

function setDrawer(open) {
  if (open && !drawerTimeline.events.length && !state.busy) drawerIdle();
  state.drawer = open;
  store.set('am.drawer', open ? '1' : '0');
  applyDrawer();
}

/** The pipeline panel belongs to the chat: other pages have their own pipelines inline. */
function applyDrawer() {
  const shown = state.drawer && state.view === 'chat';
  $('#drawer').hidden = !shown;
  $('#app').classList.toggle('with-drawer', shown);
  $('#toggle-pipeline').classList.toggle('on', state.drawer);
}

function showNotice() {
  const r = state.ready;
  const box = $('#notice');
  if (!r) { box.className = 'notice'; box.replaceChildren('Cannot reach the server.'); box.hidden = false; return; }
  if (r.missing_credentials?.length) {
    box.className = 'notice';
    box.replaceChildren(...nodes(h('b', null, `${r.missing_credentials.join(', ')} is not set on the server, so model calls will fail. `),
      'Add it to ', h('code', null, '.env'), ' in the project folder and restart ', h('code', null, 'uv run agent-memory serve'), ' from that folder (the server reads ', h('code', null, '.env'), ' from the folder it starts in; its terminal names it), or restart with ',
      h('code', null, '--llm offline'), ' to try everything with the stub model.'));
    box.hidden = false;
  } else if (r.llm === 'offline') {
    box.className = 'notice info';
    box.replaceChildren(...nodes(h('b', null, 'Offline stub model. '), 'Every step runs for real, but answers come from simple rules, not a language model. For real answers put ',
      h('code', null, 'OPENAI_API_KEY'), ' in ', h('code', null, '.env'), ' and run ', h('code', null, 'uv run agent-memory serve'), ' (without ', h('code', null, '--llm offline'), '). ',
      h('button', { class: 'btn ghost small', onclick: () => { store.set('am.hideOffline', '1'); box.hidden = true; } }, 'Got it')));
    box.hidden = store.get('am.hideOffline') === '1';
  } else box.hidden = true;
}

const PROFILE_DETAIL = {
  [REAL_USER]: 'Your own memory. Chat, add notes and documents, and see what it remembers.',
  [SAMPLE_USER]: 'Kalki\'s sample conversations, the guided demo and the evaluation results.',
};

/** The profile button at the bottom left, and its menu: your own memory, or the demo. */
async function loadUsers() {
  const p = PROFILES.find((x) => x.id === state.user);
  $('#profile-button').replaceChildren(h('span', { class: `avatar ${p.cls}` }, p.label.slice(0, 1)),
    h('span', { class: 'who' }, h('b', null, p.label), h('span', null, p.hint)), icon('chevron'));
  $('#profile-menu').replaceChildren(h('div', { class: 'pm-title' }, 'Profile'), ...PROFILES.map((x) => h('button', {
    class: `pm-item ${x.id === state.user ? 'active' : ''}`, role: 'menuitemradio', 'aria-checked': String(x.id === state.user),
    onclick: () => { $('#profile-menu').hidden = true; if (x.id !== state.user) switchUser(x.id); },
  }, h('span', { class: `avatar ${x.cls}` }, x.label.slice(0, 1)), h('span', { class: 'who' }, h('b', null, x.label), h('span', null, PROFILE_DETAIL[x.id])),
  x.id === state.user ? icon('check') : null)));
}

async function switchUser(id) {
  state.user = id;
  store.set('am.user', id);
  state.session = null;
  state.sessions = [];
  drawerIdle();
  loadUsers();
  goHome();  // the new profile's page at once, not after the chat list loads
  await refreshChats();
}

/* ================================================================== chats */

async function refreshChats() {
  try {
    const sessions = await api(userPath('/sessions?limit=500'));
    state.sessions = sessions.items.slice().sort((a, b) => (b.last_at || b.started_at || '').localeCompare(a.last_at || a.started_at || ''));
  } catch (err) { state.sessions = []; toast(err.message, true); }
  renderChatList();
  if (state.view === 'chat') updateChatTitle();
}

function renderChatList() {
  const list = $('#chat-list');
  if (!state.sessions.length) { list.replaceChildren(h('li', { class: 'empty' }, 'No chats yet')); return; }
  list.replaceChildren(...state.sessions.map((s) => h('li', { class: s.id === state.session && state.view === 'chat' ? 'active' : '' },
    h('button', { class: 'chat-title', title: `${s.title || s.id}\n${s.id} · ${plural(s.turns, 'turn')}`, onclick: () => openChat(s.id) },
      s.kind === 'document' ? [icon('book'), ' '] : null, s.title || 'Empty chat',
      h('span', { class: 'chat-meta' }, `${(s.started_at || '').slice(0, 10)} · ${s.kind === 'document' ? 'added to memory' : plural(s.turns, 'turn')}`)),
    h('button', { class: 'icon-btn del', 'aria-label': `Delete chat ${s.title || s.id}`, title: 'Delete chat and what memory learned from it', onclick: (e) => { e.stopPropagation(); deleteChat(s); } }, icon('trash')))));
}

function updateChatTitle() {
  const s = state.sessions.find((x) => x.id === state.session);
  $('#view-title').textContent = state.session ? (s?.title || 'New chat') : 'New chat';
  if (!state.session) { $('#context-meter').hidden = true; $('#compact').hidden = true; }
}

const kTok = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

/** Context usage of the open session, like the context indicator in Claude's apps. */
/* Idle notice: after the provider's prompt cache has likely expired (no message for its lifetime),
   the next message re-sends the whole prefix (instructions, skills, injected context, session) at full price. */
let idleCache = null;

function fmtIdle(seconds) {
  const m = Math.floor(seconds / 60), hrs = Math.floor(m / 60), days = Math.floor(hrs / 24);
  return days ? `${days}d ${hrs % 24}h` : hrs ? `${hrs}h ${m % 60}m` : `${m}m`;
}

function renderIdle() {
  const el = $('#idle-notice');
  if (!el) return;
  const c = idleCache;
  const idle = c && c.idle_seconds != null ? c.idle_seconds + (Date.now() - c.fetchedAt) / 1000 : null;
  if (!state.session || idle == null || idle < c.ttl_seconds) { el.hidden = true; return; }
  el.replaceChildren(icon('info'), `Idle ${fmtIdle(idle)}. The prompt cache has likely expired, so your next message will re-cache about ${kTokens(c.prefix_tokens)} tokens.`);
  el.title = `Cached prompt prefixes live about ${Math.round(c.ttl_seconds / 60)} minutes unused (AGENT_MEMORY_CACHE_TTL_SECONDS). Instructions, skills, injected context and this chat are sent again at the full input price, then cached again.`;
  el.hidden = false;
}
setInterval(() => { renderIdle(); recheckPendingSave(); }, 30000);

function showContext(ctx, cache) {
  idleCache = cache ? { ...cache, fetchedAt: Date.now() } : null;
  renderIdle();
  const meter = $('#context-meter');
  if (!ctx || !state.session) { meter.hidden = true; $('#compact').hidden = true; return; }
  const share = ctx.tokens / ctx.budget_tokens;
  meter.className = `ctx ${share > 0.8 ? 'high' : ''}`;
  meter.replaceChildren(h('span', { class: 'bar' }, h('div', { style: { width: `${Math.min(100, share * 100)}%` } })), `${kTok(ctx.tokens)} / ${kTok(ctx.budget_tokens)}`);
  const what = ctx.thread ? `The current topic (${ctx.thread})` : 'This session';
  meter.title = `${what} adds about ${ctx.tokens} tokens to the next prompt (${ctx.verbatim_turns} turns verbatim`
    + (ctx.summarised_turns ? `, plus a summary of ${ctx.summarised_turns} earlier turns` : '') + `). Above ${ctx.budget_tokens}, older turns are compacted automatically`
    + (ctx.thread ? '; each topic of this chat is compacted on its own.' : '.');
  meter.hidden = false;
  $('#compact').hidden = ctx.verbatim_turns <= 2;
  $('#composer-hint').textContent = share > 0.8 ? 'Context almost full: older turns will be compacted on the next message.' : '';
}

async function compactNow() {
  if (!state.session || state.busy) return;
  setBusy(true);
  try {
    const r = await api(userPath(`/sessions/${enc(state.session)}/compact`), { method: 'POST', body: { keep_turns: 2 } });
    toast(r.compacted ? `Compacted: ${r.detail}` : r.detail, false);
    if (r.compacted) await openChat(state.session);
  } catch (err) { toast(err.message, true); } finally { setBusy(false); }
}

/** Where the summary takes over, like Claude's "conversation compacted" marker. */
function compactionDivider(c) {
  const what = c.thread ? `Topic ${c.thread} compacted` : 'Conversation compacted';
  return h('div', { class: 'compact-divider', 'data-thread': c.thread || null },
    h('div', { class: 'line' }, icon('compress'), `${what} · ${plural(c.summarised_turn_ids.length, 'earlier turn')} summarised (v${c.version})`),
    h('details', null, h('summary', null, c.thread
      ? `When this topic is current, the model sees this summary instead of its turns above. They stay in the transcript and stay citable.`
      : 'The model now sees this summary instead of the turns above. They stay in the transcript and stay citable.'), pre(c.summary)));
}

/* Where a chat moves to another topic thread: "New topic" or "Back to" an earlier one. */
function topicDivider(id, title, back) {
  return h('div', { class: 'topic-divider', 'data-thread': id },
    h('div', { class: 'line' }, `${back ? 'Back to' : 'New topic'} ${id}${title ? ` · ${title}` : ''}`));
}

function renderHero() {
  if (!pages().chats) { setView(pages().home); return; }
  state.session = null;
  const sample = state.user === SAMPLE_USER;
  const ideas = sample
    ? [['When is the Atlas launch now?', 'a fact that changed'], ['When does my daughter start school, and where?', 'two hops through the graph'],
      ['Can you suggest a quick dinner recipe?', 'a standing preference'], ["What's my sister's name?", 'never said: it should decline']]
    : [['What do you remember about me?', 'from your past chats'], ['What did we talk about last time?', 'recent sessions'],
      ['I prefer morning meetings, before 11am.', 'tell it something to remember'], ['What should I keep in mind this week?', 'plans and commitments']];
  $('#messages').replaceChildren(h('div', { class: 'hero' },
    h('h2', null, sample ? 'Ask Kalki\'s agent anything' : 'What can I help with?'),
    h('p', null, sample ? 'Demo profile: Kalki\'s sample conversations. If memory is empty, open the guided demo and load them first.' : 'Answers come from your memory, with citations to the exact source. What you say is saved to memory in batches (or ask it to remember something right away); use + to add notes or documents.'),
    h('div', { class: 'suggestions' }, ideas.map(([q, hint]) => h('button', { class: 'suggestion', onclick: () => { $('#message-input').value = q; send(); } }, h('b', null, q), h('span', null, hint)))),
    sample ? h('button', { class: 'demo-card', onclick: () => setView('demo') }, icon('spark'),
      h('span', null, h('b', null, 'Guided demo. '), 'Load the sample conversations (or your own), build memory, and watch ten steps run through the pipeline.')) : null));
  setView('chat');
}

async function openChat(id) {
  if (!pages().chats) { goHome(); return; }
  const summary = state.sessions.find((x) => x.id === id);
  if (summary?.kind === 'document') return openDocument(summary);
  state.session = id;
  setView('chat');
  const box = $('#messages');
  box.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
  try {
    const [s, answers] = await Promise.all([api(userPath(`/sessions/${enc(id)}`)), api(userPath('/answers?limit=500'))]);
    const answerFor = Object.fromEntries(answers.items.filter((a) => a.turn_id).map((a) => [a.turn_id, a.id]));
    box.replaceChildren();
    showContext(s.context, s.cache);
    const summaries = s.compactions?.length ? s.compactions : s.compaction ? [s.compaction] : [];  // one per topic thread
    const dividerAfter = Object.fromEntries(summaries.map((c) => [c.summarised_turn_ids.at(-1), c]));
    const hydrate = [];
    let lastUser = null;
    const threadOf = {};
    const titles = {};
    for (const th of s.threads || []) { titles[th.id] = th.title; for (const id of th.turn_ids) threadOf[id] = th.id; }
    const seen = new Set();
    let thread = null;
    for (const t of s.transcript) {
      if (t.role === 'user') {
        const here = threadOf[t.id];
        if ((s.threads || []).length > 1 && here && thread && here !== thread) box.append(topicDivider(here, titles[here], seen.has(here)));
        if (here) { seen.add(here); thread = here; }
        box.append(userTurn(t.content));
        lastUser = t.id;
        if (dividerAfter[t.id]) box.append(compactionDivider(dividerAfter[t.id]));
        continue;
      }
      const answerId = lastUser && answerFor[lastUser];
      const bot = botTurn({ text: t.content });
      box.append(bot.el);
      if (answerId) hydrate.push([bot, answerId]);
      lastUser = null;
      if (dividerAfter[t.id]) box.append(compactionDivider(dividerAfter[t.id]));
    }
    if (!s.transcript.length) box.append(h('p', { class: 'muted', style: { textAlign: 'center', marginTop: '20vh' } }, 'Empty chat. Say something.'));
    box.scrollTop = box.scrollHeight;
    for (const [bot, answerId] of hydrate) {  // citations and pipelines of past answers, loaded after the text
      try { bot.fill(fromTrace(await api(userPath(`/answers/${enc(answerId)}`)))); } catch { /* the plain text stays */ }
    }
    const tools = [...box.querySelectorAll('.bot-tools')].at(-1);
    if (s.memory && state.session === id) memoryAfterReply(s.memory, tools);  // not saved yet, or a save running
  } catch (err) { box.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

/** A note or document added to memory: shown as a document; typing starts a new chat. */
async function openDocument(summary) {
  if (!pages().chats) { goHome(); return; }
  state.session = null;
  setView('chat');
  history.replaceState(null, '', `#/doc/${enc(summary.id)}`);
  $('#view-title').textContent = summary.title || 'Document';
  const box = $('#messages');
  try {
    const s = await api(userPath(`/sessions/${enc(summary.id)}`));
    box.replaceChildren(h('div', { class: 'doc-view' },
      h('div', { class: 'doc-head' }, icon('book'), h('div', null, h('b', null, summary.title || 'Document'),
        h('div', { class: 'muted small' }, `Added to memory ${fmtTime(s.started_at)} · ${plural(s.turns, 'paragraph')} · each paragraph is a citable turn (${s.id}:t0, :t1, …)`))),
      s.transcript.map((t) => h('p', null, h('span', { class: 'chip turn', title: t.id }, `t${t.idx}`), ' ', t.content)),
      h('p', { class: 'muted small' }, 'Ask about it below: answers cite these paragraphs. Delete it from the sidebar to make memory forget it.')));
  } catch (err) { box.replaceChildren(h('p', { class: 'muted' }, err.message)); }
  renderChatList();
}

function fromTrace(t) {
  return { id: t.id, answer: t.answer, abstained: !!t.record?.abstained, claims: t.claims.map((c) => ({ text: c.text, turn_ids: c.turn_ids })),
    removed: t.removed, sources: Object.fromEntries(t.claims.flatMap((c) => c.sources.map((s) => [s.id, s]))), pipeline: t.pipeline,
    meter: t.record?.meter };
}

function userTurn(text) {
  return h('div', { class: 'turn user' }, h('div', { class: 'bubble' }, text));
}

/** An assistant turn; returns {el, status(text), fill(answer)}. */
function botTurn({ text, pending, user = state.user } = {}) {
  const body = h('div', { class: 'bot' });
  const el = h('div', { class: 'turn bot-turn' }, h('div', { class: 'bot-avatar' }, icon('bot')), body);
  const status = (label) => body.replaceChildren(h('div', { class: 'status-line', title: 'Show the pipeline', onclick: () => setDrawer(true) }, h('span', { class: 'spinner' }), label + '…'));
  if (pending) status(pending); else body.replaceChildren(h('div', { class: 'text' }, text));
  const fill = (a) => body.replaceChildren(...nodes(answerView(a, user)));
  return { el, status, fill };
}

function answerView(a, user = state.user) {
  const refs = [];
  const num = (id) => { let i = refs.indexOf(id); if (i < 0) { refs.push(id); i = refs.length - 1; } return i + 1; };
  const parts = [];
  let rest = a.answer;
  for (const c of a.claims || []) {
    const at = rest.indexOf(c.text);
    if (at < 0) continue;
    if (at) parts.push(rest.slice(0, at));
    parts.push(h('span', { class: 'claim', title: 'A claim about past conversations' }, c.text));
    for (const id of c.turn_ids) parts.push(h('sup', { class: 'ref', title: id, onclick: (e) => showTurns([id], e, user) }, num(id)));
    rest = rest.slice(at + c.text.length);
  }
  parts.push(rest);
  for (const c of a.claims || []) c.turn_ids.forEach(num);
  const sources = h('div', { class: 'sources', hidden: true });
  const removed = h('div', { class: 'removed-list', hidden: true }, (a.removed || []).map((c) => h('div', { class: 'removed-item' }, h('s', null, c.text), h('span', { class: 'why' }, c.reason || 'no supporting turn'))));
  const cost = a.meter?.requests != null ? h('div', { class: 'meter-list', hidden: true }, meterView(a.meter)) : null;
  const loadSources = async () => {
    if (sources.dataset.loaded) return;
    sources.dataset.loaded = '1';
    let byId = a.sources || {};
    if (refs.some((id) => !byId[id])) {
      try { byId = { ...byId, ...Object.fromEntries((await api(userPath(`/turns?ids=${enc(refs.join(','))}`, user))).map((t) => [t.id, t])) }; } catch { /* show ids only */ }
    }
    sources.replaceChildren(...nodes(refs.map((id, i) => {
      const t = byId[id];
      return h('div', { class: 'source' }, h('span', { class: 'num' }, i + 1), h('div', null,
        h('div', { class: 'meta' }, `${id}${t ? ` · ${t.role} · ${fmtTime(t.ts)}` : ''}`), h('div', null, t ? t.content : '(not found: forgotten?)')));
    })));
  };
  const showPipeline = async () => {
    setDrawer(true);
    let events = a.pipeline;
    if (!events && a.id) { try { events = (await api(userPath(`/answers/${enc(a.id)}`, user))).pipeline; } catch { events = []; } }
    $('#pipeline-title').textContent = a.id ? `Answer ${a.id}` : 'Answer';
    if (events?.length) drawerTimeline.showAll(events, 'stored'); else drawerTimeline.reset('no pipeline recorded');
  };
  return [
    h('div', { class: 'text' }, parts),
    h('div', { class: 'bot-tools' },
      a.abstained ? h('span', { class: 'pill warn' }, icon('alert'), 'No supporting memory: declined') : null,
      refs.length ? h('button', { class: 'pill', onclick: () => { sources.hidden = !sources.hidden; loadSources(); } }, icon('book'), plural(refs.length, 'source')) : null,
      (a.removed || []).length ? h('button', { class: 'pill bad', onclick: () => { removed.hidden = !removed.hidden; } }, `${a.removed.length} removed by provenance check`) : null,
      h('button', { class: 'pill', onclick: showPipeline, title: 'Every step this answer went through' }, icon('flow'), 'Pipeline'),
      cost ? h('button', { class: 'pill meter-pill', title: 'Model calls and tokens for this answer (what you waited for). Click for each step.',
        onclick: () => { cost.hidden = !cost.hidden; } }, icon('chart'), meterText(a.meter)) : null,
      h('button', { class: 'pill', title: 'Copy', 'aria-label': 'Copy answer', onclick: () => { navigator.clipboard?.writeText(a.answer); toast('Copied'); } }, icon('copy'))),
    sources, removed, cost];
}

function newChat() {
  renderHero();
  $('#message-input').focus();
}

async function createSession(user = state.user, sessionId = null, startedAt = null) {
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15);
  return api(userPath('/sessions', user), { method: 'POST', body: { session_id: sessionId || `chat-${stamp}-${Math.random().toString(36).slice(2, 6)}`, started_at: startedAt } });
}

async function send(event) {
  event?.preventDefault();
  const input = $('#message-input');
  const content = input.value.trim();
  if (!content || state.busy) return;
  setBusy(true);
  const box = $('#messages');
  try {
    if (!state.session) {
      const s = await createSession();
      state.session = s.id;
      history.replaceState(null, '', `#/chat/${enc(s.id)}`);  // the new chat gets its own address
      if (box.querySelector('.hero, .doc-view')) box.replaceChildren();
      await refreshChats();
      updateChatTitle();
    }
    box.append(userTurn(content));
    const bot = botTurn({ pending: 'Starting' });
    box.append(bot.el);
    input.value = '';
    autoGrow();
    box.scrollTop = box.scrollHeight;
    $('#pipeline-title').textContent = 'Pipeline (live)';
    drawerTimeline.reset('running');
    const result = await streamPost(userPath(`/sessions/${enc(state.session)}/messages/stream`), { content }, (step) => {
      drawerTimeline.add(step);
      bot.status(NEXT_HINT[step.step] || step.title);
      box.scrollTop = box.scrollHeight;
    });
    drawerTimeline.finish('done');
    bot.fill({ ...result.answer, pipeline: drawerTimeline.events.slice() });
    memoryAfterReply(result.memory, bot.el.querySelector('.bot-tools'));
    const detail = await api(userPath(`/sessions/${enc(state.session)}`));
    showContext(detail.context, detail.cache);
    const th = result.thread;
    const now = th && (th.label?.thread || th.thread);
    if (th && th.previous && now && now !== th.previous) {
      const title = (detail.threads || []).find((x) => x.id === now)?.title;
      const back = th.label?.moved ? th.label.change === 'return' : th.decision === 'return';
      box.insertBefore(topicDivider(now, title, back), bot.el.previousElementSibling);
    }
    if (result.compaction?.compacted_now) {
      box.insertBefore(compactionDivider(detail.compaction), box.lastElementChild.previousElementSibling);
      toast('The session was compacted: older turns are now a cited summary.');
    }
    box.scrollTop = box.scrollHeight;
  } catch (err) {
    drawerTimeline.fail(err.message);
    box.querySelector('.status-line')?.closest('.bot-turn')?.remove();
    box.append(h('div', { class: 'notice' }, `Error: ${err.message}`));
  } finally {
    setBusy(false);
    refreshChats();
  }
}

/* Saving to memory is batched by the server's memory saver: after a reply the chat shows what is
   not saved yet (with Save now), or the background save the reply started. "Save now" and the demo
   profile run the light pass right away (and the deep pass when due), one update at a time. */
let memoryQueue = Promise.resolve();

function costText(meter) {
  const spent = (meter?.input_tokens || 0) + (meter?.output_tokens || 0);
  return meter?.requests ? ` · ${plural(meter.requests, 'call')}${spent ? `, ${kTokens(spent)} tokens` : ''}` : '';
}

/* A chat left idle is saved by the server's sweep: once that time has passed, ask the server
   again, so "not saved yet" turns into the save's result without a reload. */
let pendingRecheck = null;

async function recheckPendingSave() {
  const p = pendingRecheck;
  if (!p || Date.now() < p.at) return;
  pendingRecheck = null;
  if (state.session !== p.sessionId || !p.where.isConnected) return;
  try { memoryAfterReply((await api(userPath(`/sessions/${enc(p.sessionId)}`))).memory, p.where, p.sessionId); } catch { /* the pill stays */ }
}

function memoryAfterReply(mem, where, sessionId = state.session) {
  pendingRecheck = null;
  if (!mem || !where) return;
  for (const old of document.querySelectorAll('#messages .mem-pending')) old.remove();  // only the latest reply says what is pending
  if (mem.saving && mem.job_id) { watchSave(mem.job_id, where); return; }
  if (!mem.unsaved_turns) return;
  const pending = h('span', { class: 'pill mem-pending', title: mem.reason || 'Saved to memory in a batch: after 8 exchanges, when the chat goes idle, or when you move to another chat.' },
    icon('brain'), `${plural(mem.unsaved_exchanges, 'exchange')} not saved to memory yet`);
  const now = h('button', { class: 'pill mem-pending save-now', title: 'Save this chat to memory now (one model call)',
    onclick: () => { pending.remove(); now.remove(); rememberAfterReply(sessionId, where); } }, 'Save now');
  where.append(pending, now);
  if (mem.idle_save_in_seconds != null) pendingRecheck = { sessionId, where, at: Date.now() + (mem.idle_save_in_seconds + 5) * 1000 };
}

async function watchSave(jobId, where) {
  const pill = h('span', { class: 'pill mem', title: 'This chat is being saved to memory in the background' }, h('span', { class: 'spinner' }), 'Saving to memory…');
  where.append(pill);
  for (let i = 0; i < 600; i += 1) {
    await sleep(1500);
    let job;
    try { job = await api(`/jobs/${enc(jobId)}`); } catch { break; }
    if (job.status === 'succeeded') {
      pill.replaceChildren(icon('brain'), memoryLine(job.result.runs) + costText(job.result.meter));
      pill.title = `Saved in the background${job.result.meter ? ` (${meterText(job.result.meter)})` : ''}.`;
      return;
    }
    if (job.status === 'failed') { pill.replaceChildren(icon('alert'), 'Memory update failed'); pill.title = job.error || ''; return; }
  }
  pill.replaceChildren(icon('alert'), 'Memory update: no result yet');
}

function memoryLine(runs) {
  const t = { added: 0, superseded: 0, confirmed: 0, retracted: 0, conflicts: 0, relations: 0 };
  for (const r of runs) for (const k of Object.keys(t)) t[k] += r[k] || 0;
  const parts = [t.added && `+${plural(t.added, 'note')}`, t.superseded && `${t.superseded} updated`, t.confirmed && `${t.confirmed} confirmed`,
    t.retracted && `${t.retracted} retracted`, t.conflicts && plural(t.conflicts, 'conflict'), t.relations && plural(t.relations, 'link')].filter(Boolean);
  const deep = runs.some((r) => r.kind === 'deep') ? ' · deep pass ran' : '';
  return (parts.length ? `Remembered: ${parts.join(', ')}` : 'Nothing new to remember') + deep;
}

function rememberAfterReply(sessionId, where, user = state.user) {
  const pill = h('button', { class: 'pill mem', title: 'Updating memory from this message' }, h('span', { class: 'spinner' }), 'Updating memory…');
  where?.append(pill);
  memoryQueue = memoryQueue.then(async () => {
    const events = [];
    try {
      const r = await streamPost(userPath(`/sessions/${enc(sessionId)}/end/stream`, user), { dream: 'auto' }, (e) => events.push(e));
      const cost = costText(r.meter);
      pill.replaceChildren(icon('brain'), memoryLine(r.runs) + cost);
      pill.title = `What memory learned from this exchange${cost ? `, and what the update cost (${meterText(r.meter)})` : ''}. Click to see the dreaming pipeline.`;
      pill.onclick = () => { setDrawer(true); $('#pipeline-title').textContent = 'Memory update'; drawerTimeline.showAll(events, 'memory updated'); };
    } catch (err) {
      pill.replaceChildren(icon('alert'), 'Memory update failed');
      pill.title = err.message;
    }
  });
  return memoryQueue;
}

async function deleteChat(s) {
  let preview = null;
  try { preview = await api(`${userPath(`/sessions/${enc(s.id)}`)}?dry_run=true`, { method: 'DELETE' }); } catch (err) { toast(err.message, true); return; }
  const counts = Object.entries(preview).filter(([k, v]) => k !== 'dry_run' && v).map(([k, v]) => `${v} ${k.replaceAll('_', ' ')}`).join(', ');
  const ok = await confirmDialog('Delete this chat?', [h('p', null, h('b', null, s.title || s.id)),
    h('p', { class: 'muted' }, 'Memory forgets it too: the transcript and everything derived from it are deleted. This cannot be undone.'),
    h('p', { class: 'small' }, `Will delete: ${counts || 'nothing else'}.`)], { confirm: 'Delete', danger: true });
  if (!ok) return;
  try {
    await api(`${userPath(`/sessions/${enc(s.id)}`)}?dry_run=false`, { method: 'DELETE' });
    toast('Chat deleted and forgotten');
    if (state.session === s.id) renderHero();
    await refreshChats();
  } catch (err) { toast(err.message, true); }
}

const MEMORY_SAMPLES = {
  [SAMPLE_USER]: [
    { title: 'Kalki\'s travel plan', text: 'Lisbon trip: 12 to 19 June, flying TAP from Mumbai with a stop in Frankfurt.\n\nHotel: Casa do Alfama, two rooms, breakfast included.\n\nPriya wants to see the Oceanarium; Kalki wants a day trip to Sintra.' },
    { title: 'Biscuit\'s care notes', text: 'Biscuit eats twice a day, 120 g of puppy food each time.\n\nNext vaccination is due on 5 May at Happy Paws clinic.\n\nBiscuit is scared of thunderstorms; keep the radio on.' },
  ],
};

function openModal(title, ...content) {
  const modal = $('#modal');
  const close = () => { modal.hidden = true; };
  $('.modal-card', modal).replaceChildren(...nodes(h('h3', null, title), content));
  modal.hidden = false;
  modal.onclick = (e) => { if (e.target === modal) close(); };
  return close;
}

/** Add notes, a document or past conversations to memory from the chat: stored, then dreamed at once. */
function addToMemory() {
  if (state.busy) return;
  const title = h('input', { type: 'text', class: 'input-line', placeholder: 'Title (optional)' });
  const text = h('textarea', { class: 'input', rows: 9, placeholder: 'Paste notes, an email, a document… Each paragraph becomes a citable piece of memory.\nA JSON list of conversations ([{"session_id", "turns": [...]}]) is loaded as past conversations.' });
  const file = h('input', { type: 'file', accept: '.txt,.md,.json,text/plain,application/json', onchange: async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    text.value = await f.text();
    if (!title.value) title.value = f.name.replace(/\.[^.]+$/, '');
  } });
  const samples = (MEMORY_SAMPLES[state.user] || []).map((s) => h('button', { class: 'btn ghost small', onclick: () => { title.value = s.title; text.value = s.text; } }, s.title));
  if (isDemo()) samples.push(h('button', { class: 'btn ghost small', onclick: async () => { title.value = 'Kalki\'s past conversations'; text.value = await (await fetch('sample-data.json')).text(); } }, 'Kalki\'s six past conversations (JSON)'));
  const close = openModal('Add to memory',
    h('p', { class: 'muted small' }, `It goes into ${isDemo() ? 'the demo profile (Kalki)' : 'your profile'}: searchable at once, and dreaming extracts notes and graph links from it right away.`),
    samples.length ? h('div', { class: 'row' }, h('span', { class: 'muted small' }, 'Try a sample:'), samples) : null,
    title, text, h('div', { class: 'row' }, file),
    h('div', { class: 'actions' }, h('button', { class: 'btn ghost', onclick: () => close() }, 'Cancel'),
      h('button', { class: 'btn', onclick: async () => { if (!text.value.trim()) { toast('Nothing to add yet', true); return; } close(); await ingestIntoMemory(title.value.trim(), text.value); } }, 'Add to memory')));
  text.focus();
}

async function ingestIntoMemory(title, text) {
  setBusy(true);
  setDrawer(true);
  $('#pipeline-title').textContent = 'Adding to memory';
  drawerTimeline.reset('storing', 'dream');
  const box = $('#messages');
  try {
    let sessionIds = [];
    let label = title;
    let parsed = null;
    try { parsed = JSON.parse(text); } catch { /* plain text */ }
    if (parsed && (Array.isArray(parsed) || parsed.sessions)) {
      const stamp = Date.now().toString(36);
      const sessions = (Array.isArray(parsed) ? parsed : parsed.sessions).map((s, i) => ({ ...s, user_id: state.user, session_id: s.session_id || `import-${stamp}-${i + 1}` }));
      await api('/ingest', { method: 'POST', body: { sessions } });
      sessionIds = sessions.map((s) => s.session_id);
      label = title || plural(sessions.length, 'past conversation');
    } else {
      const doc = await api(userPath('/memory'), { method: 'POST', body: { text, title: title || null } });
      sessionIds = [doc.session_id];
      label = doc.title;
    }
    const r = await streamPost(userPath('/dream/stream'), { mode: 'light', session_ids: sessionIds }, (e) => drawerTimeline.add(e));
    drawerTimeline.finish('added');
    if (box.querySelector('.hero')) box.replaceChildren();
    box.append(h('div', { class: 'memory-card' }, icon('brain'), h('div', null, h('b', null, `Added to memory: ${label}`),
      h('div', { class: 'muted small' }, `${memoryLine(r.runs)}. Ask about it now; answers will cite it.`))));
    box.scrollTop = box.scrollHeight;
    toast('Added to memory');
  } catch (err) {
    drawerTimeline.fail(err.message);
    toast(err.message, true);
  } finally {
    setBusy(false);
    refreshChats();
  }
}

function setBusy(busy) {
  state.busy = busy;
  $('#send').disabled = busy;
  $('#compact').disabled = busy;
  $$('[data-busy]').forEach((b) => { b.disabled = busy; });
}

function autoGrow() {
  const t = $('#message-input');
  t.style.height = 'auto';
  t.style.height = `${Math.min(220, t.scrollHeight)}px`;
}

/* ================================================================== guided demo (demo profile only) */

const demo = { session: null, session2: null, trySession: null, status: {}, outputs: {}, source: 'sample', custom: '' };
const SAMPLE_PREVIEW_DATE = '2026-04-10T09:00:00';

/** Stream one call into a demo step: the pipeline fills in right there, stage by stage. */
async function demoStream(out, path, body) {
  const el = h('div', { class: 'pipe' });
  out.append(el);
  const view = new PipelineView(el);
  view.reset('running');
  try {
    const result = await streamPost(userPath(path, SAMPLE_USER), body, (e) => view.add(e));
    view.finish('done');
    return result;
  } catch (err) { view.fail(err.message); throw err; }
}

/** After a demo message, memory updates right away; its dreaming pipeline is shown too. */
async function demoRemember(out, sessionId) {
  out.append(h('p', { class: 'label' }, 'Memory update from this message (the scheduler decides what runs):'));
  const r = await demoStream(out, `/sessions/${enc(sessionId)}/end/stream`, { dream: 'auto' });
  out.append(h('p', { class: 'result' }, memoryLine(r.runs)));
  return r;
}

async function demoAsk(out, sessionId, question) {
  out.append(h('div', { class: 'q' }, question));
  const slot = h('div', { class: 'turn bot-turn' }, h('div', { class: 'bot-avatar' }, icon('bot')), h('div', { class: 'bot' }, h('div', { class: 'status-line' }, h('span', { class: 'spinner' }), 'Running the pipeline…')));
  out.append(slot);
  const r = await demoStream(out, `/sessions/${enc(sessionId)}/messages/stream`, { content: question });
  $('.bot', slot).replaceChildren(...nodes(answerView({ ...r.answer }, SAMPLE_USER)));
  return r;
}

const askSession = async (key, startedAt) => demo[key] || (demo[key] = (await createSession(SAMPLE_USER, `kalki-chat-${Date.now().toString(36)}`, startedAt)).id);

function parseSessions(text) {
  let sessions = JSON.parse(text);
  if (!Array.isArray(sessions)) sessions = sessions.sessions || [sessions];
  const stamp = Date.now().toString(36);
  return sessions.map((s, i) => ({ ...s, user_id: SAMPLE_USER, session_id: s.session_id || `custom-${stamp}-${i + 1}` }));
}

const DEMO_STEPS = [
  {
    title: 'Load past conversations',
    text: 'Start from Kalki\'s six sample conversations (a new puppy, a work launch that moved, a daughter starting school, a rule about units, a vet visit, a trip), or paste your own.',
    watch: 'Ingestion only appends transcripts. Nothing is understood yet: there are no notes until dreaming runs.',
    controls() {
      const custom = h('textarea', { class: 'input', rows: 7, placeholder: '[{"session_id": "s1", "started_at": "2026-05-01T10:00:00", "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}]' }, demo.custom);
      custom.addEventListener('input', () => { demo.custom = custom.value; });
      const box = h('div', { class: 'custom-box', hidden: demo.source !== 'custom' },
        h('p', { class: 'muted small' }, 'A JSON list of sessions. They load into the demo profile only. Steps 4–10 ask about the sample conversations; with your own data, ask your own questions under "Try it yourself" at the bottom.'),
        h('div', { class: 'row' }, h('input', { type: 'file', accept: '.json,application/json', onchange: async (e) => { const f = e.target.files[0]; if (f) { custom.value = await f.text(); demo.custom = custom.value; } } }),
          h('button', { class: 'btn ghost small', onclick: async () => { custom.value = await (await fetch('sample-data.json')).text(); demo.custom = custom.value; } }, 'Start from the sample as a template')),
        custom);
      const pick = (value) => { demo.source = value; box.hidden = value !== 'custom'; };
      return h('div', { class: 'source-pick' },
        h('label', null, h('input', { type: 'radio', name: 'demo-source', checked: demo.source === 'sample', onchange: () => pick('sample') }), ' Kalki\'s sample conversations'),
        h('label', null, h('input', { type: 'radio', name: 'demo-source', checked: demo.source === 'custom', onchange: () => pick('custom') }), ' My own conversations'),
        box);
    },
    async run(out) {
      const sessions = demo.source === 'custom' ? parseSessions(demo.custom || '[]') : await (await fetch('sample-data.json')).json();
      if (!sessions.length) throw new Error('paste at least one session');
      const r = await api('/ingest', { method: 'POST', body: { sessions } });
      out.append(h('p', null, `${r.sessions_added} new sessions, ${r.turns_added} new turns (running it again adds nothing: ingestion is idempotent).`),
        table(['session', 'date', 'first message'], sessions.map((s) => [s.session_id, (s.started_at || '').slice(0, 10), short(s.turns[0]?.content || '', 120)])));
    },
  },
  {
    title: 'Let the Dreaming agent build memory',
    text: 'The light pass reads each session, oldest first, and proposes notes and graph relations; plain code checks every proposal. The deep pass verifies notes against the transcript, writes wiki pages, learns skills and compiles the injected context.',
    watch: 'In Extract, the card for kalki-4 supersedes the Atlas note (February 28 becomes March 15). The Injected card holds the briefing every future prompt starts with.',
    async run(out) {
      const r = await demoStream(out, '/dream/stream', { mode: 'deep' });
      out.append(h('p', { class: 'result' }, r.runs.map((run) => `${run.kind} pass: ${statsLine(run)}`).join(' · ')));
    },
  },
  {
    title: 'Look at what memory holds',
    text: 'Notes are atomic facts that cite their source turns. Old values are kept as history, not deleted.',
    watch: 'Struck-through notes were superseded or retracted. Click a note id to see its sources and version history.',
    async run(out) {
      const [notes, core] = await Promise.all([api(userPath('/notes?status=all&limit=200', SAMPLE_USER)), api(userPath('/core', SAMPLE_USER)).catch(() => null)]);
      out.append(table(['note', 'entity', 'text', 'state', 'sources'], notes.items.map((n) => [noteChip(n.id, SAMPLE_USER), n.entity, n.text, statusTags(n), h('div', null, n.source_turn_ids.map((t) => turnChip(t, SAMPLE_USER)))]),
        (i) => ({ class: notes.items[i].status === 'active' ? '' : 'inactive' })));
      if (core) out.append(h('div', { class: 'label' }, `Injected context, version ${core.version}:`), pre(core.body));
    },
  },
  {
    title: 'Ask about a fact that changed',
    text: 'A new chat, dated 10 April 2026. The launch date changed in the fourth conversation.',
    watch: 'The answer should give March 15 and cite kalki-4, not the old February 28. The Fuse card lists both notes, the old one marked superseded.',
    async run(out) { await demoAsk(out, await askSession('session', SAMPLE_PREVIEW_DATE), 'When is the Atlas launch now?'); },
  },
  {
    title: 'A question that needs two hops',
    text: 'The question says "my daughter", but the turn with the answer only says "Priya".',
    watch: 'In the Search card, the graph signal links user → daughter → Priya → kindergarten. That is how the right turn is found without shared words.',
    async run(out) { await demoAsk(out, await askSession('session', SAMPLE_PREVIEW_DATE), 'When does my daughter start school, and where?'); },
  },
  {
    title: 'A preference it should apply unasked',
    text: 'Kalki said in January to never suggest recipes with meat, and doesn\'t mention it now.',
    watch: 'The suggestion should be vegetarian, citing the January turn. The Prompt card shows the injected context that carries standing preferences into every prompt.',
    async run(out) { await demoAsk(out, await askSession('session', SAMPLE_PREVIEW_DATE), 'Can you suggest a quick dinner recipe for tonight?'); },
  },
  {
    title: 'Something never said',
    text: 'Kalki never mentioned a sister.',
    watch: 'The agent should decline instead of guessing: every fact about the past must cite a turn, and there is none to cite.',
    async run(out) { await demoAsk(out, await askSession('session', SAMPLE_PREVIEW_DATE), "What's my sister's name?"); },
  },
  {
    title: 'Tell it something new: memory updates right away',
    text: 'A new fact arrives in the chat. After the reply, memory updates from it: the scheduler runs the light pass, and the deep pass when it is due.',
    watch: 'The Schedule card shows memory debt against the learned threshold. Extract picks up the new date and supersedes the September note.',
    async run(out) {
      const session = await askSession('session', SAMPLE_PREVIEW_DATE);
      await demoAsk(out, session, "Update: Priya's first day of kindergarten moved to August 28.");
      await demoRemember(out, session);
    },
  },
  {
    title: 'A new chat remembers it',
    text: 'Two days later, a fresh chat.',
    watch: 'The answer should say August 28 and cite the turn from the previous step: memory carried across sessions.',
    async run(out) { await demoAsk(out, await askSession('session2', '2026-04-12T09:00:00'), 'When does Priya start kindergarten?'); },
  },
  {
    title: 'Forget a conversation',
    text: 'Kalki asks to delete the March 20 chat about the vet visit. Forgetting cascades: notes, graph relations, pages and injected context built on it go too.',
    watch: 'A dry run first lists what would be deleted. Afterwards the agent no longer knows Biscuit\'s weight.',
    async run(out) {
      const path = userPath('/sessions/kalki-5', SAMPLE_USER);
      const dry = await api(`${path}?dry_run=true`, { method: 'DELETE' });
      out.append(h('p', { class: 'label' }, 'Dry run:'), table(['layer', 'would delete'], Object.entries(dry).filter(([k]) => k !== 'dry_run').map(([k, v]) => [k.replaceAll('_', ' '), v])));
      await api(`${path}?dry_run=false`, { method: 'DELETE' });
      out.append(h('p', { class: 'result' }, 'Deleted.'));
      await demoAsk(out, await askSession('session2', '2026-04-12T09:00:00'), 'How much does Biscuit weigh?');
    },
  },
];

function renderDemo() {
  const page = $('#view-demo');
  const runAll = async () => {
    for (let i = 0; i < DEMO_STEPS.length; i++) {
      if (demo.status[i] === 'done') continue;
      if (!(await runDemoStep(i))) break;
      await sleep(250);
    }
  };
  const reset = async () => {
    const ok = await confirmDialog('Reset the demo?', h('p', null, 'This forgets everything in the demo profile (Kalki): transcripts, notes, graph, pages, skills and answers. Your own profile is not touched.'), { confirm: 'Reset', danger: true });
    if (!ok) return;
    try { await api(`${userPath('', SAMPLE_USER)}?dry_run=false`, { method: 'DELETE' }); } catch (err) { toast(err.message, true); return; }
    Object.assign(demo, { session: null, session2: null, trySession: null, status: {}, outputs: {} });
    toast('Demo reset');
    await refreshChats();
    renderDemo();
  };
  // ask anything: the answer, its pipeline, then the memory update from it
  const tryInput = h('input', { type: 'text', class: 'try-input', placeholder: 'Ask a question, or tell it something new…' });
  const tryOut = demo.outputs.try || (demo.outputs.try = h('div', { class: 'demo-out' }));
  const ready = h('div', { class: 'muted small' });
  const tryAsk = async (q = tryInput.value.trim()) => {
    if (!q || state.busy) return;
    tryInput.value = '';
    setBusy(true);
    tryOut.replaceChildren();
    try {
      const session = await askSession('trySession', null);
      await demoAsk(tryOut, session, q);
      await demoRemember(tryOut, session);
    } catch (err) { tryOut.append(h('div', { class: 'notice' }, err.message)); } finally { setBusy(false); refreshChats(); }
  };
  const quickStart = async () => { if (await runDemoStep(0)) await runDemoStep(1); checkReady(); };
  const checkReady = async () => {
    try {
      const s = await api(userPath('/stats', SAMPLE_USER));
      ready.replaceChildren(...nodes(s.notes ? `Kalki's memory: ${plural(s.sessions, 'conversation')}, ${plural(s.notes, 'note')}.`
        : [h('b', null, 'Memory is empty. '), 'Load Kalki\'s conversations and build memory first: ',
          h('button', { class: 'btn small', 'data-busy': true, onclick: quickStart }, 'Load and build memory'), ' (steps 1 and 2 below).']));
      setBusy(state.busy);
    } catch { /* stats are a nicety */ }
  };
  tryInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') tryAsk(); });
  const examples = ['When is the Atlas launch now?', 'When does my daughter start school?', 'Suggest a dinner recipe for tonight.', 'Biscuit now weighs 7 kg.'];
  page.replaceChildren(h('div', { class: 'page-inner' },
    h('div', { class: 'card ask-card' },
      h('h3', null, 'Ask Kalki\'s memory'),
      h('p', { class: 'muted' }, 'Type a question, or tell it something new, and watch it go through the pipeline: the answer with its citations, every stage that produced it, then what memory learned from it. ',
        state.ready?.llm === 'offline' ? h('b', null, 'With the offline stub model the flow is real but the answers are crude.') : null),
      ready,
      h('div', { class: 'row' }, tryInput, h('button', { class: 'btn', 'data-busy': true, onclick: () => tryAsk() }, 'Send')),
      h('div', { class: 'row' }, h('span', { class: 'muted small' }, 'Try:'), examples.map((q) => h('button', { class: 'btn ghost small', 'data-busy': true, onclick: () => tryAsk(q) }, q))),
      tryOut),
    h('div', { class: 'demo-head' }, h('h3', { style: { margin: '0', flex: '1' } }, 'Guided walkthrough: ten steps'),
      h('button', { class: 'btn', 'data-busy': true, onclick: runAll }, icon('play'), 'Run all steps'),
      h('button', { class: 'btn ghost', 'data-busy': true, onclick: reset }, 'Reset demo')),
    DEMO_STEPS.map((step, i) => {
      const out = demo.outputs[i] || (demo.outputs[i] = h('div', { class: 'demo-out' }));
      return h('div', { class: `demo-step ${demo.status[i] || ''}`, id: `demo-step-${i}` },
        h('div', { class: 'n' }, demo.status[i] === 'done' ? icon('check') : i + 1),
        h('div', { style: { minWidth: '0' } }, h('h3', null, step.title), h('p', null, step.text), h('div', { class: 'watch' }, h('b', null, 'Watch for: '), step.watch),
          step.controls ? step.controls() : null,
          h('button', { class: 'btn ghost small run-step', 'data-busy': true, onclick: () => runDemoStep(i) }, icon('play'), demo.status[i] === 'done' ? 'Run again' : 'Run this step'), out));
    })));
  checkReady();
  setBusy(state.busy);
}

async function runDemoStep(i) {
  if (state.busy) return false;
  const out = demo.outputs[i];
  out.replaceChildren();
  demo.status[i] = 'running';
  const card = $(`#demo-step-${i}`);
  card?.classList.remove('done', 'failed');
  card?.classList.add('running');
  card?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  setBusy(true);
  let ok = true;
  try {
    await DEMO_STEPS[i].run(out);
    demo.status[i] = 'done';
  } catch (err) {
    demo.status[i] = 'failed';
    out.append(h('div', { class: 'notice' }, `Failed: ${err.message}`));
    ok = false;
  } finally {
    setBusy(false);
    const c = $(`#demo-step-${i}`);
    if (c) {
      c.classList.remove('running');
      c.classList.add(demo.status[i]);
      $('.n', c).replaceChildren(...nodes(demo.status[i] === 'done' ? icon('check') : String(i + 1)));
      $('.run-step', c)?.replaceChildren(icon('play'), demo.status[i] === 'done' ? 'Run again' : 'Run this step');
    }
    refreshChats();
  }
  return ok;
}

/* ================================================================== memory page */

async function renderMemory() {
  const page = $('#view-memory');
  const tabs = [['core', 'Injected context'], ['notes', 'Notes'], ['graph', 'Graph'], ['pages', 'Pages'], ['storylines', 'Storylines'], ['skills', 'Skills']];
  const body = h('div', null, h('p', { class: 'muted' }, 'Loading…'));
  const stats = h('span', { class: 'muted small' });
  page.replaceChildren(h('div', { class: 'page-inner' },
    h('p', { class: 'page-intro' }, `What the agent knows about ${state.user}, layer by layer. Everything here is written by dreaming and cites the transcript.`),
    h('div', { class: 'row' }, h('div', { class: 'tabs' }, tabs.map(([k, label]) => h('button', { class: state.memTab === k ? 'active' : '', onclick: () => { state.memTab = k; renderMemory(); } }, label))), stats),
    body));
  try {
    const s = await api(userPath('/stats'));
    stats.textContent = `${plural(s.sessions, 'session')} · ${plural(s.turns, 'turn')} · ${plural(s.notes, 'note')} · ${plural(s.pages, 'page')} · ${plural(s.answers, 'answer')}`;
    const view = { core: memCore, notes: memNotes, graph: memGraph, pages: memPages, storylines: memStorylines, skills: memSkills }[state.memTab];
    body.replaceChildren(...nodes(await view()));
  } catch (err) { body.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

async function memCore() {
  let core = null;
  try { core = await api(userPath('/core')); } catch { /* 404 before the first deep pass */ }
  if (!core) return h('div', { class: 'card' }, h('h3', null, 'Not compiled yet'), h('p', { class: 'muted' }, 'The deep pass of dreaming compiles it. Run dreaming from the Dreaming page, or end a chat with "Dream: light + deep".'));
  return h('div', { class: 'card' }, h('h3', null, `Injected context · version ${core.version}`),
    h('p', { class: 'muted' }, 'The only memory the agent sees without searching: the second block of every prompt, kept within its token budget and cached until dreaming changes it.'),
    pre(core.body), h('div', null, h('span', { class: 'muted' }, 'Built from notes: '), core.source_note_ids.map((id) => noteChip(id))),
    h('div', { class: 'muted small' }, `run ${core.run_id || '—'} · ${fmtTime(core.updated_at)}`));
}

async function memNotes() {
  const notes = await api(userPath(`/notes?status=${state.notesAll ? 'all' : 'active'}&limit=1000`));
  const filter = h('input', { type: 'text', placeholder: 'Filter notes…', oninput: () => draw() });
  const holder = h('div');
  const draw = () => {
    const q = filter.value.toLowerCase();
    const items = notes.items.filter((n) => !q || `${n.entity} ${n.text}`.toLowerCase().includes(q));
    holder.replaceChildren(table(['id', 'entity', 'kind', 'text', 'state', 'event date', 'sources', 'reads'],
      items.map((n) => [h('span', { class: 'mono' }, n.id), n.entity, n.kind, n.text, statusTags(n), n.event_date || '', h('div', null, n.source_turn_ids.map((t) => turnChip(t))), n.access_count]),
      (i) => ({ class: `click ${items[i].status === 'active' ? '' : 'inactive'}`, onclick: (e) => { if (!e.target.closest('.chip')) showNote(items[i].id, e); } })));
  };
  draw();
  return h('div', { class: 'card' }, h('div', { class: 'row' }, filter,
    h('label', null, h('input', { type: 'checkbox', checked: state.notesAll, onchange: (e) => { state.notesAll = e.target.checked; renderMemory(); } }), ' include superseded and retracted'),
    h('span', { class: 'muted small' }, plural(notes.total, 'note'))), holder);
}

async function memGraph() {
  const g = await api(userPath('/graph?status=all'));
  if (!g.relations.length) return h('div', { class: 'card' }, h('p', { class: 'muted' }, 'No graph yet. The light pass of dreaming extracts entities and relations.'));
  const byId = new Map();
  for (const e of g.entities) byId.set(e.id, { id: e.id, label: e.name, literal: false });
  for (const r of g.relations) {
    if (!byId.has(r.subject_id)) byId.set(r.subject_id, { id: r.subject_id, label: r.subject, literal: false });
    const oid = r.object_id || `lit:${r.object}`;
    if (!byId.has(oid)) byId.set(oid, { id: oid, label: r.object, literal: !r.object_id });
  }
  const list = [...byId.values()];
  const edges = g.relations.map((r) => ({ r, s: byId.get(r.subject_id), t: byId.get(r.object_id || `lit:${r.object}`) }));
  layout(list, edges, 900, 540);
  const side = h('div', { class: 'card' }, h('h3', null, 'Relations'), h('p', { class: 'muted' }, 'Click an entity. Dashed edges are retired (superseded or retracted) but kept as history.'));
  const NS = 'http://www.w3.org/2000/svg';
  const s = (tag, attrs, ...kids) => { const el = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); el.append(...kids); return el; };
  const svg = s('svg', { viewBox: '0 0 900 540', role: 'img', 'aria-label': 'Memory graph of entities and relations' });
  const showEntity = (node) => {
    svg.querySelectorAll('.node').forEach((el) => el.classList.toggle('selected', el.dataset.id === node.id));
    side.replaceChildren(...nodes(h('h3', null, node.label), node.literal ? h('p', { class: 'muted' }, 'A value, not an entity') : null,
      h('ul', null, edges.filter((e) => e.s === node || e.t === node).map(({ r }) => h('li', { class: r.status === 'active' ? '' : 'muted' }, `${r.subject} ${r.predicate.replaceAll('_', ' ')} ${r.object}`,
        r.status !== 'active' ? ` (${r.status})` : '', ' ', r.note_id ? noteChip(r.note_id) : null, (r.source_turn_ids || []).map((t) => turnChip(t)))))));
  };
  for (const { r, s: a, t: b } of edges) {
    svg.append(s('line', { class: `edge${r.status === 'active' ? '' : ' retired'}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y }));
    svg.append(s('text', { class: 'edge-label', x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 4, 'text-anchor': 'middle' }, r.predicate.replaceAll('_', ' ')));
  }
  for (const n of list) {
    const g2 = s('g', { class: `node${n.literal ? ' literal' : ''}`, transform: `translate(${n.x},${n.y})` }, s('circle', { r: n.literal ? 5 : 8 }), s('text', { x: 11, y: 4 }, short(n.label, 28)));
    g2.dataset.id = n.id;
    g2.addEventListener('click', () => showEntity(n));
    svg.append(g2);
  }
  return h('div', { class: 'graph-wrap' }, svg, side);
}

/** Force-directed layout: repulsion between all nodes, springs on edges, gravity to the centre. */
function layout(list, edges, w, ht) {
  list.forEach((n, i) => { const a = (i / list.length) * Math.PI * 2; n.x = w / 2 + Math.cos(a) * 220; n.y = ht / 2 + Math.sin(a) * 170; n.vx = 0; n.vy = 0; });
  for (let step = 0; step < 300; step++) {
    const cool = 1 - step / 300;
    for (const a of list) for (const b of list) {
      if (a === b) continue;
      const dx = a.x - b.x; const dy = a.y - b.y; const d2 = dx * dx + dy * dy + 0.01; const d = Math.sqrt(d2);
      a.vx += (dx / d) * (2400 / d2); a.vy += (dy / d) * (2400 / d2);
    }
    for (const { s: a, t: b } of edges) {
      const dx = b.x - a.x; const dy = b.y - a.y; const d = Math.sqrt(dx * dx + dy * dy) + 0.01; const f = (d - 150) * 0.02;
      a.vx += (dx / d) * f; a.vy += (dy / d) * f; b.vx -= (dx / d) * f; b.vy -= (dy / d) * f;
    }
    for (const n of list) {
      n.vx += (w / 2 - n.x) * 0.004; n.vy += (ht / 2 - n.y) * 0.004;
      n.x += Math.max(-20, Math.min(20, n.vx)) * cool; n.y += Math.max(-20, Math.min(20, n.vy)) * cool;
      n.vx *= 0.6; n.vy *= 0.6;
      n.x = Math.max(30, Math.min(w - 150, n.x)); n.y = Math.max(20, Math.min(ht - 20, n.y));
    }
  }
}

async function memPages() {
  const pages = await api(userPath('/pages'));
  if (!pages.length) return h('div', { class: 'card' }, h('p', { class: 'muted' }, 'No pages yet. The deep pass writes one page per entity with two or more notes.'));
  return pages.map((p) => h('div', { class: 'card' }, h('h3', null, p.title), h('div', { class: 'muted small' }, `version ${p.version} · ${fmtTime(p.updated_at)} · from `, p.source_note_ids.map((id) => noteChip(id))),
    h('div', { style: { whiteSpace: 'pre-wrap', marginTop: '8px' } }, linkNotes(p.body))));
}

/* Episodes (one per topic of a session) linked across sessions into storylines by the deep pass. */
async function memStorylines() {
  const d = await api(userPath('/storylines'));
  const episode = (e) => h('li', { class: 'episode', 'data-episode': e.id },
    h('span', { class: 'mono muted' }, `${(e.date || '').slice(0, 10) || 'undated'} · ${e.id} `), e.title || '(untitled)',
    h('span', { class: 'muted small' }, ` · ${e.session_id} ${e.thread} · `), e.note_ids.length ? e.note_ids.map((id) => noteChip(id)) : h('span', { class: 'muted small' }, 'no notes'));
  if (!d.storylines.length && !d.unlinked.length) {
    return h('div', { class: 'card' }, h('p', { class: 'muted' }, 'No episodes yet. The light pass records one per topic of each chat (in the same call that extracts notes); the deep pass links episodes on the same topic across chats into storylines.'));
  }
  return [h('p', { class: 'muted' }, 'Each topic of a chat is an episode, named by the light pass. The deep pass links episodes on the same topic across chats by embedding similarity (no model call), so a topic that comes back reads as one story on its wiki page.'),
    ...d.storylines.map((st) => h('div', { class: 'card storyline', 'data-storyline': st.id },
      h('h3', null, `${st.id} · ${st.title}`, ' ', h('span', { class: 'tag' }, plural(st.episodes.length, 'episode'))),
      st.entities.length ? h('div', { class: 'muted small' }, `entities: ${st.entities.join(', ')}`) : null,
      h('ul', { class: 'episodes' }, st.episodes.map(episode)))),
    d.unlinked.length ? h('div', { class: 'card' }, h('h3', null, 'Not in a storyline'),
      h('p', { class: 'muted small' }, 'Linked by the next deep pass, or nothing from them was remembered.'), h('ul', { class: 'episodes' }, d.unlinked.map(episode))) : null];
}

function linkNotes(text) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(/\[(N\d+(?:,\s*N\d+)*)\]/g)) {
    out.push(text.slice(last, m.index));
    m[1].split(/,\s*/).forEach((id) => out.push(noteChip(id)));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

async function memSkills() {
  const [mine, builtin] = await Promise.all([api(userPath('/skills?all=true')), api('/skills')]);
  const learned = mine.filter((k) => k.user_id !== '*' && k.origin !== 'seed');
  const decide = async (k, verb) => {
    try { await api(userPath(`/skills/${enc(k.id)}/${verb}`), { method: 'POST', body: {} }); toast(`Skill ${verb}d`); renderMemory(); } catch (err) { toast(err.message, true); }
  };
  const card = (k) => h('div', { class: 'card' },
    h('h3', null, k.name, ' ', h('span', { class: `tag ${k.status === 'active' ? 'good' : k.status === 'proposed' ? 'warn' : 'bad'}` }, k.status), ' ', h('span', { class: 'tag' }, `${k.origin} · v${k.version}`)),
    h('p', null, k.description), pre(k.body),
    k.source_note_ids.length ? h('div', null, h('span', { class: 'muted' }, 'Learned from: '), k.source_note_ids.map((id) => noteChip(id))) : null,
    Object.keys(k.gate_report || {}).length ? h('details', null, h('summary', null, 'Gate report'), pre(JSON.stringify(k.gate_report, null, 2))) : null,
    k.status === 'proposed' ? h('div', { class: 'row' }, h('button', { class: 'btn small', onclick: () => decide(k, 'approve') }, 'Approve'), h('button', { class: 'btn small danger', onclick: () => decide(k, 'reject') }, 'Reject')) : null);
  return [h('h3', null, 'Learned for this user'),
    learned.length ? learned.map(card) : h('p', { class: 'muted' }, 'None yet. The deep pass proposes skills from rule and preference notes; a gate (replay A/B by default) decides whether they go live.'),
    h('h3', null, 'Built-in'), builtin.map(card)];
}

/* ================================================================== dreaming page */

/* A scheduled deep pass sent to the Batch API (AGENT_MEMORY_DEEP_BATCH_API): waiting, or the latest outcome. */
function batchNote(d) {
  const latest = (d.batches || [])[0];
  if (!d.batch_api && !latest) return '';
  if (latest && latest.status === 'submitted') {
    return h('p', { class: 'small batch-note', 'data-batch': latest.status },
      h('span', { class: 'tag warn' }, 'waiting'), ` Deep pass sent to the Batch API ${fmtTime(latest.submitted_at)}: `
      + `${plural(latest.notes, 'note')} to verify at batch price. It finishes when the results are back (within 24 h)`
      + (latest.checked_at ? `; last checked ${fmtTime(latest.checked_at)} (${latest.detail || 'pending'}).` : '.'));
  }
  const last = latest ? ` Last batch: ${latest.status}${latest.finished_at ? ' ' + fmtTime(latest.finished_at) : ''}`
    + (latest.status === 'failed' && latest.detail ? ` (${latest.detail})` : '') + '.' : '';
  return h('p', { class: 'muted small batch-note', 'data-batch': latest ? latest.status : 'none' },
    'Scheduled deep passes verify notes through the Batch API (about half price, results within 24 h).' + last);
}

async function renderDreaming() {
  const page = $('#view-dreaming');
  const pipeEl = h('div', { class: 'pipe' });
  const timeline = new PipelineView(pipeEl);
  timeline.reset('press Run dreaming', 'dream');
  const schedCard = h('div', { class: 'card' }, h('p', { class: 'muted' }, 'Loading…'));
  const history = h('div');
  const loadSched = async () => {
    try {
      const d = await api(userPath('/dream/runs'));
      const debt = d.signals.debt;
      schedCard.replaceChildren(...nodes(h('h3', null, 'Scheduler'),
        kv([['policy', d.policy], ['deep pass at debt', d.threshold.toFixed(2) + (d.state ? ' (learned)' : ' (default)')], ['memory debt now', debt]]),
        h('div', { class: 'meter' }, h('div', { style: { width: `${Math.min(100, (debt / d.threshold) * 100)}%`, background: debt >= d.threshold ? 'var(--warn)' : 'var(--accent)' } })),
        table(['signal', 'value'], [['sessions waiting for the light pass', d.signals.pending_sessions], ['sessions since the last deep pass', d.signals.sessions_since_deep],
          ['unconfirmed notes (×0.5)', d.signals.unconfirmed_notes], ['notes changed since the deep pass (×0.1)', d.signals.notes_changed_since_deep]]),
        h('p', { class: 'muted small' }, `If a session ended now: light ${d.next_decision.light ? 'yes' : 'no'}, deep ${d.next_decision.deep ? 'yes' : 'no'} (${d.next_decision.reason}).`),
        d.estimate ? h('p', { class: 'muted small' }, `Running both passes now would send about ${d.estimate.input_tokens.toLocaleString()} input tokens`
          + ` (${plural(d.estimate.light.sessions, 'session')} to extract, ${plural(d.estimate.deep.notes_to_verify, 'note')} to verify, ${plural(d.estimate.deep.pages_to_rebuild, 'page')} to rebuild; outputs extra). `
          + (d.estimate.token_budget_per_pass ? `Budget: ${d.estimate.token_budget_per_pass.toLocaleString()} tokens per pass.` : 'No token budget set.')) : '',
        batchNote(d)));
      history.replaceChildren(d.runs.length ? table(['run', 'finished', 'result'], d.runs.map((r) => [h('span', { class: 'mono' }, r.id), r.finished_at ? fmtTime(r.finished_at) : h('span', { class: 'tag warn' }, 'interrupted'), statsLine(r.stats)]))
        : h('p', { class: 'muted' }, 'No runs yet.'));
    } catch (err) { schedCard.replaceChildren(h('p', { class: 'muted' }, err.message)); }
  };
  const run = async () => {
    setBusy(true);
    timeline.reset('', 'dream');
    try {
      const r = await streamPost(userPath('/dream/stream'), { mode: 'deep' }, (e) => timeline.add(e));
      timeline.finish();
      toast(r.runs.length ? `Dreaming finished: ${r.runs.map((x) => x.kind).join(' + ')}` : 'Nothing to do');
    } catch (err) { timeline.fail(err.message); } finally { setBusy(false); loadSched(); }
  };
  page.replaceChildren(h('div', { class: 'page-inner' },
    h('p', { class: 'page-intro' }, `Dreaming turns ${isDemo() ? 'Kalki\'s' : 'your'} transcripts into memory between sessions. The light pass runs after every session; the deep pass runs when memory debt reaches a threshold the scheduler learns.`),
    h('div', { class: 'cols' },
      h('div', null, schedCard,
        h('div', { class: 'card' }, h('h3', null, 'Run dreaming now'),
          h('p', { class: 'muted small' }, 'Normally this runs by itself when a chat ends. This runs both passes now: the light pass extracts notes from sessions not yet processed; the deep pass verifies notes against the transcripts, rebuilds pages, learns skills and recompiles the injected context.'),
          h('div', { class: 'row' }, h('button', { class: 'btn', 'data-busy': true, onclick: run }, icon('play'), 'Run dreaming'))),
        h('div', { class: 'card' }, h('h3', null, 'Run history'), history)),
      h('div', { class: 'card' }, h('h3', null, 'Live run'), pipeEl))));
  setBusy(state.busy);
  loadSched();
}

/* ================================================================== data page */

async function renderData() {
  const page = $('#view-data');
  const text = h('textarea', { class: 'input', rows: 9, placeholder: 'Paste sessions JSON here…' });
  const result = h('span', { class: 'muted small' });
  const target = h('select');
  const forgetOut = h('div');
  const realBtn = h('button', { class: 'btn small danger', disabled: true }, 'Forget');
  const ingest = async () => {
    let sessions;
    try { sessions = JSON.parse(text.value); } catch (err) { toast(`Not valid JSON: ${err.message}`, true); return; }
    if (!Array.isArray(sessions)) sessions = sessions.sessions || [sessions];
    sessions = sessions.map((s) => ({ ...s, user_id: state.user }));  // always into the current profile
    try {
      const r = await api('/ingest', { method: 'POST', body: { sessions } });
      result.textContent = `${r.sessions_added} new sessions, ${r.turns_added} new turns (${r.sessions_seen} seen).`;
      await loadUsers();
      await refreshChats();
      toast('Ingested. Run dreaming to turn the transcripts into memory.');
    } catch (err) { toast(err.message, true); }
  };
  const forget = async (dryRun) => {
    const path = target.value ? userPath(`/sessions/${enc(target.value)}`) : userPath();
    if (!dryRun && !(await confirmDialog('Forget permanently?', h('p', null, target.value ? `Session ${target.value} and everything derived from it.` : `Everything about ${state.user}.`), { confirm: 'Forget', danger: true }))) return;
    try {
      const r = await api(`${path}?dry_run=${dryRun}`, { method: 'DELETE' });
      forgetOut.replaceChildren(h('p', null, dryRun ? 'Dry run: nothing deleted yet. This would remove:' : 'Deleted:'),
        table(['layer', 'count'], Object.entries(r).filter(([k]) => k !== 'dry_run').map(([k, v]) => [k.replaceAll('_', ' '), v])));
      realBtn.disabled = !dryRun;
      if (!dryRun) { toast('Forgotten'); await loadUsers(); await refreshChats(); renderData(); }
    } catch (err) { toast(err.message, true); }
  };
  realBtn.addEventListener('click', () => forget(false));
  target.addEventListener('change', () => { realBtn.disabled = true; forgetOut.replaceChildren(); });
  const r = state.ready || {};
  page.replaceChildren(h('div', { class: 'page-inner' }, h('div', { class: 'cols-2' },
    h('div', { class: 'card' }, h('h3', null, 'Load past conversations'),
      h('p', { class: 'muted small' }, `Loads into ${isDemo() ? 'the demo profile (Kalki)' : 'your profile'} only. A JSON list of sessions: `,
        h('code', null, '[{"session_id", "started_at", "turns": [{"role", "content"}]}]'), '. Loading is idempotent.'),
      h('div', { class: 'row' },
        isDemo() ? h('button', { class: 'btn ghost small', onclick: async () => { text.value = await (await fetch('sample-data.json')).text(); } }, 'Kalki\'s sample conversations') : null,
        h('input', { type: 'file', accept: '.json,application/json', onchange: async (e) => { const f = e.target.files[0]; if (f) text.value = await f.text(); } })),
      text, h('div', { class: 'row' }, h('button', { class: 'btn', onclick: ingest }, 'Ingest'), result)),
    h('div', { class: 'card' }, h('h3', null, 'Forget'),
      h('p', { class: 'muted small' }, 'Deletes transcripts and everything derived from them: notes, graph relations, pages, injected-context versions, skills, answer records, compaction summaries and vectors. A dry run shows the effect first.'),
      h('div', { class: 'row' }, target, h('button', { class: 'btn ghost small', onclick: () => forget(true) }, 'Dry run'), realBtn), forgetOut),
    h('div', { class: 'card' }, h('h3', null, 'Server'),
      kv([['status', r.status], ['model backend', r.llm], ['model', r.model], ['embedder', r.embedder], ['missing keys', (r.missing_credentials || []).join(', ') || 'none']]),
      h('p', null, h('a', { href: '/docs', target: '_blank' }, 'API docs (Swagger)'), ' · ', h('a', { href: '/redoc', target: '_blank' }, 'ReDoc'))))));
  try {
    const sessions = await api(userPath('/sessions?limit=500'));
    target.replaceChildren(h('option', { value: '' }, isDemo() ? 'everything in the demo profile' : 'everything in your profile'), ...sessions.items.map((s) => h('option', { value: s.id }, `${s.id}${s.title ? ' · ' + short(s.title, 40) : ''}`)));
  } catch (err) { toast(err.message, true); }
}

/* ================================================================== evaluation page (demo profile) */

const SYSTEM_INFO = {
  'no-memory': 'the question alone: what general knowledge gets right',
  'full-context': 'the whole history in the prompt (oldest dropped beyond 120k tokens)',
  'rag-turns': 'the 20 most similar raw messages by embeddings: plain vector RAG',
  ours: 'this system: dreaming, notes, graph, injected context, hybrid retrieval, provenance checks',
  mem0: 'Mem0, open source, run here with the same model and judge',
  'ours-no-dreaming': 'ours without dreaming: retrieval over raw messages only',
  'ours-no-graph': 'ours without the memory graph',
  'ours-bm25': 'ours with keyword search only (no vectors)',
  'ours-no-skills': 'ours without skills',
  'ours-no-verify': 'ours without the grounding check',
};
const fmtTokens = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));

async function renderEval() {
  const page = $('#view-eval');
  const runBox = h('div', { class: 'card eval-run' }, h('p', { class: 'muted' }, 'Loading…'));
  const sel = h('select');
  const body = h('div', null, h('p', { class: 'muted' }, 'Loading…'));
  const results = [h('div', { class: 'row' }, h('h3', { style: { margin: '0' } }, 'Results'), h('span', { class: 'muted small' }, 'Run'), sel), body];
  page.replaceChildren(h('div', { class: 'page-inner' }, isDemo()
    // demo: what the evaluation is and how it works, then a free practice run, then its results
    ? [h('p', { class: 'page-intro' }, 'How well does this memory answer questions about long chat histories, compared with other designs? Run an open benchmark, then read the results below. Every system answers with the same model and is graded by the same judge.'),
      runBox, evalMethod(), results]
    // yours: the real results first, then the controls to run one
    : [results, runBox]));
  renderRunControls(runBox);
  try {
    const runs = (await api('/eval/runs')).filter((x) => (isDemo() ? x.llm === 'offline' : x.llm !== 'offline'));
    if (!runs.length) {
      sel.hidden = true;
      body.replaceChildren(h('div', { class: 'card' }, h('p', { class: 'muted' }, isDemo()
        ? 'No practice runs yet. Start one above: it is free.'
        : 'No results yet. Real runs need an API key in .env; start with LoCoMo (the cheapest). The free practice runs are in the demo profile.')));
      return;
    }
    const current = store.get('am.evalRun');
    const name = runs.some((x) => x.name === current) ? current : (runs.find((x) => x.running) || runs.at(-1)).name;
    const stateOf = (x) => (x.running ? ' · running' : x.has_results === false ? ' · not finished' : '');
    sel.replaceChildren(...runs.map((x) => h('option', { value: x.name, selected: x.name === name }, `${x.name} · ${x.dataset} · ${x.questions} questions${x.llm === 'offline' ? ' · offline stub' : ''}${stateOf(x)}`)));
    sel.onchange = () => { store.set('am.evalRun', sel.value); renderEval(); };
    const chosen = runs.find((x) => x.name === name);
    if (chosen.running || chosen.has_results === false) { body.replaceChildren(liveView(name)); return; }
    body.replaceChildren(...nodes(evalResults(await api(`/eval/runs/${enc(name)}`))), runLogs(name));
  } catch (err) { body.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

// A run in progress, read from its folder (so runs started on the command line show too): scores so far
// and its logs, refreshed every few seconds until it finishes, then the full results.
function liveView(name) {
  const head = h('div', { class: 'row' }, h('span', { class: 'spinner' }), h('b', null, 'Loading…'));
  const scores = h('div');
  const runLog = h('pre', { class: 'block job-log' });
  const appLog = h('pre', { class: 'block job-log' });
  const box = h('div', { class: 'card eval-live' }, head, scores,
    h('p', { class: 'muted small' }, 'Grading starts once every question is answered, so accuracy so far counts graded answers only. A failed answer is retried on the next run.'),
    h('details', { open: true }, h('summary', null, h('b', null, 'Run log'), h('span', { class: 'muted small' }, ' runs/', name, '/run.log')), runLog),
    h('details', { open: true }, h('summary', null, h('b', null, 'All logs'), h('span', { class: 'muted small' }, ' runs/', name, '/app.log: memory builds, dreaming, progress')), appLog));
  const fill = (pre, lines) => {
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;  // keep following unless the reader scrolled up
    pre.textContent = lines.length ? lines.join('\n') : '(nothing yet)';
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  };
  (async () => {
    for (let first = true; ; first = false) {
      if (!first && !box.isConnected) return;  // left the page or picked another run
      let l;
      try { l = await api(`/eval/runs/${enc(name)}/live`); } catch (err) { head.replaceChildren(icon('alert'), h('b', null, err.message)); return; }
      head.replaceChildren(...(l.running
        ? [h('span', { class: 'spinner' }), h('b', null, 'Running'), h('span', { class: 'muted small' }, `${l.questions} questions · ${l.model} · since ${new Date(l.since).toLocaleTimeString()}`)]
        : [icon('alert'), h('b', null, 'Stopped before finishing'), h('span', { class: 'muted small' }, 'Run the same command again: it resumes where it stopped.')]));
      scores.replaceChildren(table(['system', 'answered', 'failed', 'graded', 'accuracy so far'],
        Object.entries(l.systems).map(([s, v]) => [s, `${v.answered} / ${l.questions}`, v.failed ? h('span', { style: { color: 'var(--bad)' } }, String(v.failed)) : '—',
          v.graded ? `${v.graded} / ${l.questions}` : '—', pct(v.accuracy)])));
      fill(runLog, l.run_log);
      fill(appLog, l.app_log);
      if (!l.running) {
        if (l.has_results && state.view === 'eval' && box.isConnected) renderEval();  // finished: show the full results
        return;
      }
      await sleep(3000);
    }
  })();
  return box;
}

// A finished run's saved logs, below its results.
function runLogs(name) {
  const box = h('details', { class: 'card' }, h('summary', null, h('b', null, 'Logs'), h('span', { class: 'muted small' }, ` saved in runs/${name}/ (run.log, app.log)`)));
  box.addEventListener('toggle', async () => {
    if (!box.open || box.dataset.loaded) return;
    box.dataset.loaded = '1';
    try {
      const l = await api(`/eval/runs/${enc(name)}/live?lines=500`);
      box.append(h('b', null, 'Run log'), h('pre', { class: 'block' }, l.run_log.join('\n') || '(empty)'),
        h('b', null, 'All logs'), h('pre', { class: 'block' }, l.app_log.join('\n') || '(none: this run is older than app.log)'));
    } catch (err) { box.append(h('p', { class: 'muted' }, err.message)); }
  });
  return box;
}

function evalMethod() {
  return h('details', { class: 'card eval-method' }, h('summary', null, h('b', null, 'How the evaluation works')),
    h('div', { class: 'cols-2' },
      h('div', null, h('b', null, 'Benchmarks (open, with marked evidence)'),
        h('ul', null,
          h('li', null, h('b', null, 'LongMemEval'), ' (ICLR 2025, MIT): 500 questions, each with about 48 past chat sessions (115k tokens). Types: single-session facts, preferences, temporal reasoning, updated facts, multi-session, and questions it should decline.'),
          h('li', null, h('b', null, 'LoCoMo'), ' (ACL 2024, CC BY-NC 4.0): 10 long two-person conversations, about 200 questions each: single-hop, multi-hop, temporal, open-domain, and adversarial (never said).'))),
      h('div', null, h('b', null, 'Grading'),
        h('ul', null,
          h('li', null, 'LongMemEval: its official judge prompts and yes/no parse.'),
          h('li', null, 'LoCoMo: Mem0\'s published judge on categories 1–4 (how Mem0 and Zep report), plus LoCoMo\'s token F1, which is stricter.'),
          h('li', null, 'Citations: do the turns an answer cites match the benchmark\'s marked evidence?'),
          h('li', null, 'Paired significance against ours: bootstrap interval and McNemar test.')))),
    h('p', { class: 'muted small' }, 'Systems: ', Object.entries(SYSTEM_INFO).slice(0, 5).map(([k, v]) => [h('b', null, k), ` (${v}); `]), 'plus ablations of ours. Method and caveats: EVAL.md.'));
}

async function renderRunControls(box) {
  let configs = [];
  try { configs = await api('/eval/configs'); } catch (err) { box.replaceChildren(h('p', { class: 'muted' }, err.message)); return; }
  configs = configs.filter((c) => !c.error && (isDemo() ? c.llm === 'offline' : c.llm !== 'offline'));  // demo: free practice runs; yours: real ones
  if (!configs.length) { box.replaceChildren(h('p', { class: 'muted' }, 'No configs for this profile in evals/.')); return; }
  const preferred = (configs.find((c) => c.id === 'locomo-quick') || configs.find((c) => c.id === 'locomo'))?.id;  // the cheapest real run comes first
  const pick = h('select', null, configs.filter((c) => !c.error).map((c) => h('option', { value: c.id, selected: c.id === preferred },
    `${c.id} · ${c.benchmark === 'locomo' ? 'LoCoMo' : 'LongMemEval'} · ${c.n || 'all'} questions · ${c.llm === 'offline' ? 'free (offline stub)' : `${c.model}`}`)));
  const info = h('div');
  const progress = h('div');
  // fewer questions than the config: a quick check (saved as its own run, e.g. locomo-n10)
  const count = h('input', { type: 'number', min: '5', step: '1', class: 'eval-count', title: 'Questions to run (stratified sample; at least one per question type)' });
  const sized = () => { const n = parseInt(count.value, 10); const c = configs.find((x) => x.id === pick.value); return n > 0 && n !== c?.n ? n : null; };
  const request = (c, extra = {}) => ({ config: c.id, ...(sized() ? { n: sized() } : {}), ...extra });
  const describe = () => {
    const c = configs.find((x) => x.id === pick.value);
    if (!c) return;
    count.value = c.n || '';
    info.replaceChildren(...nodes(h('p', { class: 'muted small' }, c.description || ''),
      h('div', { class: 'tags' }, c.systems.map((s) => h('span', { class: `tag ${s === 'ours' ? 'acc' : ''}`, title: SYSTEM_INFO[s] || '' }, s))),
      c.blockers.length ? h('div', { class: 'notice' }, h('b', null, 'Cannot run yet: '), c.blockers.join('; ')) : null));
  };
  pick.addEventListener('change', () => { describe(); progress.replaceChildren(); });
  const planBtn = h('button', { class: 'btn ghost', 'data-busy': true }, 'Plan and estimate');
  const runBtn = h('button', { class: 'btn', 'data-busy': true }, icon('play'), 'Run');
  planBtn.onclick = async () => {
    progress.replaceChildren(h('p', { class: 'muted small' }, 'Planning (the first plan downloads the dataset)…'));
    try { progress.replaceChildren(planView(await api('/eval/plan', { method: 'POST', body: request(configs.find((x) => x.id === pick.value)) }))); } catch (err) { progress.replaceChildren(h('div', { class: 'notice' }, err.message)); }
  };
  runBtn.onclick = async () => {
    const c = configs.find((x) => x.id === pick.value);
    let confirm = false;
    if (c.llm !== 'offline') {
      let estimate = '';
      let questions = sized() || c.n || 'all';
      try { const p = await api('/eval/plan', { method: 'POST', body: request(c) }); questions = p.questions; estimate = `about ${fmtTokens(p.estimated_input_tokens_total)} input tokens plus outputs`; } catch { /* shown on run */ }
      confirm = await confirmDialog('Run with a real model?', [h('p', null, `${c.id} on ${questions} questions calls ${c.model} (judge ${c.grader_model}) for every question and system: ${estimate}. That costs money on your API account.`),
        h('p', { class: 'muted small' }, 'It runs in the background and resumes where it stopped if interrupted.')], { confirm: 'Run it' });
      if (!confirm) return;
    }
    try { followJob(await api('/eval/run', { method: 'POST', body: request(c, { confirm }) }), progress); } catch (err) { progress.replaceChildren(h('div', { class: 'notice' }, err.message)); }
  };
  box.replaceChildren(h('h3', null, isDemo() ? 'Practice run (free)' : 'Run an evaluation'),
    h('p', { class: 'muted small' }, isDemo()
      ? 'Runs the whole pipeline on a small sample with the offline stub model: no key, no cost. The numbers show that every step works, not how good the memory is. Real runs are in your own profile.'
      : 'Runs a benchmark with your model and judge. It costs money: Plan shows the size first, and Run asks before spending.'),
    h('div', { class: 'row' }, pick, h('label', { class: 'muted small' }, 'questions ', count), planBtn, runBtn), info, progress);
  describe();
  setBusy(state.busy);
}

function planView(p) {
  const rows = Object.entries(p.estimated_input_tokens).map(([k, v]) => [k, fmtTokens(v)]);
  return h('div', { class: 'plan' },
    kv([['benchmark', p.benchmark], ['questions', p.questions], ['memories to build', `${p.memories} (${p.benchmark === 'locomo' ? 'one per conversation' : 'one per question'})`],
      ['history per memory', `${fmtTokens(p.history_tokens_per_memory.mean)} tokens`], ['by type', Object.entries(p.by_stratum).map(([k, v]) => `${k} ${v}`).join(', ')],
      ['model / judge', p.llm === 'offline' ? 'offline stub (free)' : `${p.model} / ${p.grader_model}`], ['saved as', `runs/${p.run_name}`]]),
    table(['part', 'estimated input tokens'], [...rows, [h('b', null, 'total'), h('b', null, fmtTokens(p.estimated_input_tokens_total))]]),
    p.blockers.length ? h('div', { class: 'notice' }, p.blockers.join('; ')) : null);
}

async function followJob(job, box) {
  const log = h('pre', { class: 'block job-log' });
  const status = h('div', { class: 'row' }, h('span', { class: 'spinner' }), h('b', null, 'Running'), h('span', { class: 'muted small' }, job.id));
  box.replaceChildren(status, log);
  for (;;) {
    try { job = await api(`/jobs/${enc(job.id)}`); } catch (err) { status.replaceChildren(h('b', null, `Lost track of the job: ${err.message}`)); return; }
    log.textContent = job.progress.slice(-40).join('\n');
    log.scrollTop = log.scrollHeight;
    if (job.status === 'succeeded') {
      status.replaceChildren(icon('check'), h('b', null, 'Done: '), Object.entries(job.result.accuracy).map(([k, v]) => `${k} ${pct(v)}`).join(' · '));
      store.set('am.evalRun', job.result.run);
      toast('Evaluation finished');
      setTimeout(() => { if (state.view === 'eval') renderEval(); }, 1200);
      return;
    }
    if (job.status === 'failed') { status.replaceChildren(icon('alert'), h('b', null, 'Failed: '), job.error); return; }
    await sleep(1500);
  }
}

function evalResults(r) {
  const systems = Object.values(r.systems);
  const strata = [...new Set(systems.flatMap((s) => Object.keys(s.by_type)))].sort();
  const bar = (x) => h('div', { class: 'bar-cell' }, h('div', { class: 'meter' }, h('div', { style: { width: `${(x || 0) * 100}%` } })), pct(x));
  const cfg = r.manifest.config;
  const offline = cfg.llm === 'offline';
  const locomo = cfg.dataset === 'locomo';
  return [
    offline ? h('div', { class: 'notice' }, 'Offline smoke run: the model and the judge are the deterministic stub. These numbers test the pipeline, not memory quality.') : null,
    h('div', { class: 'card' }, h('h3', null, 'Accuracy'),
      h('p', { class: 'muted small' }, `${r.questions} questions from ${r.manifest.dataset.file} (${r.manifest.dataset.revision ? 'revision ' + r.manifest.dataset.revision.slice(0, 10) : 'pinned'}), answer model ${offline ? 'offline stub' : cfg.model}, judge ${offline ? 'offline stub' : cfg.grader_model}. `,
        locomo ? 'The "answerable" column is categories 1–4 with Mem0\'s judge, the subset Mem0 and Zep report.' : ''),
      table(['system', 'accuracy', locomo ? 'categories 1–4' : 'answerable', 'F1', ...strata, 'errors'], systems.map((s) => [h('b', { title: SYSTEM_INFO[s.system] || '' }, s.system), bar(s.accuracy), bar(s.accuracy_answerable),
        s.f1 == null ? '—' : s.f1.toFixed(3), ...strata.map((k) => (s.by_type[k] ? `${pct(s.by_type[k].accuracy)} (${s.by_type[k].n})` : '—')), s.errors]))),
    Object.keys(r.comparisons).length ? h('div', { class: 'card' }, h('h3', null, `Compared with ${r.reference} (paired, same questions)`),
      table(['system', `Δ accuracy (${r.reference} − system)`, '95% bootstrap CI', 'McNemar p', `only ${r.reference} right / only system right`],
        Object.entries(r.comparisons).map(([k, c]) => [k, pct(c.bootstrap.diff), `[${pct(c.bootstrap.low)}, ${pct(c.bootstrap.high)}]`, c.mcnemar.p, `${c.mcnemar.only_a} / ${c.mcnemar.only_b}`]))) : null,
    systems.some((s) => s.citations) ? h('div', { class: 'card' }, h('h3', null, 'Citations (answerable questions)'),
      table(['system', 'answers citing', 'session precision', 'session recall', 'turn precision', 'turn recall'],
        systems.filter((s) => s.citations).map((s) => [s.system, `${s.citations.answers_with_citations}/${s.citations.n}`, pct(s.citations.session_precision), pct(s.citations.session_recall), pct(s.citations.turn_precision), pct(s.citations.turn_recall)]))) : null,
    h('div', { class: 'card' }, h('h3', null, 'Retrieval, latency and tokens per question'),
      table(['system', 'evidence sessions reaching the model', 'latency p50 / p95', 'input tokens (uncached + cached)', 'output tokens', 'cost'],
        systems.map((s) => [s.system, pct(s.retrieval_session_recall), `${fmtMs(s.latency_ms.p50)} / ${fmtMs(s.latency_ms.p95)}`,
          `${s.answer_tokens_per_question.input_tokens || 0} + ${s.answer_tokens_per_question.cache_read_input_tokens || 0}`, s.answer_tokens_per_question.output_tokens || 0,
          s.answer_cost_per_question == null ? '—' : `$${s.answer_cost_per_question.toFixed(4)}`]))),
    Object.keys(r.memory_builds).length ? h('div', { class: 'card' }, h('h3', null, 'Memory builds'),
      table(['build', 'memories', 'time', 'model calls', 'notes / memories', 'cost'], Object.entries(r.memory_builds).map(([k, b]) => [k, b.questions, `${b.seconds_mean} s`,
        b.llm_calls_mean ?? 'not counted', b.notes_mean, b.cost_per_question == null ? '—' : `$${b.cost_per_question.toFixed(3)}`]))) : null,
    h('div', { class: 'card' }, h('h3', null, 'Method notes'), h('ul', null, r.manifest.deviations.map((d) => h('li', null, d))))];
}

/* ================================================================== how it works: live activity (your profile) */

const OP_LABEL = {
  create: ['Learned', 'good'], supersede: ['Replaced by a newer fact', 'warn'], confirm: ['Confirmed again', 'acc'],
  retract: ['Retracted', 'bad'], verify: ['Verified against the transcript', 'acc'], correct: ['Corrected', 'warn'],
  corrected: ['Replaced by a correction', 'warn'], unsupported: ['Dropped: the transcript does not say it', 'bad'],
  memory_write: ['Saved by the agent during the chat', 'mem'],
};

function lineDiff(before, after) {
  const a = (before || '').split('\n'); const b = (after || '').split('\n');
  const inA = new Set(a); const inB = new Set(b);
  const lines = [...a.filter((l) => !inB.has(l) && l.trim()).map((l) => ['-', l]), ...b.map((l) => [inA.has(l) ? ' ' : '+', l]).filter(([, l]) => l.trim())];
  return h('div', { class: 'diff' }, lines.map(([k, l]) => h('div', { class: `dl ${k === '+' ? 'add' : k === '-' ? 'del' : ''}` }, h('span', { class: 'dk' }, k), l)));
}

const sessionOfTurn = (turnId) => (turnId ? turnId.slice(0, turnId.lastIndexOf(':t')) : null);

function activityItem(item, olderAnswer) {
  const time = h('span', { class: 'tl-time' }, fmtTime(item.at).slice(0, 19));
  if (item.type === 'answer') {
    const more = h('div', { class: 'tl-more' });
    const show = async (what) => {
      more.replaceChildren(h('p', { class: 'muted small' }, 'Loading…'));
      try {
        const t = await api(userPath(`/answers/${enc(item.id)}`));
        if (what === 'prompt') {
          const ctx = (t.pipeline || []).find((e) => e.step === 'context');
          more.replaceChildren(ctx?.data?.prompt ? promptView(ctx.data.prompt, item.core_version) : h('p', { class: 'muted small' }, 'This answer was saved before prompts were recorded.'));
        } else {
          const el = h('div', { class: 'pipe' });
          more.replaceChildren(el);
          new PipelineView(el).showAll(t.pipeline || [], 'stored');
        }
      } catch (err) { more.replaceChildren(h('p', { class: 'muted' }, err.message)); }
    };
    const pt = item.prompt_tokens || {};
    const changed = olderAnswer && olderAnswer.core_version !== item.core_version;
    const session = sessionOfTurn(item.turn_id);
    return h('div', { class: 'tl-item answer' }, h('div', { class: 'tl-dot' }, icon('bot')),
      h('div', { class: 'tl-card' },
        h('div', { class: 'tl-head' }, h('b', null, 'You asked: '), item.question, time),
        h('div', { class: 'tl-line' }, h('span', { class: 'muted' }, 'Answer: '), short(item.answer, 220)),
        h('div', { class: 'tags' },
          item.abstained ? h('span', { class: 'tag warn' }, 'declined: no supporting memory') : h('span', { class: 'tag good' }, plural(item.claims, 'cited claim')),
          item.removed ? h('span', { class: 'tag bad' }, `${item.removed} removed by the checks`) : null,
          h('span', { class: 'tag' }, `evidence: ${plural(item.evidence_notes, 'note')}, ${plural(item.evidence_turns, 'turn')}`),
          item.tool_calls ? h('span', { class: 'tag acc' }, plural(item.tool_calls, 'extra search')) : null,
          h('span', { class: 'tag' }, `prompt: ${['instructions', 'injected', 'session', 'message'].map((k) => `${k} ${pt[k] ?? 0}`).join(' · ')} tokens`),
          changed ? h('span', { class: 'tag mem' }, `prompt changed: injected context ${olderAnswer.core_version ? 'v' + olderAnswer.core_version : 'none'} → ${item.core_version ? 'v' + item.core_version : 'none'}`) : null),
        h('div', { class: 'row' },
          h('button', { class: 'btn ghost small', onclick: () => show('prompt') }, 'Show the prompt'),
          h('button', { class: 'btn ghost small', onclick: () => show('pipeline') }, 'Show the pipeline'),
          session && pages().chats ? h('a', { class: 'btn ghost small', href: `#/chat/${enc(session)}` }, 'Open the chat') : null),
        more));
  }
  if (item.type === 'dream') {
    const label = item.kind === 'deep' ? 'Deep pass: memory checked and reorganised' : 'Memory updated from new messages';
    return h('div', { class: 'tl-item dream' }, h('div', { class: 'tl-dot' }, icon('moon')),
      h('div', { class: 'tl-card' },
        h('div', { class: 'tl-head' }, h('b', null, label), time),
        h('div', { class: 'tl-line muted small' }, `${item.kind} pass · ${statsLine(item.stats)}`),
        item.changes.length ? h('ul', { class: 'changes' }, item.changes.map((c) => {
          const [text, cls] = OP_LABEL[c.op] || [c.op, ''];
          return h('li', null, h('span', { class: `tag ${cls}` }, text), ' ', h('span', { class: c.status === 'active' ? '' : 'muted' }, `${c.entity}: ${c.text}`), ' ',
            noteChip(c.note_id), (c.source_turn_ids || []).map((t) => turnChip(t)));
        })) : null));
  }
  if (item.type === 'note') {
    const [text, cls] = OP_LABEL[item.op] || [item.op, ''];
    return h('div', { class: 'tl-item note' }, h('div', { class: 'tl-dot' }, icon('brain')),
      h('div', { class: 'tl-card' }, h('div', { class: 'tl-head' }, h('span', { class: `tag ${cls}` }, text), time),
        h('div', { class: 'tl-line' }, `${item.entity}: ${item.text} `, noteChip(item.note_id), (item.source_turn_ids || []).map((t) => turnChip(t)))));
  }
  return h('div', { class: 'tl-item core' }, h('div', { class: 'tl-dot' }, icon('flow')),
    h('div', { class: 'tl-card' },
      h('div', { class: 'tl-head' }, h('b', null, `The prompt changed: injected context v${item.version}`), time),
      h('div', { class: 'tl-line muted small' }, 'This block goes into every prompt from now on. Lines added (+) and removed (−) since the previous version:'),
      lineDiff(item.previous_body, item.body)));
}

async function loadActivity(box, quiet = false) {
  try {
    const { items } = await api(userPath('/activity?limit=60'));
    const sig = items.map((i) => `${i.type}${i.at}${i.id || i.run_id || i.version || i.note_id}`).join('|');
    if (quiet && box.dataset.sig === sig) return;  // nothing new: keep what is expanded
    box.dataset.sig = sig;
    if (!items.length) {
      box.replaceChildren(h('div', { class: 'card' }, h('b', null, 'Nothing yet. '), 'Start a chat or use ', h('b', null, '+ Add to memory'),
        ', then come back: every answer, every memory update and every change to the prompt appears here, newest first.'));
      return;
    }
    const answers = items.filter((i) => i.type === 'answer');
    box.replaceChildren(...items.map((item) => activityItem(item, item.type === 'answer' ? answers[answers.indexOf(item) + 1] : null)));
  } catch (err) { if (!quiet) box.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

async function renderHow() {
  const page = $('#view-how');
  const box = h('div', { class: 'timeline' }, h('p', { class: 'muted' }, 'Loading…'));
  const stage = (title, sub) => h('div', { class: 'fs' }, h('b', null, title), h('span', null, sub));
  const arrow = () => h('span', { class: 'fa' }, '→');
  page.replaceChildren(h('div', { class: 'page-inner how' },
    h('p', { class: 'page-intro' }, 'Watch Kalki\'s memory work. Ask something in the guided demo, then look here: each answer shows the evidence it used and the exact prompt it sent; each memory update shows what was learned, replaced or dropped; each new injected context shows how the prompt changed.'),
    h('div', { class: 'flow-summary' },
      stage('You chat or add notes', 'logged as transcripts'), arrow(),
      stage('Dreaming', 'notes, graph links, pages'), arrow(),
      stage('Injected context', 'a briefing in every prompt'), arrow(),
      stage('Retrieval', 'BM25 + vectors + graph'), arrow(),
      stage('Answer', 'cited, then checked')),
    h('div', { class: 'row how-bar' }, h('h3', { style: { margin: '0' } }, 'Live activity'), h('span', { class: 'muted small' }, 'newest first · refreshes every 5 seconds'),
      h('span', { class: 'spacer' }), h('a', { class: 'btn small', href: '#/demo' }, 'Ask a question in the guided demo')),
    box));
  await loadActivity(box);
  clearInterval(state.howTimer);
  state.howTimer = setInterval(() => {
    if (state.view !== 'how') { clearInterval(state.howTimer); return; }
    if (!document.hidden) loadActivity(box, true);
  }, 5000);
}

/* ================================================================== wiring */

function decorateIcons() {
  $$('[data-icon]').forEach((el) => el.prepend(icon(el.dataset.icon)));
  $$('[data-icon-left]').forEach((el) => el.prepend(icon(el.dataset.iconLeft)));
}

function bind() {
  $('#new-chat').addEventListener('click', newChat);
  // sidebar links are real links (#/memory, …): they open in a new tab with a middle click, and the router handles a plain click
  $$('.side-link').forEach((a) => a.addEventListener('click', () => { if (location.hash === a.getAttribute('href')) setView(a.dataset.view); }));
  $('#composer').addEventListener('submit', send);
  $('#message-input').addEventListener('input', autoGrow);
  $('#message-input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  $('#add-memory').addEventListener('click', addToMemory);
  $('#expand-drawer').addEventListener('click', () => { $('#app').classList.toggle('drawer-wide'); store.set('am.wide', $('#app').classList.contains('drawer-wide') ? '1' : '0'); });
  if (store.get('am.wide') === '1') $('#app').classList.add('drawer-wide');
  $('#profile-button').addEventListener('click', (e) => { e.stopPropagation(); $('#profile-menu').hidden = !$('#profile-menu').hidden; });
  document.addEventListener('click', (e) => { if (!e.target.closest('#profile-menu')) $('#profile-menu').hidden = true; });
  $('#compact').addEventListener('click', compactNow);
  $('#context-meter').addEventListener('click', (e) => openPopover(e, h('div', null, $('#context-meter').title),
    h('div', { class: 'row' }, h('button', { class: 'btn small', onclick: () => { $('#popover').hidden = true; compactNow(); } }, 'Compact now'))));
  $('#toggle-pipeline').addEventListener('click', () => setDrawer(!state.drawer));
  $('#close-drawer').addEventListener('click', () => setDrawer(false));
  const phone = () => window.matchMedia('(max-width: 760px)').matches;
  $('#open-sidebar').addEventListener('click', () => (phone() ? $('#app').classList.add('side-open') : setSidebar(false)));
  $('#close-sidebar').addEventListener('click', () => (phone() ? $('#app').classList.remove('side-open') : setSidebar(true)));
  if (store.get('am.sideHidden') === '1') $('#app').classList.add('side-hidden');
  $('#scrim').addEventListener('click', () => $('#app').classList.remove('side-open'));
}

async function init() {
  decorateIcons();
  bind();
  try { state.ready = await fetch('/readyz').then((r) => r.json()); } catch { state.ready = null; }
  const r = state.ready;
  const dot = !r || r.missing_credentials?.length ? 'bad' : r.llm === 'offline' ? 'warn' : 'ok';
  $('#backend').replaceChildren(h('span', { class: `dot ${dot}` }), !r ? 'server unreachable' : r.llm === 'offline' ? 'offline stub model' : `${r.model} · ${r.embedder}`);
  showNotice();
  setDrawer(state.drawer);
  drawerIdle();
  await loadUsers();
  await refreshChats();
  const route = parseRoute();
  if (route.view && !(route.view === 'chat' && !route.id)) await applyRoute();  // opened at a page's address
  else goHome();  // always renders a view, and with it only this profile's links
  setBusy(false);
}

init();
