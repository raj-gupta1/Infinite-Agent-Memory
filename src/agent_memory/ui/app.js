/* Agent Memory Console: a client of the HTTP API (/v1). No build step, no dependencies.
 *
 * Every number on screen comes from the server: messages go through
 * POST .../messages/stream and the pipeline panel renders the trace events
 * the server emits while it works (server-sent events).
 */
'use strict';

const API = '/v1';
const store = {
  get(key, fallback = null) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { value == null ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch { /* private mode */ } },
};
const state = { user: store.get('am.user'), session: null, sessions: [], ready: null, busy: false, memTab: 'core' };

/* ------------------------------------------------------------------ DOM helpers */

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') for (const [prop, val] of Object.entries(v)) el.style.setProperty(prop.replace(/[A-Z]/g, (c) => '-' + c.toLowerCase()), val);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
/** Flatten nested arrays of nodes and drop empty values (for append/replaceChildren). */
const nodes = (...items) => items.flat(Infinity).filter((x) => x != null && x !== false && x !== '');
const fmtTime = (iso) => (iso ? iso.replace('T', ' ').replace(/\.\d+/, '').replace(/\+00:00$/, ' UTC') : '');
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const fmtMs = (ms) => (ms == null ? '' : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const short = (text, n = 140) => (text && text.length > n ? text.slice(0, n - 1) + '…' : text || '');
const today = () => new Date().toISOString().slice(0, 10);

function toast(message, error = false) {
  const t = $('#toast');
  t.textContent = message;
  t.className = 'toast' + (error ? ' error' : '');
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, error ? 6000 : 2500);
}

/* ------------------------------------------------------------------ API */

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

/** POST and read a text/event-stream: onEvent(name, data) per event. */
async function streamPost(path, body, onEvent) {
  const res = await fetch(API + path, { method: 'POST', headers: headers(), body: JSON.stringify(body) });
  if (!res.ok) throw await problem(res);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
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
      if (data) onEvent(name, JSON.parse(data));
    }
  }
}

function askForKey() {
  const key = prompt('This server requires an API key (AGENT_MEMORY_API_KEY). It is kept in this browser only.', store.get('am.key') || '');
  if (key !== null) { store.set('am.key', key.trim() || null); toast('API key saved; retry the action'); }
}

const enc = encodeURIComponent;
const userPath = (suffix = '') => `/users/${enc(state.user)}${suffix}`;

/* ------------------------------------------------------------------ citations: chips and popovers */

function turnChip(id) {
  return h('span', { class: 'chip turn', title: 'Show the transcript turn', onclick: (e) => showTurns([id], e) }, id);
}
function noteChip(id) {
  return h('span', { class: 'chip note', title: 'Show the note', onclick: (e) => showNote(id, e) }, id);
}

function openPopover(anchorEvent, ...content) {
  const pop = $('#popover');
  pop.replaceChildren(...nodes(content));
  pop.hidden = false;
  const x = Math.min(anchorEvent.clientX + 8, window.innerWidth - pop.offsetWidth - 12);
  const y = Math.min(anchorEvent.clientY + 12, window.innerHeight - pop.offsetHeight - 12);
  pop.style.left = `${Math.max(8, x)}px`;
  pop.style.top = `${Math.max(8, y)}px`;
  anchorEvent.stopPropagation();
}
document.addEventListener('click', (e) => { if (!e.target.closest('#popover')) $('#popover').hidden = true; });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('#popover').hidden = true; });

async function showTurns(ids, event) {
  openPopover(event, h('div', { class: 'muted' }, 'Loading…'));
  try {
    const turns = await api(userPath(`/turns?ids=${enc(ids.join(','))}`));
    openPopover(event, ...nodes(turns.length ? turns.map((t) => h('div', { class: 'turn' },
      h('div', { class: 'muted mono' }, `${t.id} · ${t.role}${t.ts ? ' · ' + t.ts : ''}`), h('div', null, t.content)))
      : [h('div', { class: 'muted' }, 'Turn not found (forgotten, or another user\'s)')]));
  } catch (err) { openPopover(event, h('div', { class: 'muted' }, err.message)); }
}

async function showNote(id, event) {
  openPopover(event, h('div', { class: 'muted' }, 'Loading…'));
  try {
    const d = await api(userPath(`/notes/${enc(id)}`));
    const n = d.note;
    openPopover(event, ...nodes(
      h('div', null, h('b', null, `${n.id} · ${n.entity}`), ' ', statusTags(n)),
      h('p', null, n.text),
      h('div', { class: 'muted' }, 'Sources'),
      ...d.sources.map((t) => h('div', { class: 'turn' }, h('span', { class: 'mono muted' }, `${t.id} `), t.content)),
      h('div', { class: 'muted' }, 'History'),
      h('ul', null, d.history.map((v) => h('li', null, `v${v.version} ${v.op}${v.run_id ? ' (' + v.run_id + ')' : ''} · ${fmtTime(v.at)}`)))));
  } catch (err) { openPopover(event, h('div', { class: 'muted' }, err.message)); }
}

function statusTags(n) {
  return [
    h('span', { class: `tag ${n.status === 'active' ? 'good' : 'bad'}` }, n.status),
    h('span', { class: `tag ${n.confidence === 'verified' ? 'acc' : 'warn'}` }, n.confidence),
  ];
}

/* ------------------------------------------------------------------ pipeline timeline */

const NEXT_HINT = {
  logged: 'Starting the answer pipeline', message: 'Preparing session context',
  session: 'Searching memory', signals: 'Fusing rankings', fusion: 'Assembling the prompt',
  context: 'Calling the answer model (tool calls appear as they happen)', tool: 'Answer model continues',
  model: 'Checking citations', check: 'Grounding check (one model call)', ground: 'Assembling the answer',
  answer: 'Logging the reply', schedule: 'Running the passes it chose', light: 'Extracting notes from each session',
  extract: 'Next session or finishing the light pass', light_done: 'Next pass', deep: 'Verifying unconfirmed notes',
  verify_notes: 'Applying verdicts', verify: 'Rebuilding wiki pages', pages: 'Learning skills', skills: 'Recompiling the injected context',
  core: 'Finishing the deep pass', deep_done: 'Updating the vector index', index: 'Finishing', adapt: 'Finishing',
};

class Timeline {
  constructor(list, waterfall, status) {
    this.list = list;
    this.waterfall = waterfall;
    this.status = status;
    this.events = [];
  }

  reset(title) {
    this.events = [];
    this.list.replaceChildren();
    this.waterfall.replaceChildren();
    if (this.status) this.status.textContent = title || '';
    this.pending = null;
  }

  add(event) {
    this.events.push(event);
    this.list.append(renderStep(event));
    this.setPending(NEXT_HINT[event.step]);
    this.drawWaterfall();
    this.list.lastElementChild?.previousElementSibling?.scrollIntoView?.({ block: 'nearest' });
  }

  setPending(text) {
    this.pending?.remove();
    this.pending = null;
    if (!text) return;
    this.pending = h('li', { class: 'step running' }, h('span', { class: 'node' }),
      h('div', { class: 'head' }, h('span', { class: 'title muted' }, text + '…')));
    this.list.append(this.pending);
  }

  finish(note) {
    this.setPending(null);
    if (this.status) {
      const last = this.events.at(-1);
      this.status.textContent = [note, last ? `total ${fmtMs(last.at_ms)}` : ''].filter(Boolean).join(' · ');
    }
  }

  fail(message) {
    this.setPending(null);
    this.list.append(h('li', { class: 'step bad open' }, h('span', { class: 'node' }),
      h('div', { class: 'head' }, h('span', { class: 'title' }, 'Failed')), h('div', { class: 'detail' }, message)));
    if (this.status) this.status.textContent = 'failed';
  }

  showAll(events, title) {
    this.reset(title);
    for (const e of events) { this.events.push(e); this.list.append(renderStep(e)); }
    this.drawWaterfall();
    this.finish(title);
  }

  drawWaterfall() {
    const total = Math.max(1, ...this.events.map((e) => e.at_ms));
    const spans = this.events.filter((e) => e.data && e.data.duration_ms != null && e.data.duration_ms >= 0);
    this.waterfall.replaceChildren(...nodes(spans.map((e) => {
      const end = e.at_ms;
      const start = Math.max(0, end - e.data.duration_ms);
      return h('div', { class: 'bar-row', title: `${e.title}: ${fmtMs(e.data.duration_ms)}` },
        h('span', null, short(e.title, 18)),
        h('div', { class: 'track' }, h('div', {
          class: 'fill' + (e.step === 'model' || e.step === 'ground' || e.step === 'extract' ? ' model' : ''),
          style: { left: `${(start / total) * 100}%`, width: `${((end - start) / total) * 100}%` },
        })));
    })));
  }
}

function renderStep(event) {
  const d = event.data || {};
  const bad = (event.step === 'check' && d.removed) || (event.step === 'ground' && (d.removed || []).length) || d.error;
  const li = h('li', { class: `step kind-${event.step}${bad ? ' bad' : ''}` });
  const detail = h('div', { class: 'detail' });
  let built = false;
  const head = h('div', { class: 'head', onclick: () => {
    if (!built) { detail.append(...nodes(stepDetail(event))); built = true; }
    li.classList.toggle('open');
  } },
  h('span', { class: 'title' }, event.title),
  h('span', { class: 'time' }, d.duration_ms != null ? `${fmtMs(d.duration_ms)} · @${fmtMs(event.at_ms)}` : `@${fmtMs(event.at_ms)}`));
  li.append(h('span', { class: 'node' }), head, h('div', { class: 'summary' }, stepSummary(event)), detail);
  return li;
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

function stepSummary(e) {
  const d = e.data || {};
  switch (e.step) {
    case 'logged': return `${d.turn_id} → ${d.layer}`;
    case 'message': return short(d.question, 120);
    case 'session': return `${plural(d.history_turns, 'earlier turn')} (${d.history_tokens} tokens, budget ${d.budget_tokens}); `
      + (d.compacted_now ? `compacted now: summary covers ${d.summarised_turns}, ${d.window_turns} verbatim`
        : d.summarised_turns ? `summary v${d.version} covers ${d.summarised_turns}, ${d.window_turns} verbatim` : `all ${d.window_turns} verbatim`);
    case 'signals': {
      const parts = Object.entries(d.rankings || {}).map(([kind, lists]) => `${kind}s: ` + lists.map((r) => `${r.signal} ${r.ids.length}`).join(', '));
      return `${d.mode}${d.graph ? ' + graph' : ''} · ` + parts.join(' · ') + ` · ${plural((d.relations || []).length, 'relation')}`;
    }
    case 'fusion': return `${plural(d.notes.length, 'note')}, ${plural(d.pages.length, 'page')}, ${plural(d.turns.length, 'turn')} · ${d.used_tokens}/${d.budget_tokens} tokens`
      + (d.skipped_for_budget ? ` · ${d.skipped_for_budget} skipped for budget` : '');
    case 'context': return d.blocks.map((b) => `${b.name} ${b.tokens}`).join(' · ') + ` tokens · ${plural(d.citable_turns, 'citable turn')}`;
    case 'tool': return d.tool === 'memory_search' ? `query "${short(d.args.query, 60)}" → ${plural((d.log?.new_turn_ids || []).length, 'new turn')}`
      : d.tool === 'load_skill' ? `loaded ${d.args.name}` : short(d.log?.result || '', 100);
    case 'model': return `${d.model} · ${plural((d.segments || []).length, 'segment')}${d.abstain ? ' · abstain' : ''} · ${plural(d.tool_calls || 0, 'tool call')} · ${usageText(d.usage)}`;
    case 'check': return `${plural(d.segments.length, 'segment')} · ${d.removed ? d.removed + ' removed' : 'all citations valid'}`;
    case 'ground': return d.status === 'off' ? 'off (AGENT_MEMORY_VERIFY_CLAIMS=false)' : `${d.status}${d.error ? ': ' + d.error : ''} · ${(d.removed || []).length ? d.removed.length + ' removed' : 'nothing removed'}`;
    case 'answer': return (d.abstained ? 'abstained · ' : '') + `${plural(d.claims.length, 'claim')}, ${d.removed.length} removed · ${usageText(d.usage)}`;
    case 'schedule': return d.signals ? `${d.policy}: debt ${d.signals.debt} vs threshold ${d.threshold} → light ${d.light ? 'yes' : 'no'}, deep ${d.deep ? 'yes' : 'no'}` : `deep ${d.deep ? 'yes' : 'no'}: ${d.reason}`;
    case 'light': return `${plural(d.pending_sessions.length, 'session')} to process`;
    case 'extract': return d.error ? `error: ${d.error}` : `${plural((d.proposed || []).length, 'proposed op')} · applied ${JSON.stringify(d.applied)}${d.rejected.length ? ` · ${d.rejected.length} rejected` : ''}`;
    case 'light_done': case 'deep_done': return statsLine(d.stats);
    case 'deep': return d.run_id;
    case 'verify_notes': return countBy(d.notes, (n) => n.verdict || 'error');
    case 'verify': case 'pages': case 'skills': case 'core':
      return (Object.keys(d.changes || {}).length ? JSON.stringify(d.changes) : 'no changes') + (d.version ? ` · injected context v${d.version}` : '')
        + (d.errors?.length ? ` · ${d.errors.length} errors` : '');
    case 'index': return Object.keys(d.embedded || {}).length ? `embedded ${JSON.stringify(d.embedded)}` : 'up to date';
    case 'adapt': return `threshold ${d.before} → ${d.after}` + (d.correction_rate != null ? ` (correction rate ${(d.correction_rate * 100).toFixed(0)}%)` : '');
    default: return '';
  }
}

function countBy(items, key) {
  const counts = {};
  for (const item of items || []) counts[key(item)] = (counts[key(item)] || 0) + 1;
  return Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(' · ') || 'nothing to check';
}

function statsLine(s) {
  if (!s) return '';
  const keys = ['sessions', 'added', 'superseded', 'confirmed', 'retracted', 'relations', 'checked', 'verified', 'corrected', 'unsupported', 'pages', 'skills_proposed', 'skills_activated'];
  return keys.filter((k) => s[k]).map((k) => `${k.replace('_', ' ')} ${s[k]}`).join(' · ') || 'nothing changed';
}

function table(head, rows) {
  return h('table', null, h('tr', null, head.map((c) => h('th', null, c))), rows.map((r) => h('tr', null, r.map((c) => h('td', null, c)))));
}
const pre = (text) => h('pre', null, text ?? '');
const kv = (pairs) => h('div', { class: 'kv' }, pairs.flatMap(([k, v]) => [h('span', { class: 'k' }, k), h('span', null, v ?? '—')]));

const BLOCK_COLORS = { instructions: 'var(--accent)', injected: 'var(--memory)', session: 'var(--good)', message: 'var(--warn)' };

function stepDetail(e) {
  const d = e.data || {};
  switch (e.step) {
    case 'message': return kv([['user', d.user_id], ['date used', d.now], ['turn', d.turn_id || '(one-shot question)'], ['question', d.question]]);
    case 'session': return [
      kv([['session', d.session_id], ['earlier turns', d.history_turns], ['budget', `${d.budget_tokens} tokens`], ['summary version', d.version], ['note', d.note]]),
      d.summary ? [h('div', { class: 'k' }, 'Running summary (each line cites its turns):'), pre(d.summary)] : null,
      h('div', { class: 'k' }, 'Sent verbatim:'), h('div', null, (d.window_turn_ids || []).map(turnChip)),
    ];
    case 'signals': return [
      table(['layer', 'signal', 'ranked ids (best first)'], Object.entries(d.rankings || {}).flatMap(([kind, lists]) =>
        lists.map((r) => [kind, r.signal, h('div', null, r.ids.length ? r.ids.map((id) => (kind === 'turn' ? turnChip(id) : kind === 'note' ? noteChip(id) : h('span', { class: 'chip' }, id))) : h('span', { class: 'muted' }, 'none'))]))),
      (d.relations || []).length ? [h('div', { class: 'k' }, 'Graph neighbourhood:'), h('ul', null, d.relations.map((r) => h('li', null, r.text, ' ', r.note_id ? noteChip(r.note_id) : null)))] : null,
    ];
    case 'fusion': return [
      h('div', { class: 'k' }, `Token budget: ${d.used_tokens} of ${d.budget_tokens} (RRF k=${d.rrf_k}, ${d.candidates} turn candidates)`),
      h('div', { class: 'meter' }, h('div', { style: { width: `${Math.min(100, (d.used_tokens / d.budget_tokens) * 100)}%` } })),
      d.notes.length ? table(['note', 'score', 'text', 'cites'], d.notes.map((n) => [noteChip(n.id), n.score, h('span', { class: n.status === 'active' ? '' : 'muted' }, `${n.entity}: ${n.text}`, n.status !== 'active' ? ` (${n.status})` : ''), h('div', null, n.source_turn_ids.map(turnChip))])) : null,
      d.pages.length ? table(['page', 'score'], d.pages.map((p) => [p.title, p.score])) : null,
      table(['turn', 'score', 'content'], d.turns.map((t) => [turnChip(t.id), t.score, `${t.role}: ${short(t.content, 220)}`])),
    ];
    case 'context': {
      const total = d.blocks.reduce((a, b) => a + b.tokens, 0) || 1;
      const injected = d.blocks.find((b) => b.name === 'injected');
      return [
        h('div', { class: 'k' }, 'Prompt layout, stable prefix first (prompt caching reuses everything up to the first change):'),
        h('div', { class: 'stack' }, d.blocks.map((b) => h('div', { title: `${b.name}: ${b.tokens} tokens`, style: { width: `${(b.tokens / total) * 100}%`, background: BLOCK_COLORS[b.name] } }))),
        h('div', { class: 'legend' }, d.blocks.map((b) => h('span', { style: { '--c': BLOCK_COLORS[b.name] } }, `${b.name} ${b.tokens}t`))),
        table(['block', 'tokens', 'cache lifetime'], d.blocks.map((b) => [b.name, b.tokens, b.cache])),
        kv([['tools offered', d.tools.join(', ') || 'none'], ['skills offered', d.skills_offered.map((k) => k.name + (k.global ? '' : ' (learned)')).join(', ') || 'none'], ['citable turns', d.citable_turns]]),
        injected?.text ? [h('div', { class: 'k' }, `Injected context (version ${injected.core_version ?? '—'}):`), pre(injected.text)] : h('div', { class: 'muted' }, 'No injected context yet (it is compiled by the deep pass).'),
      ];
    }
    case 'tool': return [kv([['tool', d.tool], ['arguments', JSON.stringify(d.args)]]),
      d.log?.new_turn_ids ? [h('div', { class: 'k' }, 'New turns now citable:'), h('div', null, d.log.new_turn_ids.map(turnChip))] : null,
      h('div', { class: 'k' }, 'Result returned to the model:'), pre(d.result)];
    case 'model': return [
      kv([['model', d.model], ['stop reason', d.stop_reason], ['usage', usageText(d.usage)], ['tool calls', d.tool_calls], ['abstain', String(d.abstain)]]),
      h('div', { class: 'k' }, 'Raw segments, before any check:'),
      table(['#', 'source', 'text', 'cites'], (d.segments || []).map((s, i) => [i, h('span', { class: `tag ${s.source === 'memory' ? 'mem' : ''}` }, s.source), s.text, h('div', null, (s.turn_ids || []).map(turnChip))])),
    ];
    case 'check': return [
      h('div', { class: 'k' }, 'Code check: a memory segment must cite turns the model was actually shown.'),
      table(['#', 'source', 'text', 'result'], d.segments.map((s) => [s.index, s.source, s.text,
        s.kept ? h('span', { class: 'tag good' }, s.source === 'memory' ? `ok · support ${s.support}` : 'ok') : h('span', { class: 'tag bad' }, s.reason)])),
    ];
    case 'ground': return d.status === 'off' ? h('div', { class: 'muted' }, 'Grounding check disabled.') : [
      h('div', { class: 'k' }, 'Model check: does each cited turn actually say it? Is any "general" text really an uncited fact about the past?'),
      kv([['status', d.status], ['usage', usageText(d.usage)], ['error', d.error]]),
      table(['#', 'verdict', 'reason'], (d.verdicts || []).map((v) => [v.index, h('span', { class: `tag ${v.supported === false || v.about_past ? 'bad' : 'good'}` }, v.supported === false ? 'unsupported' : v.about_past ? 'past fact, uncited' : 'ok'), v.reason || ''])),
      (d.removed || []).length ? [h('div', { class: 'k' }, 'Removed:'), h('ul', null, d.removed.map((r) => h('li', null, r.text, h('div', { class: 'muted' }, r.reason))))] : null,
    ];
    case 'answer': return [pre(d.answer),
      d.claims.length ? table(['claim', 'cites'], d.claims.map((c) => [c.text, h('div', null, c.turn_ids.map(turnChip))])) : null,
      d.removed.length ? table(['removed', 'reason'], d.removed.map((c) => [c.text, c.reason])) : null];
    case 'logged': return kv([['turn', d.turn_id], ['answer record', d.answer_id], ['layer', d.layer]]);
    case 'schedule': return [kv([['policy', d.policy], ['threshold', d.threshold], ['decision', d.reason]]),
      d.signals ? table(['signal', 'value'], Object.entries(d.signals).filter(([k]) => k !== 'user_id').map(([k, v]) => [k.replaceAll('_', ' '), v])) : null];
    case 'light': return h('div', null, d.pending_sessions.map((s) => h('span', { class: 'chip' }, s)));
    case 'extract': return [
      kv([['session', d.session_id], ['turns', d.turns], ['applied', JSON.stringify(d.applied)], ['error', d.error]]),
      (d.proposed || []).length ? table(['op', 'entity', 'text', 'sources'], d.proposed.map((o) => [h('span', { class: 'tag acc' }, o.op), o.entity || '', [o.text || '', o.note_id ? [' ', noteChip(o.note_id)] : null], h('div', null, (o.source_turn_ids || []).map(turnChip))])) : null,
      d.rejected.length ? [h('div', { class: 'k' }, 'Rejected by staging (plain code):'), table(['reason', 'op', 'text'], d.rejected.map((r) => [r.reason, r.op || '', r.text || '']))] : null,
    ];
    case 'verify_notes': return table(['note', 'text', 'verdict'], d.notes.map((n) => [noteChip(n.note_id), n.text,
      n.error ? h('span', { class: 'tag bad' }, n.error) : [h('span', { class: `tag ${n.verdict === 'supported' ? 'good' : 'bad'}` }, n.verdict), n.corrected_text ? ` → ${n.corrected_text}` : '']]));
    case 'verify': case 'pages': case 'skills': case 'core': return [
      kv([['changes', JSON.stringify(d.changes)], ['errors', (d.errors || []).join('; ') || null]]),
      (d.rejected || []).length ? table(['rejected', 'op', 'text'], d.rejected.map((r) => [r.reason, r.op || '', r.text || ''])) : null,
      d.body ? [h('div', { class: 'k' }, `Injected context v${d.version}:`), pre(d.body)] : null,
    ];
    case 'light_done': case 'deep_done': return pre(JSON.stringify(d.stats, null, 2));
    default: return pre(JSON.stringify(d, null, 2));
  }
}

/* ------------------------------------------------------------------ chat */

const chatTimeline = new Timeline($('#steps'), $('#waterfall'), $('#pipeline-status'));

async function loadUsers() {
  let users = [];
  try { users = await api('/users'); } catch (err) { toast(err.message, true); }
  const ids = users.map((u) => u.user_id);
  if (state.user && !ids.includes(state.user)) ids.unshift(state.user);
  if (!state.user) state.user = ids[0] || 'me';
  if (!ids.includes(state.user)) ids.unshift(state.user);
  $('#user-select').replaceChildren(...ids.map((id) => h('option', { value: id, selected: id === state.user }, id)));
}

async function selectUser(id) {
  state.user = id;
  store.set('am.user', id);
  state.session = null;
  $('#messages').replaceChildren(h('p', { class: 'empty' }, 'Pick a session or start a new one.'));
  $('#session-title').textContent = 'No session';
  chatTimeline.reset();
  await refreshChatSide();
  refreshActiveTab();
}

async function refreshChatSide() {
  if (!state.user) return;
  try {
    const [sessions, answers] = await Promise.all([api(userPath('/sessions?limit=500')), api(userPath('/answers?limit=30'))]);
    state.sessions = sessions.items;
    $('#session-list').replaceChildren(...nodes(sessions.items.length ? sessions.items.slice().reverse().map((s) =>
      h('li', { class: s.id === state.session ? 'active' : '', onclick: () => openSession(s.id), title: s.started_at || '' },
        h('span', null, short(s.id, 22)), h('span', { class: 'meta' }, plural(s.turns, 'turn'))))
      : [h('li', { class: 'muted' }, 'No sessions yet')]));
    $('#answer-list').replaceChildren(...nodes(answers.items.length ? answers.items.map((a) =>
      h('li', { onclick: () => replayAnswer(a.id), title: 'Show this answer\'s stored pipeline' },
        h('span', { class: 'q' }, `${a.id} · ${a.question}`),
        h('span', { class: 'meta' }, `${a.claims} claims${a.removed ? `, ${a.removed} removed` : ''}${a.abstained ? ' · abstained' : ''}`)))
      : [h('li', { class: 'muted' }, 'None yet')]));
  } catch (err) { toast(err.message, true); }
}

async function replayAnswer(id) {
  try {
    const t = await api(userPath(`/answers/${enc(id)}`));
    $('#pipeline-title').textContent = `Answer ${id}`;
    if (!t.pipeline.length) {
      chatTimeline.reset('stored before tracing existed');
      $('#steps').append(h('li', { class: 'empty' }, 'This answer was saved before pipelines were recorded.'));
      return;
    }
    chatTimeline.showAll(t.pipeline, `stored · ${t.asked_at || ''}`);
  } catch (err) { toast(err.message, true); }
}

async function openSession(id) {
  state.session = id;
  $('#session-title').textContent = id;
  try {
    const s = await api(userPath(`/sessions/${enc(id)}`));
    const box = $('#messages');
    box.replaceChildren(...nodes(s.transcript.length ? s.transcript.map((t) => messageBubble(t.role, t.content, { turnId: t.id }))
      : [h('p', { class: 'empty' }, 'New session. Say something the agent should remember, or ask about earlier sessions.')]));
    showCompaction(s.compaction);
    box.scrollTop = box.scrollHeight;
  } catch (err) { toast(err.message, true); }
  refreshChatSide();
}

function showCompaction(c) {
  const banner = $('#compaction-banner');
  banner.hidden = !c;
  if (c) banner.textContent = `Compacted: summary v${c.version} stands in for ${plural(c.summarised_turn_ids.length, 'earlier turn')} in the prompt. The turns stay in the transcript and stay citable.`;
}

function messageBubble(role, text, { turnId, answer } = {}) {
  const body = h('div', { class: 'body' });
  if (answer) body.append(...highlightClaims(answer.answer, answer.claims));
  else body.textContent = text;
  return h('div', { class: `msg ${role}` },
    h('div', { class: 'who-line' }, role === 'user' ? 'You' : 'Agent', turnId ? h('span', { class: 'mono' }, turnId) : null,
      answer?.abstained ? h('span', { class: 'abstain' }, 'abstained: no supporting memory') : null,
      answer?.id ? h('button', { class: 'link', onclick: () => replayAnswer(answer.id) }, `pipeline ${answer.id}`) : null),
    body,
    answer?.claims?.length ? h('div', { class: 'claims' }, h('div', { class: 'muted' }, 'Claims about past conversations, with their source turns:'),
      answer.claims.map((c) => h('div', { class: 'claim' }, '• ', c.text, ' ', c.turn_ids.map(turnChip)))) : null,
    answer?.removed?.length ? h('details', { class: 'removed' }, h('summary', null, `${plural(answer.removed.length, 'statement')} removed by the provenance check`),
      answer.removed.map((c) => h('div', { class: 'item' }, c.text, h('span', { class: 'why' }, c.reason || 'no supporting turn')))) : null);
}

/** Mark the parts of the reply that are claims about the past. */
function highlightClaims(text, claims) {
  const out = [];
  let rest = text;
  for (const c of claims || []) {
    const at = rest.indexOf(c.text);
    if (at < 0) continue;
    if (at) out.push(rest.slice(0, at));
    out.push(h('span', { class: 'seg memory', title: `cites ${c.turn_ids.join(', ')}` }, c.text));
    rest = rest.slice(at + c.text.length);
  }
  out.push(rest);
  return out;
}

async function newSession() {
  if (!state.user) return;
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15);
  try {
    const s = await api(userPath('/sessions'), { method: 'POST', body: { session_id: `ui-${stamp}` } });
    await refreshChatSide();
    await openSession(s.id);
    $('#message-input').focus();
  } catch (err) { toast(err.message, true); }
}

async function sendMessage(event) {
  event.preventDefault();
  const input = $('#message-input');
  const content = input.value.trim();
  if (!content || state.busy) return;
  if (!state.session) await newSession();
  if (!state.session) return;
  const box = $('#messages');
  box.querySelector('.empty')?.remove();
  box.append(messageBubble('user', content));
  const pending = h('div', { class: 'msg assistant pending' }, h('div', { class: 'body' }, 'Thinking with memory…'));
  box.append(pending);
  box.scrollTop = box.scrollHeight;
  input.value = '';
  setBusy(true);
  $('#pipeline-title').textContent = 'Pipeline (live)';
  chatTimeline.reset('running');
  const now = $('#now-input').value;
  try {
    let result = null;
    await streamPost(userPath(`/sessions/${enc(state.session)}/messages/stream`), { content, now: now || null }, (name, data) => {
      if (name === 'step') chatTimeline.add(data);
      else if (name === 'done') result = data;
      else if (name === 'error') throw new Error([data.title, data.detail].filter(Boolean).join(': '));
    });
    if (!result) throw new Error('the stream ended without a result');
    chatTimeline.finish('done');
    pending.replaceWith(messageBubble('assistant', result.answer.answer, { turnId: result.reply_turn_id, answer: result.answer }));
    if (result.compaction?.compacted_now) toast('This message compacted the session (see the Session context step).');
    const s = await api(userPath(`/sessions/${enc(state.session)}`));
    showCompaction(s.compaction);
  } catch (err) {
    chatTimeline.fail(err.message);
    pending.replaceWith(h('div', { class: 'msg assistant' }, h('div', { class: 'body' }, `Error: ${err.message}`)));
  } finally {
    setBusy(false);
    box.scrollTop = box.scrollHeight;
    refreshChatSide();
  }
}

async function endSession() {
  if (!state.session || state.busy) return;
  const mode = $('#end-mode').value;
  setBusy(true);
  $('#pipeline-title').textContent = `Dreaming after ${state.session}`;
  chatTimeline.reset('running');
  try {
    let result = null;
    await streamPost(userPath(`/sessions/${enc(state.session)}/end/stream`), { dream: mode }, (name, data) => {
      if (name === 'step') chatTimeline.add(data);
      else if (name === 'done') result = data;
      else if (name === 'error') throw new Error([data.title, data.detail].filter(Boolean).join(': '));
    });
    chatTimeline.finish(result?.runs?.length ? result.runs.map((r) => r.kind).join(' + ') + ' pass' : 'no dreaming needed');
    if (mode === 'none') chatTimeline.list.append(h('li', { class: 'empty' }, 'Session ended without dreaming.'));
    toast('Session ended');
    state.session = null;
    $('#session-title').textContent = 'No session';
    $('#messages').replaceChildren(h('p', { class: 'empty' }, 'Session ended. Start a new one: what was said is now in memory.'));
    $('#compaction-banner').hidden = true;
  } catch (err) { chatTimeline.fail(err.message); } finally { setBusy(false); refreshChatSide(); }
}

function setBusy(busy) {
  state.busy = busy;
  for (const id of ['#send', '#end-session', '#dream-run', '#new-session']) $(id).disabled = busy;
}

/* ------------------------------------------------------------------ memory tab */

async function renderMemory() {
  const body = $('#mem-body');
  body.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
  try {
    const stats = await api(userPath('/stats'));
    $('#mem-stats').textContent = `${plural(stats.sessions, 'session')} · ${plural(stats.turns, 'turn')} · ${plural(stats.notes, 'note')} · ${plural(stats.pages, 'page')} · ${plural(stats.answers, 'answer')}`;
    const view = { core: memCore, notes: memNotes, graph: memGraph, pages: memPages, skills: memSkills }[state.memTab];
    body.replaceChildren(...nodes(await view()));
  } catch (err) { body.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

async function memCore() {
  let core = null;
  try { core = await api(userPath('/core')); } catch { /* 404 before the first deep pass */ }
  if (!core) return h('div', { class: 'card' }, h('h3', null, 'Injected context'), h('p', { class: 'muted' }, 'Not compiled yet. The deep pass of dreaming compiles it (Dreaming tab, or end a session with "light + deep").'));
  return h('div', { class: 'card' },
    h('h3', null, `Injected context · version ${core.version}`),
    h('p', { class: 'muted' }, 'The only memory the agent sees without searching: placed in every prompt as the second cached block, kept within its token budget. It changes only when dreaming recompiles it.'),
    pre(core.body),
    h('div', null, h('span', { class: 'muted' }, 'Built from notes: '), core.source_note_ids.map(noteChip)),
    h('div', { class: 'muted' }, `run ${core.run_id || '—'} · ${core.updated_at || ''}`));
}

async function memNotes() {
  const all = state.notesAll ?? false;
  const notes = await api(userPath(`/notes?status=${all ? 'all' : 'active'}&limit=1000`));
  const filter = h('input', { type: 'text', placeholder: 'Filter notes…', oninput: () => draw() });
  const tbody = h('tbody');
  const draw = () => {
    const q = filter.value.toLowerCase();
    tbody.replaceChildren(...notes.items.filter((n) => !q || `${n.entity} ${n.text}`.toLowerCase().includes(q)).map((n) =>
      h('tr', { class: n.status === 'active' ? '' : 'inactive', onclick: (e) => showNote(n.id, e) },
        h('td', { class: 'mono' }, n.id), h('td', null, n.entity), h('td', null, n.kind), h('td', { class: 'text' }, n.text),
        h('td', null, statusTags(n)), h('td', null, n.event_date || ''), h('td', null, n.source_turn_ids.map(turnChip)), h('td', null, n.access_count))));
  };
  draw();
  return [h('div', { class: 'row' }, filter,
    h('label', null, h('input', { type: 'checkbox', checked: all, onchange: (e) => { state.notesAll = e.target.checked; renderMemory(); } }), ' include superseded and retracted'),
    h('span', { class: 'muted' }, `${notes.total} notes`)),
  h('table', { class: 'notes-table' }, h('thead', null, h('tr', null, ['id', 'entity', 'kind', 'text', 'state', 'event date', 'sources', 'reads'].map((c) => h('th', null, c)))), tbody)];
}

async function memGraph() {
  const g = await api(userPath('/graph?status=all'));
  if (!g.relations.length) return h('div', { class: 'card' }, h('p', { class: 'muted' }, 'No graph yet. The light pass of dreaming extracts entities and relations from sessions.'));
  const nodes = new Map();
  for (const e of g.entities) nodes.set(e.id, { id: e.id, label: e.name, literal: false });
  for (const r of g.relations) {
    if (!nodes.has(r.subject_id)) nodes.set(r.subject_id, { id: r.subject_id, label: r.subject, literal: false });
    const oid = r.object_id || `lit:${r.object}`;
    if (!nodes.has(oid)) nodes.set(oid, { id: oid, label: r.object, literal: !r.object_id });
  }
  const list = [...nodes.values()];
  const edges = g.relations.map((r) => ({ r, s: nodes.get(r.subject_id), t: nodes.get(r.object_id || `lit:${r.object}`) }));
  layout(list, edges, 900, 560);
  const side = h('div', { class: 'card' }, h('h3', null, 'Relations'), h('p', { class: 'muted' }, 'Click an entity to see its relations. Dashed edges are retired (superseded or retracted) but kept as history.'));
  const showEntity = (node) => {
    svg.querySelectorAll('.node').forEach((el) => el.classList.toggle('selected', el.dataset.id === node.id));
    const rel = edges.filter((e) => e.s === node || e.t === node);
    side.replaceChildren(...nodes(h('h3', null, node.label), node.literal ? h('p', { class: 'muted' }, 'A value, not an entity') : null,
      h('ul', null, rel.map(({ r }) => h('li', { class: r.status === 'active' ? '' : 'muted' }, `${r.subject} ${r.predicate.replaceAll('_', ' ')} ${r.object}`,
        r.status !== 'active' ? ` (${r.status}${r.valid_to ? ' ' + r.valid_to : ''})` : '', ' ', r.note_id ? noteChip(r.note_id) : null, (r.source_turn_ids || []).map(turnChip))))));
  };
  const NS = 'http://www.w3.org/2000/svg';
  const s = (tag, attrs, ...kids) => { const el = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); el.append(...kids); return el; };
  const svg = s('svg', { viewBox: '0 0 900 560', role: 'img', 'aria-label': 'Memory graph of entities and relations' });
  for (const { r, s: a, t: b } of edges) {
    svg.append(s('line', { class: `edge${r.status === 'active' ? '' : ' retired'}`, x1: a.x, y1: a.y, x2: b.x, y2: b.y }));
    svg.append(s('text', { class: 'edge-label', x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 3, 'text-anchor': 'middle' }, r.predicate.replaceAll('_', ' ')));
  }
  for (const n of list) {
    const g2 = s('g', { class: `node${n.literal ? ' literal' : ''}`, transform: `translate(${n.x},${n.y})` },
      s('circle', { r: n.literal ? 5 : 8 }), s('text', { x: 11, y: 4 }, short(n.label, 28)));
    g2.dataset.id = n.id;
    g2.addEventListener('click', () => showEntity(n));
    svg.append(g2);
  }
  return h('div', { class: 'graph-wrap' }, svg, side);
}

/** Small force-directed layout: repulsion between all nodes, springs on edges, gravity to the centre. */
function layout(nodes, edges, w, hgt) {
  nodes.forEach((n, i) => { const a = (i / nodes.length) * Math.PI * 2; n.x = w / 2 + Math.cos(a) * 200; n.y = hgt / 2 + Math.sin(a) * 160; n.vx = 0; n.vy = 0; });
  for (let step = 0; step < 300; step++) {
    const cool = 1 - step / 300;
    for (const a of nodes) {
      for (const b of nodes) {
        if (a === b) continue;
        const dx = a.x - b.x; const dy = a.y - b.y; const d2 = dx * dx + dy * dy + 0.01;
        const f = 2200 / d2; a.vx += dx * f / Math.sqrt(d2); a.vy += dy * f / Math.sqrt(d2);
      }
    }
    for (const { s: a, t: b } of edges) {
      const dx = b.x - a.x; const dy = b.y - a.y; const d = Math.sqrt(dx * dx + dy * dy) + 0.01; const f = (d - 150) * 0.02;
      a.vx += (dx / d) * f; a.vy += (dy / d) * f; b.vx -= (dx / d) * f; b.vy -= (dy / d) * f;
    }
    for (const n of nodes) {
      n.vx += (w / 2 - n.x) * 0.004; n.vy += (hgt / 2 - n.y) * 0.004;
      n.x += Math.max(-20, Math.min(20, n.vx)) * cool; n.y += Math.max(-20, Math.min(20, n.vy)) * cool;
      n.vx *= 0.6; n.vy *= 0.6;
      n.x = Math.max(30, Math.min(w - 140, n.x)); n.y = Math.max(20, Math.min(hgt - 20, n.y));
    }
  }
}

async function memPages() {
  const pages = await api(userPath('/pages'));
  if (!pages.length) return h('div', { class: 'card' }, h('p', { class: 'muted' }, 'No pages yet. The deep pass builds one wiki page per entity with two or more notes.'));
  return pages.map((p) => h('div', { class: 'card' }, h('h3', null, p.title), h('div', { class: 'muted' }, `version ${p.version} · ${p.updated_at || ''} · from `, p.source_note_ids.map(noteChip)),
    h('div', { class: 'page-body' }, ...linkNotes(p.body))));
}

/** Turn [N12] citations in page text into note chips. */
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
    k.source_note_ids.length ? h('div', null, h('span', { class: 'muted' }, 'Learned from: '), k.source_note_ids.map(noteChip)) : null,
    Object.keys(k.gate_report || {}).length ? h('details', null, h('summary', null, 'Gate report'), pre(JSON.stringify(k.gate_report, null, 2))) : null,
    k.status === 'proposed' ? h('div', { class: 'row' }, h('button', { class: 'small', onclick: () => decide(k, 'approve') }, 'Approve'), h('button', { class: 'small danger', onclick: () => decide(k, 'reject') }, 'Reject')) : null);
  return [h('h3', null, 'Learned for this user'),
    learned.length ? learned.map(card) : h('p', { class: 'muted' }, 'None yet. The deep pass proposes skills from rule and preference notes; a gate (replay A/B by default) decides whether they go live.'),
    h('h3', null, 'Built-in'), builtin.map(card)];
}

/* ------------------------------------------------------------------ dreaming tab */

const dreamTimeline = new Timeline($('#dream-steps'), $('#dream-waterfall'), null);

async function renderDreaming() {
  try {
    const d = await api(userPath('/dream/runs'));
    const debt = d.signals.debt;
    $('#scheduler-card').replaceChildren(...nodes(
      h('h3', null, 'Scheduler'),
      kv([['policy', d.policy], ['deep pass at debt', d.threshold.toFixed(2) + (d.state ? ' (learned)' : ' (default)')], ['memory debt now', debt]]),
      h('div', { class: 'meter', title: `${debt} of ${d.threshold.toFixed(2)}` }, h('div', { style: { width: `${Math.min(100, (debt / d.threshold) * 100)}%`, background: debt >= d.threshold ? 'var(--warn)' : 'var(--accent)' } })),
      table(['signal', 'value'], [['sessions waiting for the light pass', d.signals.pending_sessions], ['sessions since the last deep pass', d.signals.sessions_since_deep],
        ['unconfirmed notes (×0.5)', d.signals.unconfirmed_notes], ['notes changed since the deep pass (×0.1)', d.signals.notes_changed_since_deep]]),
      h('p', { class: 'muted' }, `If a session ended now: light ${d.next_decision.light ? 'yes' : 'no'}, deep ${d.next_decision.deep ? 'yes' : 'no'} (${d.next_decision.reason}).`),
      d.state ? h('p', { class: 'muted' }, `Last correction rate ${d.state.last_rate == null ? '—' : (d.state.last_rate * 100).toFixed(0) + '%'}: the threshold shrinks when the deep pass corrects many notes and grows when it corrects few.`) : null));
    $('#run-history').replaceChildren(d.runs.length ? table(['run', 'finished', 'result'], d.runs.map((r) => [h('span', { class: 'mono' }, r.id), r.finished_at ? fmtTime(r.finished_at) : h('span', { class: 'tag warn' }, 'interrupted'), statsLine(r.stats)]))
      : h('p', { class: 'muted' }, 'No runs yet.'));
  } catch (err) { toast(err.message, true); }
}

async function runDream() {
  if (state.busy) return;
  setBusy(true);
  dreamTimeline.reset();
  try {
    let result = null;
    await streamPost(userPath('/dream/stream'), { mode: $('#dream-mode').value }, (name, data) => {
      if (name === 'step') dreamTimeline.add(data);
      else if (name === 'done') result = data;
      else if (name === 'error') throw new Error([data.title, data.detail].filter(Boolean).join(': '));
    });
    dreamTimeline.finish();
    toast(result?.runs?.length ? `Dreaming finished: ${result.runs.map((r) => r.kind).join(' + ')}` : 'Nothing to do');
  } catch (err) { dreamTimeline.fail(err.message); } finally { setBusy(false); renderDreaming(); }
}

/* ------------------------------------------------------------------ data tab */

async function renderData() {
  const sel = $('#forget-target');
  try {
    const sessions = await api(userPath('/sessions?limit=500'));
    sel.replaceChildren(h('option', { value: '' }, `the whole user "${state.user}"`), ...sessions.items.map((s) => h('option', { value: s.id }, `session ${s.id}`)));
  } catch (err) { toast(err.message, true); }
  $('#forget-real').disabled = true;
  $('#forget-result').replaceChildren();
  try {
    const [ready, health] = await Promise.all([fetch('/readyz').then((r) => r.json()), fetch('/healthz').then((r) => r.json())]);
    $('#server-info').replaceChildren(...nodes(kv([['version', health.version], ['status', ready.status], ['model backend', ready.llm], ['model', ready.model], ['embedder', ready.embedder]]),
      h('p', null, h('a', { href: '/docs', target: '_blank' }, 'API docs (Swagger)'), ' · ', h('a', { href: '/redoc', target: '_blank' }, 'ReDoc'))));
  } catch { /* shown in the header too */ }
}

async function ingest(text) {
  let sessions;
  try { sessions = JSON.parse(text); } catch (err) { toast(`Not valid JSON: ${err.message}`, true); return; }
  if (!Array.isArray(sessions)) sessions = sessions.sessions || [sessions];
  try {
    const r = await api('/ingest', { method: 'POST', body: { sessions } });
    $('#ingest-result').textContent = `${r.sessions_added} new sessions, ${r.turns_added} new turns (${r.sessions_seen} sessions seen)`;
    await loadUsers();
    refreshChatSide();
    toast('Ingested. Run dreaming to turn the transcripts into memory.');
  } catch (err) { toast(err.message, true); }
}

async function forget(dryRun) {
  const target = $('#forget-target').value;
  const path = target ? userPath(`/sessions/${enc(target)}`) : userPath();
  if (!dryRun && !confirm(`Permanently forget ${target ? 'session ' + target : 'everything about ' + state.user}? This cannot be undone.`)) return;
  try {
    const r = await api(`${path}?dry_run=${dryRun}`, { method: 'DELETE' });
    $('#forget-result').replaceChildren(...nodes(h('p', null, dryRun ? 'Dry run: nothing deleted yet. This would remove:' : 'Deleted:'),
      table(['layer', 'count'], Object.entries(r).filter(([k]) => k !== 'dry_run').map(([k, v]) => [k.replaceAll('_', ' '), v]))));
    $('#forget-real').disabled = !dryRun;
    if (!dryRun) { toast('Forgotten'); await loadUsers(); refreshChatSide(); renderData(); }
  } catch (err) { toast(err.message, true); }
}

/* ------------------------------------------------------------------ evaluation tab */

const pct = (x) => (x == null ? '—' : `${(100 * x).toFixed(1)}%`);
const EVAL_HELP = [
  'uv run agent-memory eval plan            # sizes and a token estimate, no model calls',
  'uv run agent-memory eval run             # LongMemEval with gpt-5.5 (asks before spending)',
  'uv run agent-memory --llm offline eval run --config evals/smoke.toml   # free pipeline check',
].join('\n');

async function renderEval() {
  const sel = $('#eval-run');
  const body = $('#eval-body');
  try {
    const runs = await api('/eval/runs');
    if (!runs.length) {
      sel.replaceChildren();
      body.replaceChildren(h('div', { class: 'card' }, h('p', null, 'No evaluation runs yet.'), pre(EVAL_HELP)));
      return;
    }
    const current = sel.value || store.get('am.evalRun') || runs.at(-1).name;
    sel.replaceChildren(...runs.map((r) => h('option', { value: r.name, selected: r.name === current },
      `${r.name} · ${r.dataset} · ${r.questions} questions${r.llm === 'offline' ? ' · offline stub' : ''}`)));
    const r = await api(`/eval/runs/${enc(sel.value)}`);
    const systems = Object.values(r.systems);
    const strata = [...new Set(systems.flatMap((s) => Object.keys(s.by_type)))].sort();
    const bar = (x) => h('div', { class: 'bar-cell' }, h('div', { class: 'meter' }, h('div', { style: { width: `${(x || 0) * 100}%` } })), pct(x));
    const cfg = r.manifest.config;
    body.replaceChildren(...nodes(
      cfg.llm === 'offline' ? h('div', { class: 'banner' }, 'Offline smoke run: the model and the judge are the deterministic stub. These numbers test the pipeline, not memory quality.') : null,
      h('div', { class: 'card' }, h('h3', null, 'Accuracy'),
        h('p', { class: 'muted' }, `${r.questions} questions from ${r.manifest.dataset.file} (revision ${r.manifest.dataset.revision.slice(0, 10)}), `
          + `answer model ${cfg.llm === 'offline' ? 'offline stub' : cfg.model}, judge ${cfg.llm === 'offline' ? 'offline stub' : cfg.grader_model}, official LongMemEval judge prompts.`),
        table(['system', 'accuracy', 'answerable', ...strata, 'errors'], systems.map((s) => [h('b', null, s.system), bar(s.accuracy), pct(s.accuracy_answerable),
          ...strata.map((k) => (s.by_type[k] ? `${pct(s.by_type[k].accuracy)} (${s.by_type[k].n})` : '—')), s.errors]))),
      Object.keys(r.comparisons).length ? h('div', { class: 'card' }, h('h3', null, `Compared with ${r.reference} (paired, same questions)`),
        table(['system', `Δ accuracy (${r.reference} − system)`, '95% bootstrap CI', 'McNemar p', `only ${r.reference} right / only system right`],
          Object.entries(r.comparisons).map(([k, c]) => [k, pct(c.bootstrap.diff), `[${pct(c.bootstrap.low)}, ${pct(c.bootstrap.high)}]`, c.mcnemar.p, `${c.mcnemar.only_a} / ${c.mcnemar.only_b}`]))) : null,
      systems.some((s) => s.citations) ? h('div', { class: 'card' }, h('h3', null, 'Citations (answerable questions)'),
        table(['system', 'answers citing', 'session precision', 'session recall', 'turn precision', 'turn recall'],
          systems.filter((s) => s.citations).map((s) => [s.system, `${s.citations.answers_with_citations}/${s.citations.n}`, pct(s.citations.session_precision),
            pct(s.citations.session_recall), pct(s.citations.turn_precision), pct(s.citations.turn_recall)]))) : null,
      h('div', { class: 'card' }, h('h3', null, 'Retrieval, latency and tokens per question'),
        table(['system', 'evidence sessions reaching the model', 'latency p50 / p95', 'input tokens (uncached + cached)', 'output tokens', 'cost'],
          systems.map((s) => [s.system, pct(s.retrieval_session_recall), `${fmtMs(s.latency_ms.p50)} / ${fmtMs(s.latency_ms.p95)}`,
            `${s.answer_tokens_per_question.input_tokens || 0} + ${s.answer_tokens_per_question.cache_read_input_tokens || 0}`,
            s.answer_tokens_per_question.output_tokens || 0, s.answer_cost_per_question == null ? '—' : `$${s.answer_cost_per_question.toFixed(4)}`]))),
      Object.keys(r.memory_builds).length ? h('div', { class: 'card' }, h('h3', null, 'Memory builds (once per user, before any question)'),
        table(['build', 'questions', 'time', 'model calls', 'notes', 'cost'], Object.entries(r.memory_builds).map(([k, b]) => [k, b.questions, `${b.seconds_mean} s`,
          b.llm_calls_mean, b.notes_mean, b.cost_per_question == null ? '—' : `$${b.cost_per_question.toFixed(3)}`]))) : null,
      h('div', { class: 'card' }, h('h3', null, 'Deviations from the official protocol'), h('ul', null, r.manifest.deviations.map((d) => h('li', null, d))))));
  } catch (err) { body.replaceChildren(h('p', { class: 'muted' }, err.message)); }
}

/* ------------------------------------------------------------------ wiring */

function refreshActiveTab() {
  const tab = $('.tabs button.active').dataset.tab;
  if (tab === 'memory') renderMemory();
  else if (tab === 'dreaming') renderDreaming();
  else if (tab === 'data') renderData();
  else if (tab === 'eval') renderEval();
}

function bind() {
  $$('.tabs button').forEach((b) => b.addEventListener('click', () => {
    $$('.tabs button').forEach((x) => x.classList.toggle('active', x === b));
    $$('.tab').forEach((t) => t.classList.toggle('active', t.id === `tab-${b.dataset.tab}`));
    refreshActiveTab();
  }));
  $$('.subtabs button').forEach((b) => b.addEventListener('click', () => {
    $$('.subtabs button').forEach((x) => x.classList.toggle('active', x === b));
    state.memTab = b.dataset.mem;
    renderMemory();
  }));
  $('#user-select').addEventListener('change', (e) => selectUser(e.target.value));
  $('#new-user').addEventListener('click', async () => {
    const id = (prompt('New user id (letters, digits, - or _):') || '').trim();
    if (!id) return;
    state.user = id;
    await loadUsers();
    selectUser(id);
  });
  $('#api-key').addEventListener('click', askForKey);
  $('#new-session').addEventListener('click', newSession);
  $('#composer').addEventListener('submit', sendMessage);
  $('#message-input').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); } });
  $('#end-session').addEventListener('click', endSession);
  $('#dream-run').addEventListener('click', runDream);
  $('#load-demo').addEventListener('click', async () => { $('#ingest-text').value = await (await fetch('demo-sessions.json')).text(); });
  $('#ingest-file').addEventListener('change', async (e) => { const f = e.target.files[0]; if (f) $('#ingest-text').value = await f.text(); });
  $('#ingest').addEventListener('click', () => ingest($('#ingest-text').value));
  $('#forget-dry').addEventListener('click', () => forget(true));
  $('#forget-real').addEventListener('click', () => forget(false));
  $('#eval-run').addEventListener('change', (e) => { store.set('am.evalRun', e.target.value); renderEval(); });
  $('#forget-target').addEventListener('change', () => { $('#forget-real').disabled = true; $('#forget-result').replaceChildren(); });
}

async function init() {
  bind();
  $('#now-input').max = '2100-01-01';
  try {
    const ready = await fetch('/readyz').then((r) => r.json());
    state.ready = ready;
    const badge = $('#backend');
    badge.textContent = ready.llm === 'offline' ? 'offline stub model' : `${ready.model} · ${ready.embedder}`;
    badge.className = `badge ${ready.llm === 'offline' ? 'offline' : 'live'}`;
    badge.title = ready.llm === 'offline' ? 'Deterministic stand-in for the model: for trying the pipeline without an API key, not for judging quality' : `backend ${ready.llm}`;
  } catch { $('#backend').textContent = 'server unreachable'; }
  await loadUsers();
  await selectUser(state.user);
}

init();
