import { Multimodal3DSpace } from '/static/js/mm3d.js';

const els = {
  statusPill: document.getElementById('statusPill'),
  kpiDocs: document.getElementById('kpiDocs'),
  kpiAcc: document.getElementById('kpiAcc'),
  kpiBoxes: document.getElementById('kpiBoxes'),
  kpiAvgBoxes: document.getElementById('kpiAvgBoxes'),
  kpiConf: document.getElementById('kpiConf'),
  catSelect: document.getElementById('catSelect'),
  docCount: document.getElementById('docCount'),
  docList: document.getElementById('docList'),
  docTitle: document.getElementById('docTitle'),
  docMeta: document.getElementById('docMeta'),
  docImg: document.getElementById('docImg'),
  docSvg: document.getElementById('docSvg'),
  hoverText: document.getElementById('hoverText'),
  visGrid: document.getElementById('visGrid'),
  ragForm: document.getElementById('ragForm'),
  ragInput: document.getElementById('ragInput'),
  ragAnswer: document.getElementById('ragAnswer'),
  hover3d: document.getElementById('hover3d'),
  uploadInput: document.getElementById('uploadInput'),
  themeBtn: document.getElementById('themeBtn'),
};

let docs = [];
let scene3d = null;

function esc(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

async function init() {
  scene3d = new Multimodal3DSpace(
    document.getElementById('mm3d'),
    (docId) => loadDoc(docId),
    (msg) => { els.hover3d.textContent = msg; }
  );

  const [metrics, allDocs] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/docs').then((r) => r.json()),
  ]);

  docs = allDocs || [];
  els.statusPill.textContent = `${metrics.total_documents} docs · ${(metrics.cv_accuracy_5fold * 100).toFixed(1)}% CV`;
  els.kpiDocs.textContent = metrics.total_documents;
  els.kpiAcc.textContent = `${(metrics.cv_accuracy_5fold * 100).toFixed(1)}%`;
  els.kpiBoxes.textContent = metrics.total_ocr_boxes.toLocaleString();
  els.kpiAvgBoxes.textContent = `${metrics.avg_boxes_per_doc} boxes / page`;
  els.kpiConf.textContent = `${(metrics.mean_ocr_conf * 100).toFixed(1)}%`;

  scene3d.renderDocs(docs);
  renderList();
  bindEvents();
  if (docs.length) await loadDoc(docs[0].doc_id);
  await runRag();
}

function renderList() {
  const cat = els.catSelect.value;
  const filtered = cat === 'all' ? docs : docs.filter((d) => d.category === cat);
  els.docCount.textContent = `${filtered.length} docs`;
  els.docList.innerHTML = filtered.map((d) => `
    <button type="button" class="doc-item" data-id="${esc(d.doc_id)}">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="cat-pill">${esc(d.category)}</span>
        <span style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted)">${d.num_boxes} boxes</span>
      </div>
      <div style="font-family:var(--font-mono);font-size:12px;margin-top:4px;overflow:hidden;text-overflow:ellipsis">${esc(d.doc_id)}</div>
    </button>
  `).join('');

  els.docList.querySelectorAll('.doc-item').forEach((b) => {
    b.addEventListener('click', () => loadDoc(b.dataset.id));
  });
}

async function loadDoc(docId) {
  const d = await fetch(`/api/doc/${encodeURIComponent(docId)}`).then((r) => r.json());
  d.imageUrl = `/api/image/${d.rel_path}`;
  renderDoc(d);
}

function renderDoc(d) {
  els.docTitle.textContent = d.doc_id;
  els.docMeta.textContent = `${d.category} · ${d.width}×${d.height}px · ${d.num_boxes} OCR boxes · ${d.word_count} words`;
  els.docImg.src = d.imageUrl;
  els.docSvg.setAttribute('viewBox', `0 0 ${d.width} ${d.height}`);

  els.docSvg.innerHTML = (d.boxes || []).map((b, i) => {
    const pts = b.polygon.map((p) => `${p[0]},${p[1]}`).join(' ');
    return `<polygon class="ocr-poly" data-idx="${i}" points="${pts}"></polygon>`;
  }).join('');

  els.docSvg.querySelectorAll('.ocr-poly').forEach((poly) => {
    poly.addEventListener('mouseenter', () => {
      const b = d.boxes[Number(poly.dataset.idx)];
      els.hoverText.textContent = `"${b.text}" · conf ${(b.confidence * 100).toFixed(1)}%`;
    });
  });

  const v = d.visual || {};
  els.visGrid.innerHTML = `
    <div class="vis-stat">Ink Density: <strong>${((v.ink_density || 0) * 100).toFixed(1)}%</strong></div>
    <div class="vis-stat">Top/Bot Ink: <strong>${v.top_bot_ratio ?? '—'}</strong></div>
    <div class="vis-stat">Edge H/V: <strong>${v.edge_hv_ratio ?? '—'}</strong></div>
    <div class="vis-stat">OCR Conf: <strong>${((d.mean_ocr_conf || 0) * 100).toFixed(1)}%</strong></div>
  `;
}

async function runRag() {
  const query = els.ragInput.value.trim();
  if (!query) return;
  const res = await fetch('/api/rag/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: 4 }),
  }).then((r) => r.json());

  els.ragAnswer.innerHTML = esc(res.answer).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  if (res.hits?.length) await loadDoc(res.hits[0].doc_id);
}

async function handleUpload(file) {
  if (!file) return;
  const form = new FormData();
  form.append('file', file);
  const res = await fetch('/api/analyze', { method: 'POST', body: form }).then((r) => r.json());
  res.imageUrl = URL.createObjectURL(file);
  renderDoc(res);
  els.ragAnswer.textContent = `Uploaded document classified as "${res.category}" (${(res.confidence * 100).toFixed(1)}% confidence).`;
}

function bindEvents() {
  els.catSelect.addEventListener('change', renderList);
  els.ragForm.addEventListener('submit', (e) => { e.preventDefault(); runRag(); });
  els.uploadInput.addEventListener('change', (e) => handleUpload(e.target.files[0]));
  els.themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });
}

init();
