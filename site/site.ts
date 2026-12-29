import {
  NeuralNetwork,
  generateDataset,
  type ActivationKind,
  type DatasetKind,
  type Sample2D,
} from '../src/ann';

const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';

const root = document.documentElement;
const themeBtn = document.getElementById('theme-toggle');

function isDark(): boolean {
  if (root.dataset.theme === 'dark') return true;
  if (root.dataset.theme === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

function renderThemeIcon(): void {
  if (themeBtn) themeBtn.innerHTML = isDark() ? SUN : MOON;
}

const savedTheme = localStorage.getItem('ann-theme');
if (savedTheme === 'dark' || savedTheme === 'light') root.dataset.theme = savedTheme;
renderThemeIcon();

themeBtn?.addEventListener('click', () => {
  const next = isDark() ? 'light' : 'dark';
  root.dataset.theme = next;
  localStorage.setItem('ann-theme', next);
  renderThemeIcon();
  renderAll();
});

/* ── State ────────────────────────────────────────────────────────────────── */

let datasetKind: DatasetKind = 'classic-2014';
let dataset: Sample2D[] = generateDataset(datasetKind, 42);
let hiddenLayers: number[] = [3];
let activation: ActivationKind = 'tanh';
let learningRate = 0.25;
let activeClass = 1;
let showHyperplanes = true;
let rafId: number | null = null;
let net = new NeuralNetwork({ hiddenLayers, activation, learningRate, seed: 42 });
let probePoint: [number, number] = [0.2, 0.2];

const canvas = document.getElementById('ann-canvas') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;
const svgNet = document.getElementById('ann-svg')!;
const CW = 440;
const CH = 360;

function setupCanvas(): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = CW * dpr;
  canvas.height = CH * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function worldToCanvas(x: number, y: number): [number, number] {
  return [((x + 1) / 2) * CW, ((1 - y) / 2) * CH];
}

function canvasToWorld(px: number, py: number): [number, number] {
  return [(px / CW) * 2 - 1, 1 - (py / CH) * 2];
}

function drawDecisionCanvas(): void {
  const dark = isDark();
  const step = 6;
  ctx.clearRect(0, 0, CW, CH);

  for (let py = 0; py < CH; py += step) {
    for (let px = 0; px < CW; px += step) {
      const [wx, wy] = canvasToWorld(px + step * 0.5, py + step * 0.5);
      const out = net.forward(wx, wy);
      // Blue (Class 0) <-> Neutral (0.5) <-> Orange (Class 1)
      const distFromMid = Math.abs(out - 0.5) * 2;
      const alpha = 0.06 + distFromMid * (dark ? 0.42 : 0.34);
      ctx.fillStyle = out >= 0.5
        ? `rgba(249, 115, 22, ${alpha.toFixed(3)})`
        : `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
      ctx.fillRect(px, py, step, step);
    }
  }

  // Axes
  ctx.strokeStyle = dark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(CW / 2, 0);
  ctx.lineTo(CW / 2, CH);
  ctx.moveTo(0, CH / 2);
  ctx.lineTo(CW, CH / 2);
  ctx.stroke();

  // First hidden layer linear hyperplanes (w0*x + w1*y + b = 0) honoring 2014 matplotlib script!
  if (showHyperplanes && net.layers.length > 0) {
    const first = net.layers[0];
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.25;
    first.neurons.forEach((n, idx) => {
      const [w0, w1] = n.weights;
      const b = n.bias;
      if (Math.abs(w1) < 1e-4 && Math.abs(w0) < 1e-4) return;
      ctx.strokeStyle = dark ? 'rgba(255,255,255,0.34)' : 'rgba(17,17,19,0.28)';
      let p1: [number, number];
      let p2: [number, number];
      if (Math.abs(w1) >= Math.abs(w0)) {
        const y1 = (-b - w0 * -1) / w1;
        const y2 = (-b - w0 * 1) / w1;
        p1 = worldToCanvas(-1, y1);
        p2 = worldToCanvas(1, y2);
      } else {
        const x1 = (-b - w1 * -1) / w0;
        const x2 = (-b - w1 * 1) / w0;
        p1 = worldToCanvas(x1, -1);
        p2 = worldToCanvas(x2, 1);
      }
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();
      ctx.fillStyle = dark ? 'rgba(255,255,255,0.55)' : 'rgba(17,17,19,0.55)';
      ctx.font = '600 10px "Paper Mono", monospace';
      ctx.fillText(`H${idx + 1}`, Math.max(8, Math.min(CW - 24, p2[0] - 18)), Math.max(14, Math.min(CH - 8, p2[1])));
    });
    ctx.restore();
  }

  // Dataset samples
  for (const s of dataset) {
    const [cx, cy] = worldToCanvas(s.x, s.y);
    ctx.save();
    ctx.fillStyle = s.target === 1 ? '#f97316' : '#2563eb';
    ctx.strokeStyle = dark ? '#0c0c0e' : '#ffffff';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Evaluate probe point so SVG shows its live activations
  net.forward(probePoint[0], probePoint[1]);
}

function renderNetworkSvg(): void {
  const dark = isDark();
  const sw = 540;
  const sh = 360;
  const arch = net.architecture;
  const numCols = arch.length;
  const padX = 64;
  const padY = 46;

  const coords: Array<Array<{ x: number; y: number }>> = [];
  for (let l = 0; l < numCols; l++) {
    const count = arch[l];
    const x = padX + (l / (numCols - 1)) * (sw - padX * 2);
    const col: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < count; i++) {
      const y = count === 1 ? sh / 2 : padY + (i / (count - 1)) * (sh - padY * 2);
      col.push({ x, y });
    }
    coords.push(col);
  }

  const parts: string[] = [];

  // Layer headers
  const layerNames = arch.map((n, idx) =>
    idx === 0 ? 'Input (2)' : idx === arch.length - 1 ? 'Output (1)' : `Hidden ${idx} (${n})`,
  );
  layerNames.forEach((lbl, idx) => {
    const x = coords[idx][0].x;
    parts.push(
      `<text x="${x.toFixed(1)}" y="20" text-anchor="middle" fill="currentColor" opacity="0.55" font-size="10.5" font-family="Paper Mono, monospace">${lbl}</text>`,
    );
  });

  // Edges (colored by weight sign, width by |w|)
  for (let l = 0; l < net.layers.length; l++) {
    const layer = net.layers[l];
    for (let j = 0; j < layer.neurons.length; j++) {
      const n = layer.neurons[j];
      const to = coords[l + 1][j];
      for (let i = 0; i < n.weights.length; i++) {
        const from = coords[l][i];
        const w = n.weights[i];
        const mag = Math.min(4.5, 0.7 + Math.abs(w) * 1.1);
        const color = w >= 0 ? '#38bdf8' : '#ef4444';
        const op = Math.min(0.95, 0.25 + Math.abs(w) * 0.22);
        const mx = (from.x + to.x) * 0.5;
        const my = (from.y + to.y) * 0.5;
        parts.push(
          `<g><line x1="${from.x.toFixed(1)}" y1="${from.y.toFixed(1)}" x2="${to.x.toFixed(1)}" y2="${to.y.toFixed(1)}" stroke="${color}" stroke-width="${mag.toFixed(2)}" stroke-opacity="${op.toFixed(2)}" /><title>w = ${w.toFixed(3)} · ∂L/∂w = ${(n.lastGradW[i] ?? 0).toFixed(4)}</title></g>`,
        );
        if (arch.length <= 3 && layer.neurons.length <= 4) {
          parts.push(
            `<text x="${mx.toFixed(1)}" y="${(my - 3).toFixed(1)}" text-anchor="middle" fill="${color}" font-size="9" font-family="Paper Mono, monospace" opacity="0.85">${w.toFixed(2)}</text>`,
          );
        }
      }
    }
  }

  // Input nodes
  const inputLabels = ['x₁', 'x₂'];
  coords[0].forEach((pos, idx) => {
    const val = net.lastInput[idx];
    const fill = dark ? '#18181b' : '#ffffff';
    parts.push(`
      <g>
        <circle cx="${pos.x.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="22" fill="${fill}" stroke="currentColor" stroke-width="1.5" />
        <text x="${pos.x.toFixed(1)}" y="${(pos.y - 3).toFixed(1)}" text-anchor="middle" fill="currentColor" font-size="11" font-weight="600" font-family="Paper Mono, monospace">${inputLabels[idx]}</text>
        <text x="${pos.x.toFixed(1)}" y="${(pos.y + 11).toFixed(1)}" text-anchor="middle" fill="currentColor" opacity="0.65" font-size="9.5" font-family="Paper Mono, monospace">${val.toFixed(2)}</text>
      </g>
    `);
  });

  // Hidden + Output nodes
  for (let l = 0; l < net.layers.length; l++) {
    const layer = net.layers[l];
    const isOut = l === net.layers.length - 1;
    layer.neurons.forEach((n, j) => {
      const pos = coords[l + 1][j];
      const norm = layer.activation === 'tanh' ? (n.a + 1) * 0.5 : Math.max(0, Math.min(1, n.a));
      const tint = norm >= 0.5
        ? `rgba(249, 115, 22, ${(0.18 + (norm - 0.5) * 1.1).toFixed(2)})`
        : `rgba(37, 99, 235, ${(0.18 + (0.5 - norm) * 1.1).toFixed(2)})`;
      const name = isOut ? 'ŷ' : `H${l + 1}.${j + 1}`;
      parts.push(`
        <g>
          <circle cx="${pos.x.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="23" fill="${dark ? '#111113' : '#ffffff'}" />
          <circle cx="${pos.x.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="23" fill="${tint}" stroke="${isOut ? '#f97316' : 'currentColor'}" stroke-width="${isOut ? 2 : 1.4}" />
          <text x="${pos.x.toFixed(1)}" y="${(pos.y - 3).toFixed(1)}" text-anchor="middle" fill="currentColor" font-size="10.5" font-weight="600" font-family="Paper Mono, monospace">${name}</text>
          <text x="${pos.x.toFixed(1)}" y="${(pos.y + 11).toFixed(1)}" text-anchor="middle" fill="currentColor" font-size="9.5" font-family="Paper Mono, monospace">${n.a.toFixed(2)}</text>
          <title>${name}: activation=${n.a.toFixed(4)}, bias=${n.bias.toFixed(3)}, delta=${n.delta.toFixed(4)}</title>
        </g>
      `);
    });
  }

  svgNet.innerHTML = parts.join('');
}

function renderLossChart(): void {
  const svg = document.getElementById('chart-loss');
  if (!svg) return;
  const cw = 400;
  const ch = 135;
  const pad = 12;
  const vals = net.lossHistory;
  if (vals.length < 2) {
    svg.innerHTML = `<text x="12" y="70" fill="currentColor" opacity="0.45" font-size="11" font-family="Paper Mono, monospace">Press Train or Step Epoch to watch MSE loss fall…</text>`;
    return;
  }
  const top = Math.max(0.15, ...vals);
  const pts = vals.map((v, i) => {
    const x = pad + (i / (vals.length - 1)) * (cw - pad * 2);
    const y = ch - pad - (v / top) * (ch - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const area = `${pad},${ch - pad} ${pts.join(' ')} ${cw - pad},${ch - pad}`;
  svg.innerHTML = `
    <line x1="${pad}" y1="${ch - pad}" x2="${cw - pad}" y2="${ch - pad}" stroke="currentColor" opacity="0.18" />
    <polygon points="${area}" fill="#f97316" opacity="0.14" />
    <polyline points="${pts.join(' ')}" fill="none" stroke="#f97316" stroke-width="2" stroke-linejoin="round" />
    <text x="${cw - pad}" y="${pad + 10}" text-anchor="end" fill="currentColor" opacity="0.6" font-size="10" font-family="Paper Mono, monospace">MSE ${vals[vals.length - 1].toFixed(4)}</text>
  `;
}

function renderAll(): void {
  drawDecisionCanvas();
  renderNetworkSvg();
  renderLossChart();
  const acc = net.evaluateAccuracy(dataset);
  const loss = net.lossHistory[net.lossHistory.length - 1];
  (document.getElementById('stat-epoch')!).textContent = String(net.epoch);
  (document.getElementById('stat-loss')!).textContent = loss !== undefined ? loss.toFixed(4) : '—';
  (document.getElementById('stat-acc')!).textContent = `${(acc * 100).toFixed(1)}%`;
  (document.getElementById('stat-arch')!).textContent = net.architecture.join('–');
}

function rebuildNet(): void {
  stopTrain();
  net = new NeuralNetwork({ hiddenLayers, activation, learningRate });
  renderAll();
}

function stopTrain(): void {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  const btn = document.getElementById('btn-train');
  if (btn) {
    btn.classList.remove('is-active');
    btn.textContent = 'Train Live';
  }
}

/* ── Controls ─────────────────────────────────────────────────────────────── */

document.getElementById('btn-train')?.addEventListener('click', () => {
  if (rafId !== null) {
    stopTrain();
    return;
  }
  const btn = document.getElementById('btn-train')!;
  btn.classList.add('is-active');
  btn.textContent = 'Pause Training';
  const loop = () => {
    for (let i = 0; i < 4; i++) net.trainEpoch(dataset);
    renderAll();
    rafId = requestAnimationFrame(loop);
  };
  rafId = requestAnimationFrame(loop);
});

document.getElementById('btn-step')?.addEventListener('click', () => {
  stopTrain();
  net.trainEpoch(dataset);
  renderAll();
});

document.getElementById('btn-reset')?.addEventListener('click', rebuildNet);

document.querySelectorAll<HTMLButtonElement>('[data-dataset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    datasetKind = btn.dataset.dataset as DatasetKind;
    document.querySelectorAll('[data-dataset]').forEach((b) => b.classList.remove('is-active'));
    btn.classList.add('is-active');
    dataset = generateDataset(datasetKind, 42);
    rebuildNet();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-arch]').forEach((btn) => {
  btn.addEventListener('click', () => {
    hiddenLayers = btn.dataset.arch!.split('-').map(Number);
    document.querySelectorAll('[data-arch]').forEach((b) => b.classList.remove('is-active'));
    btn.classList.add('is-active');
    rebuildNet();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-act]').forEach((btn) => {
  btn.addEventListener('click', () => {
    activation = btn.dataset.act as ActivationKind;
    document.querySelectorAll('[data-act]').forEach((b) => b.classList.remove('is-active'));
    btn.classList.add('is-active');
    rebuildNet();
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-class]').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeClass = Number(btn.dataset.class);
    document.querySelectorAll('[data-class]').forEach((b) => b.classList.remove('is-active'));
    btn.classList.add('is-active');
  });
});

const lrSlider = document.getElementById('sl-lr') as HTMLInputElement;
const lrOut = document.getElementById('out-lr') as HTMLOutputElement;
lrSlider.addEventListener('input', () => {
  learningRate = Number(lrSlider.value);
  net.learningRate = learningRate;
  lrOut.textContent = learningRate.toFixed(2);
});

const hpCheck = document.getElementById('chk-hyperplanes') as HTMLInputElement;
hpCheck.addEventListener('change', () => {
  showHyperplanes = hpCheck.checked;
  renderAll();
});

canvas.addEventListener('pointermove', (e) => {
  const rect = canvas.getBoundingClientRect();
  probePoint = canvasToWorld(
    ((e.clientX - rect.left) / rect.width) * CW,
    ((e.clientY - rect.top) / rect.height) * CH,
  );
  net.forward(probePoint[0], probePoint[1]);
  renderNetworkSvg();
});

canvas.addEventListener('click', (e) => {
  const rect = canvas.getBoundingClientRect();
  const [x, y] = canvasToWorld(
    ((e.clientX - rect.left) / rect.width) * CW,
    ((e.clientY - rect.top) / rect.height) * CH,
  );
  dataset.push({ x, y, target: activeClass });
  renderAll();
});

/* Mouse-tracking goker footer eyes */
const logo = document.querySelector('.goker-logo');
const leftPupil = logo?.querySelector('[data-pupil="left"]') as HTMLElement | null;
const rightPupil = logo?.querySelector('[data-pupil="right"]') as HTMLElement | null;
if (logo && leftPupil && rightPupil && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const moveEye = (pupil: HTMLElement, ex: number, ey: number, mx: number, my: number) => {
    const angle = Math.atan2(my - ey, mx - ex);
    pupil.style.transform = `translate(${(Math.cos(angle) * 14).toFixed(1)}px, ${(Math.sin(angle) * 14).toFixed(1)}px)`;
  };
  window.addEventListener('pointermove', (e) => {
    const rect = logo.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (546.34 / rect.width);
    const my = (e.clientY - rect.top) * (278.08 / rect.height);
    moveEye(leftPupil, 74.3, 96.5, mx, my);
    moveEye(rightPupil, 195.1, 92.4, mx, my);
  }, { passive: true });
}

setupCanvas();
// Pre-run 40 warm-up epochs so the visitor immediately sees a living learned boundary
for (let i = 0; i < 40; i++) net.trainEpoch(dataset);
renderAll();
