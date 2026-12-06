'use strict';

// Mirrors train.py: same 784 -> hidden -> 10 network, same normalisation, but
// written against flat arrays so it runs on a phone without any dependencies.

const PAD = 280;
const GRID = 28;
const CELL = PAD / GRID;
const BRUSH = 22;
const INK_THRESHOLD = 0.05;

const pad = document.getElementById('pad');
const padCtx = pad.getContext('2d', { willReadFrequently: true });
const preview = document.getElementById('preview');
const previewCtx = preview.getContext('2d');
const resultsEl = document.getElementById('results');
const statusEl = document.getElementById('status');
const clearBtn = document.getElementById('clear');

let model = null;
let drawing = false;
let lastPoint = null;
let queued = false;

function blankPad() {
  padCtx.fillStyle = '#ffffff';
  padCtx.fillRect(0, 0, PAD, PAD);
  padCtx.lineWidth = BRUSH;
  padCtx.lineCap = 'round';
  padCtx.lineJoin = 'round';
  padCtx.strokeStyle = '#000000';
}

function toPadPoint(event) {
  const rect = pad.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (PAD / rect.width),
    y: (event.clientY - rect.top) * (PAD / rect.height),
  };
}

function dot(point) {
  padCtx.beginPath();
  padCtx.arc(point.x, point.y, BRUSH / 2, 0, Math.PI * 2);
  padCtx.fillStyle = '#000000';
  padCtx.fill();
}

function line(from, to) {
  padCtx.beginPath();
  padCtx.moveTo(from.x, from.y);
  padCtx.lineTo(to.x, to.y);
  padCtx.stroke();
}

pad.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  drawing = true;
  lastPoint = toPadPoint(event);
  try {
    pad.setPointerCapture(event.pointerId);
  } catch {
    // Some inputs (and synthetic events) have no capturable pointer; drawing still works.
  }
  dot(lastPoint);
  schedule();
});

pad.addEventListener('pointermove', (event) => {
  if (!drawing) return;
  const point = toPadPoint(event);
  line(lastPoint, point);
  lastPoint = point;
  schedule();
});

function stopDrawing() {
  drawing = false;
  lastPoint = null;
}

pad.addEventListener('pointerup', () => {
  stopDrawing();
  schedule();
});
pad.addEventListener('pointercancel', stopDrawing);

clearBtn.addEventListener('click', () => {
  blankPad();
  queued = false;
  update();
});

// Coalesce rapid pointer events so we predict at most once per frame.
function schedule() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    update();
  });
}

// Average each 10x10 block of the canvas into one MNIST pixel.
function readInk() {
  const { data } = padCtx.getImageData(0, 0, PAD, PAD);
  const ink = new Float32Array(GRID * GRID);

  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      let total = 0;
      for (let dy = 0; dy < CELL; dy++) {
        for (let dx = 0; dx < CELL; dx++) {
          const x = col * CELL + dx;
          const y = row * CELL + dy;
          total += (255 - data[(y * PAD + x) * 4]) / 255;
        }
      }
      ink[row * GRID + col] = total / (CELL * CELL);
    }
  }
  return ink;
}

function sampleBilinear(image, size, x, y) {
  const clamp = (value) => Math.min(size - 1, Math.max(0, value));
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const tx = x - x0;
  const ty = y - y0;

  const p00 = image[clamp(y0) * size + clamp(x0)];
  const p10 = image[clamp(y0) * size + clamp(x0 + 1)];
  const p01 = image[clamp(y0 + 1) * size + clamp(x0)];
  const p11 = image[clamp(y0 + 1) * size + clamp(x0 + 1)];

  return (p00 * (1 - tx) + p10 * tx) * (1 - ty) + (p01 * (1 - tx) + p11 * tx) * ty;
}

// MNIST digits are size-normalised (largest side 20px) and centre-of-mass
// centred. Doing the same to a drawing is the difference between 60% and 95%.
function fitDigit(ink) {
  let minRow = GRID;
  let maxRow = -1;
  let minCol = GRID;
  let maxCol = -1;

  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      if (ink[row * GRID + col] > INK_THRESHOLD) {
        minRow = Math.min(minRow, row);
        maxRow = Math.max(maxRow, row);
        minCol = Math.min(minCol, col);
        maxCol = Math.max(maxCol, col);
      }
    }
  }

  if (maxRow < 0) return null;

  const cropH = maxRow - minRow + 1;
  const cropW = maxCol - minCol + 1;
  const scale = 20 / Math.max(cropH, cropW);
  const outH = Math.max(1, Math.round(cropH * scale));
  const outW = Math.max(1, Math.round(cropW * scale));

  const out = new Float32Array(GRID * GRID);
  const offsetRow = Math.floor((GRID - outH) / 2);
  const offsetCol = Math.floor((GRID - outW) / 2);

  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const sourceX = minCol + (x + 0.5) / scale - 0.5;
      const sourceY = minRow + (y + 0.5) / scale - 0.5;
      out[(offsetRow + y) * GRID + offsetCol + x] =
        sampleBilinear(ink, GRID, sourceX, sourceY);
    }
  }

  centreOfMass(out);
  return out;
}

function centreOfMass(image) {
  let sumRow = 0;
  let sumCol = 0;
  let total = 0;

  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      const value = image[row * GRID + col];
      sumRow += value * row;
      sumCol += value * col;
      total += value;
    }
  }

  if (total <= 0) return;

  const shiftRow = Math.round(13.5 - sumRow / total);
  const shiftCol = Math.round(13.5 - sumCol / total);
  if (shiftRow === 0 && shiftCol === 0) return;

  const copy = Float32Array.from(image);
  image.fill(0);

  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      const newRow = row + shiftRow;
      const newCol = col + shiftCol;
      if (newRow >= 0 && newRow < GRID && newCol >= 0 && newCol < GRID) {
        image[newRow * GRID + newCol] = copy[row * GRID + col];
      }
    }
  }
}

function forward(ink) {
  const [inputSize, hiddenSize, outputSize] = model.sizes;
  const x = new Float32Array(inputSize);

  for (let i = 0; i < inputSize; i++) {
    x[i] = (ink[i] - model.mean) / model.std;
  }

  const hidden = new Float32Array(hiddenSize);
  for (let j = 0; j < hiddenSize; j++) {
    let sum = model.b1[j];
    for (let i = 0; i < inputSize; i++) {
      sum += x[i] * model.W1[i * hiddenSize + j];
    }
    hidden[j] = sum > 0 ? sum : 0;
  }

  const logits = new Float32Array(outputSize);
  for (let k = 0; k < outputSize; k++) {
    let sum = model.b2[k];
    for (let j = 0; j < hiddenSize; j++) {
      sum += hidden[j] * model.W2[j * outputSize + k];
    }
    logits[k] = sum;
  }

  let max = -Infinity;
  for (const value of logits) max = Math.max(max, value);

  const probs = new Float32Array(outputSize);
  let total = 0;
  for (let k = 0; k < outputSize; k++) {
    probs[k] = Math.exp(logits[k] - max);
    total += probs[k];
  }
  for (let k = 0; k < outputSize; k++) probs[k] /= total;

  return probs;
}

function renderPreview(ink) {
  const image = previewCtx.createImageData(GRID, GRID);

  for (let i = 0; i < ink.length; i++) {
    const value = Math.round(Math.min(1, Math.max(0, ink[i])) * 255);
    image.data[i * 4] = value;
    image.data[i * 4 + 1] = value;
    image.data[i * 4 + 2] = value;
    image.data[i * 4 + 3] = 255;
  }
  previewCtx.putImageData(image, 0, 0);
}

function renderResults(probs) {
  const ranked = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
  resultsEl.replaceChildren();

  for (const digit of ranked.slice(0, 3)) {
    const percent = probs[digit] * 100;
    const item = document.createElement('li');

    const label = document.createElement('span');
    label.className = 'digit';
    label.textContent = String(digit);

    const bar = document.createElement('span');
    bar.className = 'bar';
    const fill = document.createElement('span');
    fill.style.width = `${percent.toFixed(1)}%`;
    bar.append(fill);

    const pct = document.createElement('span');
    pct.className = 'pct';
    pct.textContent = `${percent.toFixed(1)}%`;

    item.append(label, bar, pct);
    resultsEl.append(item);
  }
}

function renderEmpty(message) {
  resultsEl.replaceChildren();
  const item = document.createElement('li');
  item.className = 'empty';
  item.textContent = message;
  resultsEl.append(item);
}

function update() {
  const ink = readInk();
  const total = ink.reduce((sum, value) => sum + value, 0);

  if (total < 0.5) {
    renderEmpty('waiting for a digit…');
    previewCtx.clearRect(0, 0, GRID, GRID);
    return;
  }

  const fitted = fitDigit(ink) || ink;
  renderPreview(fitted);

  if (!model) return;

  renderResults(forward(fitted));
  statusEl.textContent = 'model: 784 → 128 → 10';
}

blankPad();
renderEmpty('waiting for a digit…');

fetch('weights.json')
  .then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then((data) => {
    model = data;
    statusEl.textContent = 'model: 784 → 128 → 10';
    update();
  })
  .catch((error) => {
    statusEl.textContent = `could not load weights.json (${error.message})`;
  });
