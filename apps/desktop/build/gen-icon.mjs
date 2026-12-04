/**
 * Generate `build/icon.png` with no dependencies.
 *
 * A weave: warm vertical warp threads over acid-lime alphaai rows on an ink field,
 * which is the same mark as the site and the dashboard. electron-builder turns
 * this 512×512 PNG into .ico/.icns for the three platforms.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const SIZE = 512;
const pixels = Buffer.alloc(SIZE * SIZE * 4);

const INK = [8, 9, 11];
const ALPHAAI = [216, 255, 95];
const WARP = [255, 157, 92];

function blend(x, y, color, alpha) {
  if (x < 0 || y < 0 || x >= SIZE || y >= SIZE) return;
  const at = (y * SIZE + x) * 4;
  const base = pixels.subarray(at, at + 4);
  for (let i = 0; i < 3; i += 1) {
    base[i] = Math.round(base[i] * (1 - alpha) + color[i] * alpha);
  }
  base[3] = 255;
}

for (let y = 0; y < SIZE; y += 1) {
  for (let x = 0; x < SIZE; x += 1) {
    const at = (y * SIZE + x) * 4;
    pixels[at] = INK[0];
    pixels[at + 1] = INK[1];
    pixels[at + 2] = INK[2];
    pixels[at + 3] = 255;
  }
}

// Rounded-square field, 4% corner radius.
const radius = Math.round(SIZE * 0.18);
for (let y = 0; y < SIZE; y += 1) {
  for (let x = 0; x < SIZE; x += 1) {
    const dx = Math.max(radius - x, 0, x - (SIZE - 1 - radius));
    const dy = Math.max(radius - y, 0, y - (SIZE - 1 - radius));
    const outside = Math.hypot(dx, dy) > radius;
    if (outside) {
      const at = (y * SIZE + x) * 4;
      pixels[at + 3] = 0;
    }
  }
}

// AlphaAI rows: five horizontal threads.
const step = Math.round(SIZE / 6);
for (let index = 1; index <= 5; index += 1) {
  const y = index * step;
  for (let x = Math.round(SIZE * 0.08); x < SIZE * 0.92; x += 1) {
    blend(x, y, ALPHAAI, 0.85);
    blend(x, y - 1, ALPHAAI, 0.35);
    blend(x, y + 1, ALPHAAI, 0.35);
  }
}

// Warp threads: five verticals in the warm accent, on top.
for (let index = 1; index <= 5; index += 1) {
  const x = index * step;
  for (let y = Math.round(SIZE * 0.08); y < SIZE * 0.92; y += 1) {
    blend(x, y, WARP, 0.9);
    blend(x - 1, y, WARP, 0.3);
    blend(x + 1, y, WARP, 0.3);
  }
}

function crc32(buffer) {
  let crc = 0xffffffff;
  for (const byte of buffer) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([length, body, crc]);
}

const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(SIZE, 0);
ihdr.writeUInt32BE(SIZE, 4);
ihdr[8] = 8; // bit depth
ihdr[9] = 6; // RGBA
ihdr[10] = 0;
ihdr[11] = 0;
ihdr[12] = 0;

const raw = Buffer.alloc((SIZE * 4 + 1) * SIZE);
for (let y = 0; y < SIZE; y += 1) {
  const row = y * (SIZE * 4 + 1);
  raw[row] = 0; // filter: none
  pixels.copy(raw, row + 1, y * SIZE * 4, (y + 1) * SIZE * 4);
}

const png = Buffer.concat([
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk("IHDR", ihdr),
  chunk("IDAT", zlib.deflateSync(raw, { level: 9 })),
  chunk("IEND", Buffer.alloc(0)),
]);

const target = path.join(import.meta.dirname, "icon.png");
fs.writeFileSync(target, png);
console.log(`wrote ${target} (${png.length} bytes)`);
