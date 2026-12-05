"use strict";

// دانلود مستقیم از مخزن گیت‌هاب خودمان
// در صورت جابه‌جایی ریپو، فقط این آدرس را تغییر دهید
const MODEL_BASE_URL = "https://raw.githubusercontent.com/sl-HapY/sixel/main/models/";
const MODEL_CACHE_NAME = "sixel-models-v2";

const b64 = s => {
    const bin = atob(s), a = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
    return a.buffer;
};

async function getCachedAsset(url) {
    if (!("caches" in window)) return null;
    try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const resp = await cache.match(url);
        if (!resp) return null;
        return await resp.arrayBuffer();
    } catch (_) {
        return null;
    }
}

async function putCachedAsset(url, buffer) {
    if (!("caches" in window) || !buffer || buffer.byteLength === 0) return;
    try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        await cache.put(url, new Response(buffer.slice(0), {
            headers: {
                "Content-Type": "application/octet-stream",
                "Content-Length": String(buffer.byteLength)
            }
        }));
    } catch (_) {}
}

async function assetBin(name, onProgress) {
    if (window.EMBED) {
        if (!(name in window.EMBED)) throw new Error("missing embedded asset " + name);
        return b64(window.EMBED[name]);
    }

    const url = MODEL_BASE_URL + name;

    // بررسی کش مرورگر
    const cached = await getCachedAsset(url);
    if (cached) {
        if (onProgress) onProgress(cached.byteLength, cached.byteLength);
        return cached;
    }

    // دانلود مستقیم از گیت‌هاب بدون هدرهای اضافی
    const r = await fetch(url, { mode: "cors", credentials: "omit" });
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);

    if (!r.body) {
        const buf = await r.arrayBuffer();
        if (onProgress) onProgress(buf.byteLength, buf.byteLength);
        await putCachedAsset(url, buf);
        return buf;
    }

    const total = Number(r.headers.get("Content-Length")) || 0;
    const reader = r.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        if (onProgress) onProgress(received, total);
    }

    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.length;
    }

    await putCachedAsset(url, out.buffer);
    return out.buffer;
}

const assetJSON = async (name, onProgress) => JSON.parse(new TextDecoder().decode(await assetBin(name, onProgress)));
const TEXT_LEN = 12;

const PAD = 0, UNK = 1, NULL = 2;
let VOCAB, PALETTE;          // PALETTE: Float32Array [4096*3], [-1,1], index 1..4096
let PAL_RGB;                 // Uint8Array [4097*3]

function tokenize(caption, textLen) {
    const words = caption.toLowerCase().match(/[a-z0-9]+(?:[-'][a-z0-9]+)*/g) || [];
    const ids = words.map(w => (VOCAB && (w in VOCAB) ? VOCAB[w] : UNK)).slice(0, textLen);
    while (ids.length < textLen) ids.push(PAD);
    return {
        ids,
        wordCount: words.length,
        unknown: VOCAB ? words.filter(w => !(w in VOCAB)) : [],
        truncated: words.length > textLen
    };
}
const nullIds = n => { const a = new Array(n).fill(PAD); a[0] = NULL; return a; };

// ---------- Weights ----------
async function loadModel(name, onProgress) {
    if (onProgress) onProgress({ stage: "json", received: 0, total: 0 });
    const meta = await assetJSON(name + ".json");
    const buf = await assetBin(name + ".bin", (received, total) => {
        if (onProgress) onProgress({ stage: "bin", received, total });
    });
    const raw = {}, P = {};
    for (const t of meta.tensors) raw[t.name] = t;
    for (const t of meta.tensors) {
        if (t.name.endsWith(".scale")) continue;
        const n = t.shape.reduce((a, b) => a * b, 1);
        if (t.dtype === "int8") {
            const q = new Int8Array(buf, t.offset, n), s = raw[t.name + ".scale"];
            const sc = new Float32Array(buf, s.offset, t.shape[0]), cols = n / t.shape[0], w = new Float32Array(n);
            for (let r = 0; r < t.shape[0]; r++) for (let c = 0; c < cols; c++) w[r * cols + c] = q[r * cols + c] * sc[r];
            P[t.name] = w;
        } else P[t.name] = new Float32Array(buf, t.offset, n).slice();
    }
    const c = meta.config;
    const m = { meta, P, D: c.width, depth: c.depth, H: c.heads, p: c.patch, G: 16 / c.patch, mlp: c.mlp_ratio, textLen: c.text_len };
    m.pd = 4 * m.p * m.p; m.Npix = m.G * m.G; m.N = 1 + m.textLen + m.Npix; m.hd = m.D / m.H;
    m.pixPos = sincos2d(m.G, m.D);
    return m;
}

function sincos2d(grid, dim) {
    const q = dim / 4, out = new Float32Array(grid * grid * dim);
    for (let y = 0; y < grid; y++) for (let x = 0; x < grid; x++) {
        const r = (y * grid + x) * dim;
        for (let i = 0; i < q; i++) {
            const om = 1 / Math.pow(10000, i / q);
            out[r + i] = Math.sin(y * om); out[r + q + i] = Math.cos(y * om);
            out[r + 2 * q + i] = Math.sin(x * om); out[r + 3 * q + i] = Math.cos(x * om);
        }
    }
    return out;
}

// ---------- CPU Core Operators ----------
function linear(X, rows, K, W, b, M, out, accumulate, relu) {
    const Y = out || new Float32Array(rows * M);
    for (let r = 0; r < rows; r++) {
        const xo = r * K, yo = r * M;
        for (let o = 0; o < M; o++) {
            const wo = o * K; let s = b ? b[o] : 0;
            for (let k = 0; k < K; k++) s += X[xo + k] * W[wo + k];
            if (relu && s < 0) s = 0;
            Y[yo + o] = accumulate ? Y[yo + o] + s : s;
        }
    }
    return Y;
}
function layerNorm(X, rows, D, g, b, out) {
    const Y = out || new Float32Array(rows * D);
    for (let r = 0; r < rows; r++) {
        const o = r * D; let mu = 0, v = 0;
        for (let i = 0; i < D; i++) mu += X[o + i];
        mu /= D;
        for (let i = 0; i < D; i++) { const d = X[o + i] - mu; v += d * d; }
        const inv = 1 / Math.sqrt(v / D + 1e-5);
        for (let i = 0; i < D; i++) Y[o + i] = (X[o + i] - mu) * inv * g[i] + b[i];
    }
    return Y;
}
const silu = v => v / (1 + Math.exp(-v));

// ---------- Embeddings ----------
function textTokens(m, ids) {
    const P = m.P, td = m.meta.config.text_dim, E = new Float32Array(m.textLen * td);
    ids.forEach((id, i) => E.set(P["text_emb.weight"].subarray(id * td, id * td + td), i * td));
    const T = linear(E, m.textLen, td, P["text_proj.weight"], P["text_proj.bias"], m.D);
    for (let i = 0; i < T.length; i++) T[i] += P["text_pos"][i];
    return T;
}
function timeToken(m, t) {
    const D = m.D, half = D / 2, f = new Float32Array(D);
    for (let i = 0; i < half; i++) { const a = t * 1000 * Math.exp(-Math.log(10000) * i / half); f[i] = Math.sin(a); f[half + i] = Math.cos(a); }
    const h = linear(f, 1, D, m.P["time_mlp.0.0.weight"], m.P["time_mlp.0.0.bias"], D);
    for (let i = 0; i < D; i++) h[i] = silu(h[i]);
    return linear(h, 1, D, m.P["time_mlp.0.2.weight"], m.P["time_mlp.0.2.bias"], D);
}
function patchify(m, z) {
    const { p, G, pd } = m, out = new Float32Array(m.Npix * pd);
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) for (let c = 0; c < 4; c++) for (let py = 0; py < p; py++) for (let px = 0; px < p; px++)
        out[(gy * G + gx) * pd + c * p * p + py * p + px] = z[c * 256 + (gy * p + py) * 16 + gx * p + px];
    return out;
}
function unpatchifyInto(m, y, out) {
    const { p, G, pd } = m;
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) for (let c = 0; c < 4; c++) for (let py = 0; py < p; py++) for (let px = 0; px < p; px++)
        out[c * 256 + (gy * p + py) * 16 + gx * p + px] = y[(gy * G + gx) * pd + c * p * p + py * p + px];
}
function assemble(m, zs, t, txts) {
    const { D, N, Npix } = m, B = zs.length, X = new Float32Array(B * N * D), tt = timeToken(m, t);
    for (let b = 0; b < B; b++) {
        const o = b * N * D;
        X.set(tt, o);
        X.set(txts[b], o + D);
        const pix = linear(patchify(m, zs[b]), Npix, m.pd, m.P["pix_in.weight"], m.P["pix_in.bias"], D);
        for (let i = 0; i < Npix * D; i++) pix[i] += m.pixPos[i];
        X.set(pix, o + (1 + m.textLen) * D);
    }
    return X;
}
function head(m, X, B) {
    const { D, N, Npix, pd } = m, outs = [];
    for (let b = 0; b < B; b++) {
        const sl = X.subarray((b * N + 1 + m.textLen) * D, (b + 1) * N * D);
        const h = layerNorm(sl, Npix, D, m.P["norm_out.weight"], m.P["norm_out.bias"]);
        const y = linear(h, Npix, D, m.P["pix_out.weight"], m.P["pix_out.bias"], pd);
        const z = new Float32Array(1024); unpatchifyInto(m, y, z); outs.push(z);
    }
    return outs;
}

// ---------- Backbone: CPU ----------
function blocksCPU(m, X, B) {
    const { D, N, H, hd, P } = m, R = B * N, F = m.mlp * D;
    const h = new Float32Array(R * D), qkv = new Float32Array(R * 3 * D), att = new Float32Array(R * D), f = new Float32Array(R * F);
    const sc = 1 / Math.sqrt(hd), s = new Float32Array(N);
    for (let l = 0; l < m.depth; l++) {
        const pre = "blocks." + l + ".";
        layerNorm(X, R, D, P[pre + "norm1.weight"], P[pre + "norm1.bias"], h);
        linear(h, R, D, P[pre + "qkv.weight"], P[pre + "qkv.bias"], 3 * D, qkv);
        for (let b = 0; b < B; b++) for (let hh = 0; hh < H; hh++) for (let i = 0; i < N; i++) {
            const qo = (b * N + i) * 3 * D + hh * hd; let mx = -Infinity;
            for (let j = 0; j < N; j++) {
                const ko = (b * N + j) * 3 * D + D + hh * hd; let d = 0;
                for (let c = 0; c < hd; c++) d += qkv[qo + c] * qkv[ko + c];
                s[j] = d * sc; if (s[j] > mx) mx = s[j];
            }
            let sum = 0; for (let j = 0; j < N; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }
            const oo = (b * N + i) * D + hh * hd;
            for (let c = 0; c < hd; c++) att[oo + c] = 0;
            for (let j = 0; j < N; j++) { const vo = (b * N + j) * 3 * D + 2 * D + hh * hd, w = s[j] / sum; for (let c = 0; c < hd; c++) att[oo + c] += w * qkv[vo + c]; }
        }
        linear(att, R, D, P[pre + "proj.weight"], P[pre + "proj.bias"], D, X, true);
        layerNorm(X, R, D, P[pre + "norm2.weight"], P[pre + "norm2.bias"], h);
        linear(h, R, D, P[pre + "fc1.weight"], P[pre + "fc1.bias"], F, f, false, true);
        linear(f, R, F, P[pre + "fc2.weight"], P[pre + "fc2.bias"], D, X, true);
    }
    return X;
}

// ---------- Backbone: WebGPU ----------
const WGSL_MM = `
struct P { rows: u32, K: u32, M: u32, flags: u32, sx: u32, sw: u32, sy: u32, H: u32,
           xO: u32, xB: u32, xH: u32, wO: u32, wB: u32, wH: u32, yO: u32, yB: u32, yH: u32, scale: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> Bv: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let b = wg.z / p.H; let h = wg.z % p.H;
  let xo = p.xO + b * p.xB + h * p.xH; let wo = p.wO + b * p.wB + h * p.wH; let yo = p.yO + b * p.yB + h * p.yH;
  let r0 = wg.y * 64u; let o0 = wg.x * 64u; let tid = l.y * 16u + l.x;
  let tw = (p.flags & 8u) != 0u;
  var acc: array<f32, 16>;
  for (var k0 = 0u; k0 < p.K; k0 += 16u) {
    for (var e = 0u; e < 4u; e++) {
      let idx = tid + e * 256u; let rr = idx / 16u; let kk = idx % 16u; let gk = k0 + kk;
      var v = 0.0; let gr = r0 + rr; if (gr < p.rows && gk < p.K) { v = X[xo + gr * p.sx + gk]; }
      As[idx] = v;
      var w = 0.0; let gc = o0 + rr;
      if (gc < p.M && gk < p.K) { if (tw) { w = W[wo + gk * p.sw + gc]; } else { w = W[wo + gc * p.sw + gk]; } }
      Bs[idx] = w;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      let a0 = As[(l.y * 4u) * 16u + kk]; let a1 = As[(l.y * 4u + 1u) * 16u + kk];
      let a2 = As[(l.y * 4u + 2u) * 16u + kk]; let a3 = As[(l.y * 4u + 3u) * 16u + kk];
      let b0 = Bs[(l.x * 4u) * 16u + kk]; let b1 = Bs[(l.x * 4u + 1u) * 16u + kk];
      let b2 = Bs[(l.x * 4u + 2u) * 16u + kk]; let b3 = Bs[(l.x * 4u + 3u) * 16u + kk];
      acc[0] += a0 * b0; acc[1] += a0 * b1; acc[2] += a0 * b2; acc[3] += a0 * b3;
      acc[4] += a1 * b0; acc[5] += a1 * b1; acc[6] += a1 * b2; acc[7] += a1 * b3;
      acc[8] += a2 * b0; acc[9] += a2 * b1; acc[10] += a2 * b2; acc[11] += a2 * b3;
      acc[12] += a3 * b0; acc[13] += a3 * b1; acc[14] += a3 * b2; acc[15] += a3 * b3;
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let r = r0 + l.y * 4u + i;
    if (r >= p.rows) { continue; }
    for (var j = 0u; j < 4u; j++) {
      let o = o0 + l.x * 4u + j;
      if (o >= p.M) { continue; }
      var y = acc[i * 4u + j] * p.scale;
      if ((p.flags & 4u) != 0u) { y += Bv[o]; }
      if ((p.flags & 1u) != 0u) { y = max(y, 0.0); }
      let idx = yo + r * p.sy + o;
      if ((p.flags & 2u) != 0u) { Y[idx] = Y[idx] + y; } else { Y[idx] = y; }
    }
  }
}`;
const WGSL_SOFTMAX = `
struct P { rows: u32, N: u32, a: u32, b: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.y * 65535u * 64u + g.x; if (r >= p.rows) { return; }
  let o = r * p.N;
  var m = -1e30; for (var j = 0u; j < p.N; j++) { m = max(m, S[o + j]); }
  var s = 0.0; for (var j = 0u; j < p.N; j++) { let e = exp(S[o + j] - m); S[o + j] = e; s += e; }
  let inv = 1.0 / s; for (var j = 0u; j < p.N; j++) { S[o + j] = S[o + j] * inv; }
}`;
const WGSL_LN = `
struct P { rows: u32, D: u32, a: u32, b: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x; if (r >= p.rows) { return; }
  let o = r * p.D;
  var mu = 0.0; for (var i = 0u; i < p.D; i++) { mu += X[o + i]; }
  mu = mu / f32(p.D);
  var v = 0.0; for (var i = 0u; i < p.D; i++) { let d = X[o + i] - mu; v += d * d; }
  let inv = 1.0 / sqrt(v / f32(p.D) + 1e-5);
  for (var i = 0u; i < p.D; i++) { Y[o + i] = (X[o + i] - mu) * inv * G[i] + Bt[i]; }
}`;
class GPUBackbone {
    static async create(m) {
        if (!navigator.gpu) return null;
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) return null;
        const dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30), maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30) } });
        const inst = new GPUBackbone(dev, m);
        await inst.initPipelines();
        return inst;
    }
    constructor(dev, m) {
        this.dev = dev; this.m = m; this.cache = new Map();
        this.dummy = this.buf(new Float32Array(4), GPUBufferUsage.STORAGE);
        this.W = {};
        for (const [k, v] of Object.entries(m.P)) if (k.startsWith("blocks.")) this.W[k] = this.buf(v, GPUBufferUsage.STORAGE);
    }
    async initPipelines() {
        const mk = code => this.dev.createComputePipelineAsync({
            layout: "auto",
            compute: { module: this.dev.createShaderModule({ code }), entryPoint: "main" }
        });
        [this.pMM, this.pLN, this.pSM] = await Promise.all([
            mk(WGSL_MM),
            mk(WGSL_LN),
            mk(WGSL_SOFTMAX)
        ]);
    }
    buf(data, usage) {
        const b = this.dev.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
        this.dev.queue.writeBuffer(b, 0, data); return b;
    }
    uni(a) { return this.buf(new Uint32Array(a), GPUBufferUsage.UNIFORM); }
    plan(B) {
        if (this.cache.has(B)) return this.cache.get(B);
        const m = this.m, { D, N, H, hd } = m, R = B * N, F = m.mlp * D, dev = this.dev, S = GPUBufferUsage.STORAGE;
        const mkb = n => dev.createBuffer({ size: n * 4, usage: S | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const x = mkb(R * D), h = mkb(R * D), qkv = mkb(R * 3 * D), att = mkb(R * D), f = mkb(R * F), sc = mkb(B * H * N * N);
        const read = dev.createBuffer({ size: R * D * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const bg = (pipe, entries) => dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
        const mm = (X, W, bias, Y, o) => {
            const u = new ArrayBuffer(80), U = new Uint32Array(u), Fv = new Float32Array(u);
            const flags = (o.relu ? 1 : 0) | (o.acc ? 2 : 0) | (bias ? 4 : 0) | (o.tw ? 8 : 0);
            U.set([o.rows, o.K, o.M, flags, o.sx, o.sw, o.sy, o.H || 1, o.xO || 0, o.xB || 0, o.xH || 0, o.wO || 0, o.wB || 0, o.wH || 0, o.yO || 0, o.yB || 0, o.yH || 0]);
            Fv[17] = o.scale || 1;
            return { pipe: this.pMM, bg: bg(this.pMM, [[0, this.buf(u, GPUBufferUsage.UNIFORM)], [1, X], [2, W], [3, bias || this.dummy], [4, Y]]),
                     wg: [Math.ceil(o.M / 64), Math.ceil(o.rows / 64), o.Z || 1] };
        };
        const lin = (X, W, b, Y, K, M, extra) => mm(X, W, b, Y, { rows: R, K, M, sx: K, sw: K, sy: M, ...extra });
        const ln = (X, g, b, Y) => ({ pipe: this.pLN, bg: bg(this.pLN, [[0, this.uni([R, D, 0, 0])], [1, X], [2, g], [3, b], [4, Y]]), wg: [Math.ceil(R / 64), 1, 1] });
        const smRows = B * H * N;
        const softmax = { pipe: this.pSM, bg: bg(this.pSM, [[0, this.uni([smRows, N, 0, 0])], [4, sc]]), wg: [Math.min(65535, Math.ceil(smRows / 64)), Math.ceil(smRows / 64 / 65535), 1] };
        const qk = mm(qkv, qkv, null, sc, { rows: N, K: hd, M: N, sx: 3 * D, sw: 3 * D, sy: N, H, Z: B * H, xB: N * 3 * D, xH: hd,
                                            wO: D, wB: N * 3 * D, wH: hd, yB: H * N * N, yH: N * N, scale: 1 / Math.sqrt(hd) });
        const pv = mm(sc, qkv, null, att, { rows: N, K: N, M: hd, sx: N, sw: 3 * D, sy: D, H, Z: B * H, tw: true, xB: H * N * N, xH: N * N,
                                            wO: 2 * D, wB: N * 3 * D, wH: hd, yB: N * D, yH: hd });
        const ops = [], W = this.W;
        for (let l = 0; l < m.depth; l++) {
            const p = n => W["blocks." + l + "." + n];
            ops.push(ln(x, p("norm1.weight"), p("norm1.bias"), h));
            ops.push(lin(h, p("qkv.weight"), p("qkv.bias"), qkv, D, 3 * D));
            ops.push(qk, softmax, pv);
            ops.push(lin(att, p("proj.weight"), p("proj.bias"), x, D, D, { acc: true }));
            ops.push(ln(x, p("norm2.weight"), p("norm2.bias"), h));
            ops.push(lin(h, p("fc1.weight"), p("fc1.bias"), f, D, F, { relu: true }));
            ops.push(lin(f, p("fc2.weight"), p("fc2.bias"), x, F, D, { acc: true }));
        }
        const pl = { x, read, ops, bytes: R * D * 4 };
        this.cache.set(B, pl); return pl;
    }
    async run(X, B) {
        const pl = this.plan(B), dev = this.dev;
        dev.queue.writeBuffer(pl.x, 0, X);
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        for (const op of pl.ops) { pass.setPipeline(op.pipe); pass.setBindGroup(0, op.bg); pass.dispatchWorkgroups(op.wg[0], op.wg[1], op.wg[2]); }
        pass.end();
        enc.copyBufferToBuffer(pl.x, 0, pl.read, 0, pl.bytes);
        dev.queue.submit([enc.finish()]);
        await pl.read.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(pl.read.getMappedRange().slice(0));
        pl.read.unmap();
        return out;
    }
}

// ---------- Forward & Sampling ----------
async function forward(m, gpu, zs, t, txts) {
    const B = zs.length, X = assemble(m, zs, t, txts);
    const Y = gpu ? await gpu.run(X, B) : blocksCPU(m, X, B);
    return head(m, Y, B);
}
function grid(steps, tStop) {
    if (tStop > 0) {
        if (steps === 1) return [1, 0];
        const a = []; for (let i = 0; i < steps; i++) a.push(1 + (tStop - 1) * i / (steps - 1)); a.push(0); return a;
    }
    const a = []; for (let i = 0; i <= steps; i++) a.push(1 - i / steps); return a;
}
async function generate(m, gpu, idsList, noises, steps, cfg, cfgA, tStop, onStep) {
    const n = idsList.length, useCfg = cfg !== 1 || cfgA !== 1;
    const solid = solidModeOn();
    const condT = idsList.map(ids => textTokens(m, ids)), nullT = textTokens(m, nullIds(m.textLen));
    const txts = useCfg ? condT.concat(new Array(n).fill(nullT)) : condT;
    const zs = noises.map(z => Float32Array.from(z));
    const ts = grid(steps, tStop);
    for (let s = 0; s < ts.length - 1; s++) {
        const t = ts[s], tn = ts[s + 1];
        const out = await forward(m, gpu, useCfg ? zs.concat(zs) : zs, t, txts);
        for (let b = 0; b < n; b++) {
            const xc = out[b], z = zs[b], xu = useCfg ? out[n + b] : null, r = tn / t;
            for (let i = 0; i < 1024; i++) {
                let x0 = useCfg ? xu[i] + (i < 768 ? cfg : cfgA) * (xc[i] - xu[i]) : xc[i];
                // Solid mode: نگه‌داشتن آلفای پیش‌بینی روی سمت مثبت در هر گام،
                // تا کل مسیر تولید به‌سمت تصویر کاملاً مات حرکت کند (نه پُرکردن بعدی)
                if (solid && i >= 768) x0 = Math.abs(x0) + 0.05;
                z[i] = r * z[i] + (1 - r) * x0;
            }
        }
        if (onStep) await onStep(s + 1, ts.length - 1);
    }
    return zs.map(decode);
}
// حالت Solid: به‌جای شفاف‌کردن پیکسل‌های کم‌آلفا، نزدیک‌ترین رنگ پالت به آنها داده می‌شود
// مناسب ساخت تکسچر بلوک‌هایی که نباید پیکسل خالی داشته باشند
function solidModeOn() {
    const sw = document.getElementById("solidMode");
    return sw && sw.getAttribute("aria-checked") === "true";
}
function decode(z) {
    const tok = new Int32Array(256);
    const solid = solidModeOn();
    for (let i = 0; i < 256; i++) {
        if (z[768 + i] < 0 && !solid) { tok[i] = 0; continue; }
        const r = z[i], g = z[256 + i], b = z[512 + i]; let best = 1e9, bi = 0;
        for (let k = 0; k < 4096; k++) {
            const dr = r - PALETTE[3 * k], dg = g - PALETTE[3 * k + 1], db = b - PALETTE[3 * k + 2], d = dr * dr + dg * dg + db * db;
            if (d < best) { best = d; bi = k; }
        }
        tok[i] = bi + 1;
    }
    return tok;
}
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function gaussNoise(seed, n) {
    const rnd = mulberry32(seed), out = [];
    for (let k = 0; k < n; k++) {
        const z = new Float32Array(1024);
        for (let i = 0; i < 1024; i += 2) { const u = Math.max(rnd(), 1e-12), v = rnd(), r = Math.sqrt(-2 * Math.log(u)); z[i] = r * Math.cos(2 * Math.PI * v); z[i + 1] = r * Math.sin(2 * Math.PI * v); }
        out.push(z);
    }
    return out;
}
function alphaCfg(m, cfg) { const d = m.meta.sampler || { cfg: 1.5, cfg_alpha: 1.5 }; return d.cfg_alpha === d.cfg ? cfg : d.cfg_alpha; }

// ---------- UI Implementation ----------
const $ = id => document.getElementById(id);

const MODEL_CATALOG = [
    { id: "l-p1", name: "Sixel-L-P1", meta: "8.5MB · Best Quality" },
    { id: "m-p1", name: "Sixel-M-P1", meta: "4.3MB · Balanced" },
    { id: "m-p2", name: "Sixel-M-P2", meta: "16.6MB · Fast" },
    { id: "s-p1", name: "Sixel-S-P1", meta: "7.37MB · Fastest" }
];

const ICON_DOWNLOAD = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="8 12 12 16 16 12"/><line x1="12" y1="8" x2="12" y2="16"/></svg>';
const ICON_CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>';
const ICON_SPINNER = '<span class="btn-spinner"></span>';

const state = {
    availableModels: ["l-p1", "m-p1", "m-p2", "s-p1"],
    selectedModel: "m-p1",
    assetsReady: false,
    hasWebGPU: false,
    isGenerating: false,
    activeTileIndex: 0,
    editorTool: "none",
    showGrid: true,
    isDrawing: false,
    undoStack: [],
    redoStack: [],
    colorHSV: { h: 342, s: 1, v: 1 },
    brushHex: "#FF004D"
};

const loaded = {};
const persisted = {};
const downloading = {};
const gpuFor = {};

// Top-center floating pill toast
function toast(msg, type = "info") {
    const c = $("toastContainer");
    const d = document.createElement("div");
    d.className = "toast toast-" + type;
    const icons = {
        success: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
        error: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
        info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    };
    d.innerHTML = (icons[type] || icons.info) + "<span>" + msg + "</span>";
    c.appendChild(d);
    setTimeout(() => {
        d.classList.add("removing");
        setTimeout(() => d.remove(), 160);
    }, 2400);
}

// Inline button spinner helper
function setButtonBusy(btn, isBusy) {
    if (!btn) return;
    if (isBusy) {
        btn._origHtml = btn.innerHTML;
        btn.disabled = true;
        btn.innerHTML = '<span class="btn-spinner"></span>';
    } else {
        if (btn._origHtml) btn.innerHTML = btn._origHtml;
        btn.disabled = false;
    }
}

// Theme toggle
function setTheme(th) {
    document.documentElement.setAttribute("data-theme", th);
    try { localStorage.setItem("theme", th); } catch (e) {}
    const icon = th === "dark"
        ? '<svg id="themeIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'
        : '<svg id="themeIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    const cur = $("themeIcon");
    if (cur) cur.outerHTML = icon;
}

// Check which models are already in Cache Storage
async function scanCachedModels() {
    if (!("caches" in window)) return;
    try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        for (const id of state.availableModels) {
            const hit = await cache.match(`${MODEL_BASE_URL}${id}.bin`);
            if (hit) persisted[id] = true;
        }
    } catch (_) {}
}

// Custom Model Dropdown & Per-Row Download
function renderModelDropdown() {
    const menu = $("modelDropdownMenu");
    menu.innerHTML = "";

    const selectedEntry = MODEL_CATALOG.find(item => item.id === state.selectedModel) || MODEL_CATALOG[0];
    $("selectedModelLabel").textContent = selectedEntry.name;

    const pill = $("selectedModelStatus");
    if (loaded[state.selectedModel]) {
        pill.textContent = "Ready";
        pill.className = "badge-pill status-ok";
    } else if (persisted[state.selectedModel]) {
        pill.textContent = "Cached";
        pill.className = "badge-pill status-ok";
    } else if (downloading[state.selectedModel]) {
        pill.textContent = "Downloading";
        pill.className = "badge-pill status-warn";
    } else {
        pill.textContent = "Not Cached";
        pill.className = "badge-pill";
    }

    MODEL_CATALOG.forEach(item => {
        if (!state.availableModels.includes(item.id)) return;
        const isSelected = state.selectedModel === item.id;
        const isCached = Boolean(loaded[item.id] || persisted[item.id]);
        const isBusy = Boolean(downloading[item.id]) && !loaded[item.id];

        const row = document.createElement("div");
        row.className = `model-row${isSelected ? " selected" : ""}`;
        row.setAttribute("role", "option");
        row.setAttribute("aria-selected", isSelected ? "true" : "false");

        const info = document.createElement("div");
        info.className = "model-row-info";
        info.innerHTML = `<span class="model-row-title">${item.name}</span><span class="model-row-meta">${item.meta}</span>`;

        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = `model-dl-btn${isCached ? " cached" : ""}${isBusy ? " downloading" : ""}`;
        dlBtn.setAttribute("aria-label", isCached ? `${item.name} downloaded` : `Download ${item.name}`);
        dlBtn.title = isCached ? "Downloaded" : "Download model";
        dlBtn.innerHTML = isCached ? ICON_CHECK : (isBusy ? ICON_SPINNER : ICON_DOWNLOAD);

        dlBtn.addEventListener("click", e => {
            e.stopPropagation();
            if (isCached || isBusy) return;
            downloadModelOnly(item.id);
        });

        row.addEventListener("click", () => {
            state.selectedModel = item.id;
            renderModelDropdown();
            closeModelDropdown();
        });

        row.append(info, dlBtn);
        menu.appendChild(row);
    });
}

function openModelDropdown() {
    $("modelDropdownMenu").classList.add("open");
    $("modelDropdownTrigger").setAttribute("aria-expanded", "true");
}

function closeModelDropdown() {
    $("modelDropdownMenu").classList.remove("open");
    $("modelDropdownTrigger").setAttribute("aria-expanded", "false");
}

async function ensureModelLoaded(name) {
    if (loaded[name]) return loaded[name];
    if (downloading[name]) return downloading[name];

    const meter = $("downloadMeter");
    const label = $("downloadLabel");
    const stat = $("downloadStat");
    const fill = $("downloadFill");

    meter.classList.add("show");
    label.textContent = `Downloading ${name}.json…`;
    stat.textContent = "0%";
    fill.style.width = "0%";
    $("status").textContent = `Downloading ${name}…`;

    downloading[name] = loadModel(name, prog => {
        if (prog.stage === "bin") {
            const mbRec = (prog.received / 1048576).toFixed(2);
            if (prog.total > 0) {
                const pct = Math.min(100, Math.round((prog.received / prog.total) * 100));
                const mbTot = (prog.total / 1048576).toFixed(2);
                label.textContent = `Downloading ${name}.bin (${mbRec} / ${mbTot} MB)`;
                stat.textContent = `${pct}%`;
                fill.style.width = `${pct}%`;
            } else {
                label.textContent = `Downloading ${name}.bin (${mbRec} MB)`;
                stat.textContent = `${mbRec} MB`;
            }
        }
    }).then(async m => {
        loaded[name] = m;
        persisted[name] = true;
        delete downloading[name];
        const cpuOnly = $("forcecpu").getAttribute("aria-checked") === "true";
        if (!cpuOnly && !(name in gpuFor)) {
            label.textContent = `Compiling WebGPU shaders for ${name}…`;
            try {
                gpuFor[name] = await GPUBackbone.create(m);
            } catch (e) {
                console.warn(e);
                gpuFor[name] = null;
            }
        }
        fill.style.width = "100%";
        stat.textContent = "100%";
        label.textContent = `${name.toUpperCase()} ready`;
        renderModelDropdown();
        setTimeout(() => {
            if (Object.keys(downloading).length === 0) meter.classList.remove("show");
        }, 900);
        return m;
    }).catch(err => {
        delete downloading[name];
        delete loaded[name];
        meter.classList.remove("show");
        renderModelDropdown();
        throw err;
    });

    renderModelDropdown();
    return downloading[name];
}

async function downloadModelOnly(name) {
    if (!state.assetsReady || loaded[name] || downloading[name]) return;
    try {
        await ensureModelLoaded(name);
        const cpuOnly = $("forcecpu").getAttribute("aria-checked") === "true";
        const dev = (!cpuOnly && gpuFor[name]) ? "WebGPU" : "CPU";
        $("status").textContent = `Model ${name} ready (${dev})`;
        toast(`Downloaded ${name.toUpperCase()}`, "success");
    } catch (err) {
        $("status").textContent = `Download failed: ${err.message}`;
        toast(`Failed: ${err.message}`, "error");
    }
}

async function getModel(name) {
    const m = await ensureModelLoaded(name);
    const cpuOnly = $("forcecpu").getAttribute("aria-checked") === "true";
    if (cpuOnly) return [m, null];
    if (!(name in gpuFor)) {
        try {
            gpuFor[name] = await GPUBackbone.create(m);
        } catch (e) {
            console.warn(e);
            gpuFor[name] = null;
        }
    }
    return [m, gpuFor[name]];
}

// Closed-Vocabulary Check
function checkCaption() {
    const { wordCount, unknown, truncated } = tokenize($("caption").value, TEXT_LEN);
    $("tokenCount").textContent = `${Math.min(wordCount, TEXT_LEN)} / ${TEXT_LEN}`;
    const warnBar = $("vocabWarn");
    const warnText = $("vocabWarnText");
    const parts = [];
    if (unknown.length) parts.push(`Not in vocabulary: ${unknown.join(", ")} (ignored).`);
    if (truncated) parts.push(`More than ${TEXT_LEN} words; the rest are cut.`);
    if (parts.length) {
        warnText.textContent = parts.join(" ");
        warnBar.classList.add("show");
    } else {
        warnBar.classList.remove("show");
    }
}

// Sprite Tile Renderer
function tokensToImageData(tok) {
    const im = new ImageData(16, 16);
    for (let i = 0; i < 256; i++) {
        const k = tok[i];
        im.data.set([PAL_RGB[3 * k], PAL_RGB[3 * k + 1], PAL_RGB[3 * k + 2], k ? 255 : 0], 4 * i);
    }
    return im;
}

function drawTile(tok, label, index) {
    const c = document.createElement("canvas");
    c.width = 16;
    c.height = 16;
    const ctx = c.getContext("2d");
    ctx.putImageData(tokensToImageData(tok), 0, 0);

    const d = document.createElement("div");
    d.className = `sprite-tile${index === state.activeTileIndex ? " active" : ""}`;

    const bar = document.createElement("div");
    bar.className = "tile-bar";

    const idxSpan = document.createElement("span");
    idxSpan.className = "tile-idx";
    idxSpan.textContent = `#${index + 1}`;

    const a = document.createElement("a");
    a.className = "tile-dl";
    a.textContent = "PNG";
    a.href = c.toDataURL("image/png");
    a.download = label + ".png";
    a.addEventListener("click", e => e.stopPropagation());

    bar.append(idxSpan, a);
    d.append(c, bar);

    d.addEventListener("click", () => {
        state.activeTileIndex = index;
        document.querySelectorAll(".sprite-tile").forEach((el, idx) => el.classList.toggle("active", idx === index));
        loadToEditor(ctx.getImageData(0, 0, 16, 16));
        toast(`Loaded sprite #${index + 1}`, "info");
    });

    return d;
}

// Run Generation
async function run() {
    if (!state.assetsReady || state.isGenerating) return;
    state.isGenerating = true;
    const btn = $("go");
    setButtonBusy(btn, true);

    try {
        const name = state.selectedModel;
        const [m, gpu] = await getModel(name);
        const n = Math.max(1, Math.min(32, +$("count").value | 0));
        const steps = Math.max(1, Math.min(100, +$("steps").value | 0));
        const cfg = +$("cfg").value || 1;
        const seed0 = Math.max(0, +$("seed").value | 0);
        const tStop = 0.05;

        const { ids } = tokenize($("caption").value, m.textLen);
        const seed = seed0 || 1 + Math.floor(Math.random() * 2147483646);
        const t0 = performance.now();

        const toks = await generate(
            m,
            gpu,
            new Array(n).fill(ids),
            gaussNoise(seed, n),
            steps,
            cfg,
            alphaCfg(m, cfg),
            tStop,
            async (s, S) => {
                $("status").textContent = `Step ${s}/${S}…`;
                await new Promise(r => setTimeout(r, 0));
            }
        );

        const ms = performance.now() - t0;
        state.activeTileIndex = 0;
        $("grid").replaceChildren(...toks.map((t, i) => drawTile(t, `${name}-seed${seed}-${i}`, i)));
        $("spritesCountBadge").textContent = `${toks.length} ${toks.length === 1 ? "sprite" : "sprites"}`;

        if (toks.length > 0) {
            loadToEditor(tokensToImageData(toks[0]));
        }

        const dev = gpu ? "WebGPU" : "CPU";
        $("status").textContent = `${dev}: ${n} images in ${(ms / 1000).toFixed(2)} s, ${(ms / n).toFixed(0)} ms each (${steps} steps, guidance ${cfg}, seed ${seed})`;
        toast(`Generated ${n} sprites`, "success");
    } catch (e) {
        $("status").textContent = "Error: " + e.message;
        console.error(e);
        toast(e.message, "error");
    } finally {
        state.isGenerating = false;
        setButtonBusy(btn, false);
        btn.disabled = !state.assetsReady;
    }
}

// ---------- 16×16 Pixel Editor ----------
const editorCanvas = $("editorCanvas");
const eCtx = editorCanvas.getContext("2d", { willReadFrequently: true });
const gridOverlay = $("gridOverlay");
const gCtx = gridOverlay.getContext("2d");

function resizeEditorCanvas() {
    const stage = $("editorStage");
    const avail = Math.max(224, Math.min(352, (stage.clientWidth || 320) - 36));
    const size = Math.max(224, Math.floor(avail / 16) * 16);
    editorCanvas.style.width = size + "px";
    editorCanvas.style.height = size + "px";
    gridOverlay.width = size;
    gridOverlay.height = size;
    drawGrid();
}

function drawGrid() {
    gCtx.clearRect(0, 0, gridOverlay.width, gridOverlay.height);
    if (!state.showGrid) return;
    const step = gridOverlay.width / 16;
    gCtx.strokeStyle = "rgba(128, 128, 128, 0.30)";
    gCtx.lineWidth = 1;
    gCtx.beginPath();
    for (let i = 0; i <= 16; i++) {
        const p = Math.floor(i * step) + 0.5;
        gCtx.moveTo(p, 0);
        gCtx.lineTo(p, gridOverlay.height);
        gCtx.moveTo(0, p);
        gCtx.lineTo(gridOverlay.width, p);
    }
    gCtx.stroke();
}

function pushUndo() {
    state.undoStack.push(eCtx.getImageData(0, 0, 16, 16));
    if (state.undoStack.length > 40) state.undoStack.shift();
    state.redoStack = [];
}

function loadToEditor(imgData) {
    pushUndo();
    eCtx.putImageData(imgData, 0, 0);
}

function syncActiveTile() {
    const tiles = document.querySelectorAll(".sprite-tile");
    const tile = tiles[state.activeTileIndex];
    if (!tile) return;
    const c = tile.querySelector("canvas");
    const a = tile.querySelector("a.tile-dl");
    if (c) {
        c.getContext("2d").putImageData(eCtx.getImageData(0, 0, 16, 16), 0, 0);
        if (a) a.href = c.toDataURL("image/png");
    }
}

// Color Helpers & Custom HSV / Hex / RGB Picker
function hexToRgb(hex) {
    const clean = hex.replace("#", "");
    if (clean.length !== 6) return null;
    const n = parseInt(clean, 16);
    if (Number.isNaN(n)) return null;
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbToHex(r, g, b) {
    return "#" + [r, g, b].map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("").toUpperCase();
}

function hsvToRgb(h, s, v) {
    const c = v * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = v - c;
    let r1 = 0, g1 = 0, b1 = 0;
    if (h < 60) [r1, g1, b1] = [c, x, 0];
    else if (h < 120) [r1, g1, b1] = [x, c, 0];
    else if (h < 180) [r1, g1, b1] = [0, c, x];
    else if (h < 240) [r1, g1, b1] = [0, x, c];
    else if (h < 300) [r1, g1, b1] = [x, 0, c];
    else [r1, g1, b1] = [c, 0, x];
    return [Math.round((r1 + m) * 255), Math.round((g1 + m) * 255), Math.round((b1 + m) * 255)];
}

function rgbToHsv(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
    let h = 0;
    const s = max === 0 ? 0 : d / max;
    const v = max;
    if (d !== 0) {
        if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
        else if (max === g) h = ((b - r) / d + 2) * 60;
        else h = ((r - g) / d + 4) * 60;
    }
    return { h: Math.round(h), s, v };
}

const svCanvas = $("svCanvas");
const svCtx = svCanvas.getContext("2d");

function renderSV() {
    const w = svCanvas.width, h = svCanvas.height;
    const [hr, hg, hb] = hsvToRgb(state.colorHSV.h, 1, 1);
    svCtx.fillStyle = `rgb(${hr}, ${hg}, ${hb})`;
    svCtx.fillRect(0, 0, w, h);

    const wg = svCtx.createLinearGradient(0, 0, w, 0);
    wg.addColorStop(0, "rgba(255,255,255,1)");
    wg.addColorStop(1, "rgba(255,255,255,0)");
    svCtx.fillStyle = wg;
    svCtx.fillRect(0, 0, w, h);

    const bg = svCtx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "rgba(0,0,0,0)");
    bg.addColorStop(1, "rgba(0,0,0,1)");
    svCtx.fillStyle = bg;
    svCtx.fillRect(0, 0, w, h);
}

function updateColorUI(syncInputs = true) {
    const { h, s, v } = state.colorHSV;
    const [r, g, b] = hsvToRgb(h, s, v);
    const hex = rgbToHex(r, g, b);
    state.brushHex = hex;

    $("activeSwatchDot").style.backgroundColor = hex;
    $("activeHexLabel").textContent = hex;
    $("popoverSwatchDot").style.backgroundColor = hex;

    $("svCursor").style.left = (s * 100) + "%";
    $("svCursor").style.top = ((1 - v) * 100) + "%";
    $("hueSlider").value = h;

    if (syncInputs) {
        $("hexInput").value = hex;
        $("rgbR").value = r;
        $("rgbG").value = g;
        $("rgbB").value = b;
    }
    renderSV();
}

function setColorFromRgb(r, g, b, syncInputs = true) {
    r = Math.max(0, Math.min(255, r | 0));
    g = Math.max(0, Math.min(255, g | 0));
    b = Math.max(0, Math.min(255, b | 0));
    state.colorHSV = rgbToHsv(r, g, b);
    updateColorUI(syncInputs);
}

function handleSV(e) {
    const rect = $("svBox").getBoundingClientRect();
    state.colorHSV.s = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    state.colorHSV.v = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    updateColorUI(true);
}

let svDrag = false;
$("svBox").addEventListener("pointerdown", e => {
    e.preventDefault();
    $("svBox").setPointerCapture(e.pointerId);
    svDrag = true;
    handleSV(e);
});
$("svBox").addEventListener("pointermove", e => { if (svDrag) handleSV(e); });
$("svBox").addEventListener("pointerup", () => { svDrag = false; });

$("hueSlider").addEventListener("input", e => {
    state.colorHSV.h = Number(e.target.value);
    updateColorUI(true);
});

$("hexInput").addEventListener("input", e => {
    let val = e.target.value.trim();
    if (!val.startsWith("#")) val = "#" + val;
    const rgb = hexToRgb(val);
    if (rgb) {
        setColorFromRgb(rgb[0], rgb[1], rgb[2], false);
        $("rgbR").value = rgb[0];
        $("rgbG").value = rgb[1];
        $("rgbB").value = rgb[2];
    }
});

["rgbR", "rgbG", "rgbB"].forEach(id => {
    $(id).addEventListener("input", () => {
        setColorFromRgb(+$("rgbR").value, +$("rgbG").value, +$("rgbB").value, false);
        $("hexInput").value = state.brushHex;
    });
});

function openColorPicker() {
    $("colorPopover").classList.add("open");
    $("colorBackdrop").classList.add("open");
    $("colorPickerBtn").classList.add("open");
    renderSV();
}

function closeColorPicker() {
    $("colorPopover").classList.remove("open");
    $("colorBackdrop").classList.remove("open");
    $("colorPickerBtn").classList.remove("open");
}

$("colorPickerBtn").addEventListener("click", e => {
    e.stopPropagation();
    const isOpen = $("colorPopover").classList.contains("open");
    if (isOpen) {
        closeColorPicker();
    } else {
        openColorPicker();
        if (state.editorTool !== "none") {
            selectTool("pencil");
        }
    }
});

$("colorBackdrop").addEventListener("click", closeColorPicker);

// Drawing Operations
function getCoords(e) {
    const rect = editorCanvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * 16);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * 16);
    return { x: Math.max(0, Math.min(15, x)), y: Math.max(0, Math.min(15, y)) };
}

function floodFill(sx, sy, hex) {
    const img = eCtx.getImageData(0, 0, 16, 16);
    const d = img.data;
    const rgb = hexToRgb(hex);
    if (!rgb) return;
    const [fr, fg, fb] = rgb;
    const sIdx = (sy * 16 + sx) * 4;
    const sr = d[sIdx], sg = d[sIdx + 1], sb = d[sIdx + 2], sa = d[sIdx + 3];
    if (sr === fr && sg === fg && sb === fb && sa === 255) return;

    const q = [[sx, sy]];
    const seen = new Uint8Array(256);
    while (q.length) {
        const [x, y] = q.pop();
        const pos = y * 16 + x;
        if (seen[pos]) continue;
        seen[pos] = 1;
        const idx = pos * 4;
        if (d[idx] === sr && d[idx + 1] === sg && d[idx + 2] === sb && d[idx + 3] === sa) {
            d[idx] = fr; d[idx + 1] = fg; d[idx + 2] = fb; d[idx + 3] = 255;
            if (x > 0) q.push([x - 1, y]);
            if (x < 15) q.push([x + 1, y]);
            if (y > 0) q.push([x, y - 1]);
            if (y < 15) q.push([x, y + 1]);
        }
    }
    eCtx.putImageData(img, 0, 0);
}

function drawAt(x, y) {
    if (state.editorTool === "none") return;
    if (state.editorTool === "pencil") {
        eCtx.fillStyle = state.brushHex;
        eCtx.fillRect(x, y, 1, 1);
    } else if (state.editorTool === "eraser") {
        eCtx.clearRect(x, y, 1, 1);
    } else if (state.editorTool === "bucket") {
        floodFill(x, y, state.brushHex);
    } else if (state.editorTool === "picker") {
        const px = eCtx.getImageData(x, y, 1, 1).data;
        if (px[3] > 0) {
            setColorFromRgb(px[0], px[1], px[2], true);
            toast(`Sampled ${state.brushHex}`, "info");
        } else {
            toast("Transparent pixel", "info");
        }
    }
}

editorCanvas.addEventListener("pointerdown", e => {
    if (state.editorTool === "none") return;
    e.preventDefault();
    editorCanvas.setPointerCapture(e.pointerId);
    const { x, y } = getCoords(e);
    pushUndo();
    state.isDrawing = true;
    drawAt(x, y);
});

editorCanvas.addEventListener("pointermove", e => {
    const { x, y } = getCoords(e);
    $("coordsDisplay").textContent = `16×16 · X:${x} Y:${y}`;
    if (state.editorTool === "none") return;
    if (state.isDrawing && (state.editorTool === "pencil" || state.editorTool === "eraser")) {
        drawAt(x, y);
    }
});

editorCanvas.addEventListener("pointerup", () => {
    if (state.isDrawing) {
        state.isDrawing = false;
        syncActiveTile();
    }
});

function selectTool(tool) {
    state.editorTool = tool;
    editorCanvas.style.cursor = tool === "none" ? "default" : "crosshair";
    document.querySelectorAll("[data-tool]").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.tool === tool);
    });
}

// Export PNG (16x) & SVG
function exportPNG16x() {
    const out = document.createElement("canvas");
    out.width = 256;
    out.height = 256;
    const octx = out.getContext("2d");
    octx.imageSmoothingEnabled = false;
    octx.drawImage(editorCanvas, 0, 0, 256, 256);

    const a = document.createElement("a");
    a.download = "sixel-16x16-256px.png";
    a.href = out.toDataURL("image/png");
    a.click();
    toast("Exported 256×256 PNG", "success");
}

function exportSVG() {
    const d = eCtx.getImageData(0, 0, 16, 16).data;
    let rects = "";
    for (let y = 0; y < 16; y++) {
        for (let x = 0; x < 16; x++) {
            const idx = (y * 16 + x) * 4;
            if (d[idx + 3] > 0) {
                rects += `<rect x="${x}" y="${y}" width="1" height="1" fill="${rgbToHex(d[idx], d[idx + 1], d[idx + 2])}"/>`;
            }
        }
    }
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">${rects}</svg>`;
    const blob = new Blob([svg], { type: "image/svg+xml" });
    const a = document.createElement("a");
    a.download = "sixel-16x16.svg";
    a.href = URL.createObjectURL(blob);
    a.click();
    toast("Exported SVG", "success");
}

// Glisse Slider Progress Updater
function updateSliderProgress(slider) {
    const min = parseFloat(slider.min) || 0;
    const max = parseFloat(slider.max) || 100;
    const val = parseFloat(slider.value) || min;
    const progress = max > min ? Math.min(1, Math.max(0, (val - min) / (max - min))) : 0;
    slider.closest(".lg-slider").style.setProperty("--lg-progress", progress);
}

// Event Wiring
document.querySelectorAll(".lg-slider input").forEach(sl => {
    updateSliderProgress(sl);
    sl.addEventListener("input", () => updateSliderProgress(sl));
});

$("count").addEventListener("input", e => { $("countVal").textContent = e.target.value; });
$("steps").addEventListener("input", e => { $("stepsVal").textContent = e.target.value; });
$("cfg").addEventListener("input", e => { $("cfgVal").textContent = parseFloat(e.target.value).toFixed(1); });

$("randomSeedBtn").addEventListener("click", () => {
    $("seed").value = 1 + Math.floor(Math.random() * 2147483646);
});

// Glisse Switch
document.querySelectorAll(".lg-switch").forEach(sw => {
    sw.addEventListener("click", () => {
        const next = sw.getAttribute("aria-checked") !== "true";
        sw.setAttribute("aria-checked", next);
        if (sw.id === "forcecpu") {
            updateRuntimeBadge();
        }
    });
});

// Settings Accordion Toggle
$("settingsToggle").addEventListener("click", () => {
    const panel = $("settingsPanel");
    const isOpen = panel.classList.toggle("open");
    $("settingsToggle").setAttribute("aria-expanded", isOpen ? "true" : "false");
});

// Model Dropdown Trigger & Outside Click
$("modelDropdownTrigger").addEventListener("click", e => {
    e.stopPropagation();
    const isOpen = $("modelDropdownMenu").classList.contains("open");
    if (isOpen) closeModelDropdown();
    else openModelDropdown();
});

document.addEventListener("click", e => {
    if (!$("modelDropdownWrap").contains(e.target)) {
        closeModelDropdown();
    }
    const pop = $("colorPopover");
    const btn = $("colorPickerBtn");
    if (pop.classList.contains("open") && !pop.contains(e.target) && !btn.contains(e.target)) {
        closeColorPicker();
    }
});

$("caption").addEventListener("input", checkCaption);
$("caption").addEventListener("keydown", e => { if (e.key === "Enter") run(); });
$("go").addEventListener("click", run);

document.querySelectorAll("[data-tool]").forEach(btn => {
    btn.addEventListener("click", () => {
        selectTool(btn.dataset.tool);
        btn.blur();
        if (btn.dataset.tool === "none") {
            toast("Editing disabled", "info");
        }
    });
});

$("gridToggle").addEventListener("click", e => {
    state.showGrid = !state.showGrid;
    e.currentTarget.classList.toggle("active", state.showGrid);
    e.currentTarget.blur();
    drawGrid();
});

$("undoBtn").addEventListener("click", e => {
    e.currentTarget.blur();
    if (!state.undoStack.length) return;
    state.redoStack.push(eCtx.getImageData(0, 0, 16, 16));
    eCtx.putImageData(state.undoStack.pop(), 0, 0);
    syncActiveTile();
});

$("redoBtn").addEventListener("click", e => {
    e.currentTarget.blur();
    if (!state.redoStack.length) return;
    state.undoStack.push(eCtx.getImageData(0, 0, 16, 16));
    eCtx.putImageData(state.redoStack.pop(), 0, 0);
    syncActiveTile();
});

$("clearCanvasBtn").addEventListener("click", e => {
    e.currentTarget.blur();
    pushUndo();
    eCtx.clearRect(0, 0, 16, 16);
    syncActiveTile();
    toast("Canvas cleared", "info");
});

$("exportPngBtn").addEventListener("click", exportPNG16x);
$("exportSvgBtn").addEventListener("click", exportSVG);

// Init Theme (Default dark)
setTheme(localStorage.getItem("theme") || "dark");
$("themeToggle").addEventListener("click", e => {
    e.currentTarget.blur();
    const cur = document.documentElement.getAttribute("data-theme");
    setTheme(cur === "dark" ? "light" : "dark");
});

window.addEventListener("resize", resizeEditorCanvas);

function updateRuntimeBadge() {
    const badge = $("runtimeBadge");
    const cpuOnly = $("forcecpu").getAttribute("aria-checked") === "true";
    if (!state.assetsReady) {
        badge.textContent = "Error";
        badge.className = "badge-pill status-err mono";
        return;
    }
    if (!cpuOnly && state.hasWebGPU) {
        badge.textContent = "WebGPU";
        badge.className = "badge-pill status-ok mono";
    } else {
        badge.textContent = "CPU";
        badge.className = "badge-pill mono";
    }
}

// Boot Sequence
(async function init() {
    renderModelDropdown();
    resizeEditorCanvas();
    updateColorUI(true);

    try {
        VOCAB = await assetJSON("vocab.json");
        PAL_RGB = new Uint8Array(await assetBin("palette.bin"));
        PALETTE = new Float32Array(4096 * 3);
        for (let i = 0; i < 4096 * 3; i++) PALETTE[i] = PAL_RGB[3 + i] / 127.5 - 1;

        const have = window.EMBED
            ? Object.keys(window.EMBED).filter(k => /^[a-z0-9-]+\.json$/.test(k) && k !== "vocab.json").map(k => k.slice(0, -5))
            : await assetJSON("models.json");

        state.availableModels = have;
        if (!have.includes(state.selectedModel) && have.length > 0) {
            state.selectedModel = have[0];
        }
        await scanCachedModels();
        state.assetsReady = true;
        renderModelDropdown();
        checkCaption();

        if (navigator.gpu) {
            try {
                const adapter = await navigator.gpu.requestAdapter();
                state.hasWebGPU = Boolean(adapter);
            } catch (_) {}
        }

        updateRuntimeBadge();
        $("go").disabled = false;
        $("status").textContent = state.hasWebGPU
            ? "Ready (WebGPU)"
            : "Ready (no WebGPU, using CPU; slower)";
    } catch (e) {
        state.assetsReady = false;
        updateRuntimeBadge();
        $("assetWarningBar").classList.add("show");
        $("assetWarningText").textContent = "Failed to load: " + e.message;
        $("status").textContent = "Failed to load: " + e.message;
        $("go").disabled = true;
    }
})();
