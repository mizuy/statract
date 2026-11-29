// Interactive figures for「シミュレーションモデルと較正」(docs/learn/sim).
//
// Markup: <div class="w" data-w="NAME"></div> (options as data-mode, data-use2).
// Each widget recomputes the book's example model (normal -> lesion -> cancer,
// lambda, d, mu) in the browser. The data summary (COUNTS) is the example data
// from examples/theory_sim/model.py (seed 10). Styles: stylesheets/sim-widgets.css.
// 本文の中で動かせる図。Markdown に <div class="w" data-w="名前"></div> と書くと、ここで描く。
// 例のモデル（code/model.py と同じ式）とデータ（seed 10 の 3,000 人を集計したもの）を持っている。
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const C = ["#2a78d6", "#d9622b", "#2e9e6a", "#8a4fc0", "#c9a227"];
  const GREY = "#8a8f96";

  // ---------------- 例のモデル ----------------
  const MU = 0.01, T0 = 10;
  // [y1, 間隔 g, 2 回目で所見なし, 見つかった, 中間期がん]
  const COUNTS = [[0, 1, 491, 34, 0], [0, 2, 541, 28, 0], [0, 3, 473, 36, 1], [0, 4, 469, 39, 4], [0, 5, 503, 59, 7],
    [1, 1, 57, 1, 0], [1, 2, 77, 1, 0], [1, 3, 53, 2, 0], [1, 4, 57, 3, 0], [1, 5, 62, 2, 0]];
  const X1 = 315, N1 = 3000, X2 = 205, N2 = 2988;
  const p00 = (l, t) => Math.exp(-l * t);
  const p01 = (l, mu, t) => { const x = (l - mu) * t; const r = Math.abs(x) < 1e-10 ? 1 : -Math.expm1(-x) / x; return l * t * Math.exp(-mu * t) * r; };
  const p11 = (mu, t) => Math.exp(-mu * t);
  const prev60 = (l, mu = MU) => { const a = p00(l, T0), b = p01(l, mu, T0); return b / (a + b); };
  function probs(l, d, y1, g, mu = MU) {
    const pi = prev60(l, mu), pr1 = d * pi;
    const q = (1 - y1) * pi * (1 - d) / (1 - pi * d);
    const les = (1 - q) * p01(l, mu, g) + q * p11(mu, g);
    const can = 1 - (1 - q) * (p00(l, g) + p01(l, mu, g)) - q * p11(mu, g);
    return [pr1, d * les, can];
  }
  function nll(l, d, use2 = true) {
    const pr1 = d * prev60(l);
    let v = -(X1 * Math.log(pr1) + (N1 - X1) * Math.log(1 - pr1));
    if (use2) for (const [y1, g, n0, n1, n2] of COUNTS) {
      const [, f2, can] = probs(l, d, y1, g);
      v -= n0 * Math.log(1 - f2 - can) + n1 * Math.log(f2) + (n2 ? n2 * Math.log(can) : 0);
    }
    return v;
  }
  const expit = x => 1 / (1 + Math.exp(-x)), logit = p => Math.log(p / (1 - p));
  const nllT = (a, b, use2) => nll(Math.exp(a), expit(b), use2);  // (log λ, logit d)
  function grad(f, v, h = 1e-5) { return v.map((_, i) => { const e = v.slice(), m = v.slice(); e[i] += h; m[i] -= h; return (f(e) - f(m)) / (2 * h); }); }
  function hess(f, v, h = 1e-4) {
    const H = [[0, 0], [0, 0]];
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
      const s = (di, dj) => { const x = v.slice(); x[i] += di; x[j] += dj; return f(x); };
      H[i][j] = (s(h, h) - s(h, -h) - s(-h, h) + s(-h, -h)) / (4 * h * h);
    }
    return H;
  }
  function eig2(H) {  // 対称 2×2
    const a = H[0][0], b = H[0][1], c = H[1][1], tr = a + c, det = a * c - b * b;
    const s = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
    const l1 = tr / 2 - s, l2 = tr / 2 + s;
    const vec = l => { const v = Math.abs(b) > 1e-12 ? [b, l - a] : (Math.abs(l - a) < Math.abs(l - c) ? [1, 0] : [0, 1]); const n = Math.hypot(v[0], v[1]); return [v[0] / n, v[1] / n]; };
    return [[l1, vec(l1)], [l2, vec(l2)]];
  }
  function exactTargets(l, d) {
    const m1 = d * prev60(l);
    let f2 = 0, can = 0;
    for (const [y1, w] of [[1, m1], [0, 1 - m1]]) for (let g = 1; g <= 5; g++) {
      const [, a, b] = probs(l, d, y1, g); f2 += w * a / 5; can += w * b / 5;
    }
    return [m1, f2 / (1 - can)];
  }
  function cohort(l, mu, d, exams) {
    const P = [[p00(l, 1), p01(l, mu, 1), 0], [0, p11(mu, 1), 0], [0, 0, 1]];
    P[0][2] = 1 - P[0][0] - P[0][1]; P[1][2] = 1 - P[1][1];
    let x = [1, 0, 0], ne = 0; const xs = [x.slice()];
    for (let age = 51; age <= 85; age++) {
      x = [x[0] * P[0][0], x[0] * P[0][1] + x[1] * P[1][1], x[0] * P[0][2] + x[1] * P[1][2] + x[2]];
      if (exams.includes(age)) { ne += x[0] + x[1]; const f = x[1] * d; x = [x[0] + f, x[1] - f, x[2]]; }
      xs.push(x.slice());
    }
    return [xs, ne];
  }
  function Pt(l, mu, t) {
    const a = p00(l, t), b = p01(l, mu, t), c = p11(mu, t);
    return [[a, b, 1 - a - b], [0, c, 1 - c], [0, 0, 1]];
  }

  // ---------------- 乱数と数学 ----------------
  let seed = 12345;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed + 0.5) / 4294967296; };
  const randn = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
  function lgamma(x) {
    const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
      12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
    x -= 1; let a = c[0]; const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += c[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  const betaPdf = (x, a, b) => (x <= 0 || x >= 1) ? 0 : Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) + lgamma(a + b) - lgamma(a) - lgamma(b));
  const normPdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  function quantileFromPdf(xs, ys, q) { let s = 0; const cum = ys.map(y => (s += y)); const tot = cum[cum.length - 1]; const i = cum.findIndex(c => c >= q * tot); return xs[Math.max(i, 0)]; }
  const fmt = (v, k = 3) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(2) : (+v.toFixed(k)).toString();

  // ---------------- 部品 ----------------
  function h(tag, attrs = {}, parent, text) {
    const e = document.createElement(tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svg(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function frame(host, title) {
    host.classList.add("wbox");
    if (title) h("div", { class: "wtitle" }, host, title);
    const ctrl = h("div", { class: "wctrl" }, host);
    const fig = h("div", { class: "wfig" }, host);
    const out = h("div", { class: "wout" }, host);
    return { ctrl, fig, out };
  }
  function slider(parent, label, min, max, step, val, show, cb) {
    const lab = h("label", { class: "wsl" }, parent);
    h("span", {}, lab, label);
    const inp = h("input", { type: "range", min, max, step, value: val }, lab);
    const v = h("output", {}, lab);
    const upd = () => { v.textContent = show(+inp.value); cb(); };
    inp.addEventListener("input", upd);
    v.textContent = show(+inp.value);
    return { get v() { return +inp.value; }, set v(x) { inp.value = x; v.textContent = show(+inp.value); } };
  }
  function button(parent, label, cb) { const b = h("button", { type: "button" }, parent, label); b.addEventListener("click", cb); return b; }
  function check(parent, label, val, cb) {
    const lab = h("label", { class: "wck" }, parent);
    const inp = h("input", { type: "checkbox" }, lab); inp.checked = val;
    h("span", {}, lab, label);
    inp.addEventListener("change", cb);
    return { get v() { return inp.checked; } };
  }
  function nice(lo, hi, n = 5) {
    const span = hi - lo, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
    const m = step0 / p, step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
    const out = []; for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * span; k++) out.push(k === 0 ? 0 : +(k * step).toPrecision(12));
    return out;
  }
  class Plot {
    constructor(host, o) {
      this.w = o.w || 640; this.h = o.h || 300;
      this.m = Object.assign({ l: 58, r: 16, t: 14, b: 44 }, o.m || {});
      this.s = svg("svg", { viewBox: `0 0 ${this.w} ${this.h}`, class: "wplot", role: "img", style: `max-width:${Math.round(this.w * 1.15)}px` }, host);
      this.ax = svg("g", {}, this.s); this.g = svg("g", {}, this.s);
      this.xlabel = o.xlabel || ""; this.ylabel = o.ylabel || "";
      this.xfmt = o.xfmt || (v => fmt(v, 4)); this.yfmt = o.yfmt || (v => fmt(v, 4));
      this.lim(o.xlim, o.ylim);
    }
    lim(xl, yl) {
      this.xl = xl; this.yl = yl; this.ax.innerHTML = "";
      const { l, r, t, b } = this.m, W = this.w, H = this.h;
      for (const v of nice(yl[0], yl[1])) {
        const y = this.sy(v);
        svg("line", { x1: l, x2: W - r, y1: y, y2: y, class: "wgrid" }, this.ax);
        svg("text", { x: l - 6, y: y + 4, "text-anchor": "end", class: "wtick" }, this.ax).textContent = this.yfmt(v);
      }
      for (const v of nice(xl[0], xl[1], 6)) {
        const x = this.sx(v);
        svg("line", { x1: x, x2: x, y1: H - b, y2: H - b + 4, class: "waxis" }, this.ax);
        svg("text", { x, y: H - b + 17, "text-anchor": "middle", class: "wtick" }, this.ax).textContent = this.xfmt(v);
      }
      svg("line", { x1: l, x2: W - r, y1: H - b, y2: H - b, class: "waxis" }, this.ax);
      svg("line", { x1: l, x2: l, y1: t, y2: H - b, class: "waxis" }, this.ax);
      svg("text", { x: (l + W - r) / 2, y: H - 6, "text-anchor": "middle", class: "wlab" }, this.ax).textContent = this.xlabel;
      const yt = svg("text", { x: 14, y: (t + H - b) / 2, "text-anchor": "middle", class: "wlab", transform: `rotate(-90 14 ${(t + H - b) / 2})` }, this.ax);
      yt.textContent = this.ylabel;
    }
    sx(x) { return this.m.l + (x - this.xl[0]) / (this.xl[1] - this.xl[0]) * (this.w - this.m.l - this.m.r); }
    sy(y) { return this.h - this.m.b - (y - this.yl[0]) / (this.yl[1] - this.yl[0]) * (this.h - this.m.t - this.m.b); }
    clear() { this.g.innerHTML = ""; }
    clipY(y) { return Math.max(this.m.t - 2, Math.min(this.h - this.m.b + 2, y)); }
    line(xs, ys, o = {}) {
      let d = ""; let pen = false;
      const span = this.yl[1] - this.yl[0];
      xs.forEach((x, i) => { const y = ys[i]; if (!isFinite(y) || y > this.yl[1] + 0.02 * span || y < this.yl[0] - 0.02 * span) { pen = false; return; } d += (pen ? "L" : "M") + this.sx(x).toFixed(1) + " " + this.clipY(this.sy(y)).toFixed(1); pen = true; });
      return svg("path", { d, fill: "none", stroke: o.c || C[0], "stroke-width": o.w || 2, "stroke-dasharray": o.dash || "", opacity: o.op || 1 }, this.g);
    }
    area(xs, lo, hi, o = {}) {
      let d = "M" + xs.map((x, i) => this.sx(x) + " " + this.clipY(this.sy(hi[i]))).join("L");
      d += "L" + xs.map((x, i) => [x, i]).reverse().map(([x, i]) => this.sx(x) + " " + this.clipY(this.sy(lo[i]))).join("L") + "Z";
      return svg("path", { d, fill: o.c || C[0], opacity: o.op || 0.15, stroke: "none" }, this.g);
    }
    dots(xs, ys, o = {}) { xs.forEach((x, i) => svg("circle", { cx: this.sx(x), cy: this.sy(ys[i]), r: o.r || 3, fill: o.c || C[0], opacity: o.op || 1 }, this.g)); }
    vline(x, o = {}) { svg("line", { x1: this.sx(x), x2: this.sx(x), y1: this.m.t, y2: this.h - this.m.b, stroke: o.c || GREY, "stroke-width": o.w || 1, "stroke-dasharray": o.dash || "4 3" }, this.g); }
    hline(y, o = {}) { svg("line", { x1: this.m.l, x2: this.w - this.m.r, y1: this.sy(y), y2: this.sy(y), stroke: o.c || GREY, "stroke-width": o.w || 1, "stroke-dasharray": o.dash || "4 3" }, this.g); }
    bars(xs, ys, o = {}) { const bw = o.bw || 0.8; xs.forEach((x, i) => { const x0 = this.sx(x - bw / 2), x1 = this.sx(x + bw / 2), y0 = this.sy(0), y1 = this.sy(ys[i]); svg("rect", { x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0), fill: o.c || C[0], opacity: o.op || 0.8 }, this.g); }); }
    text(x, y, s, o = {}) { const t = svg("text", { x: this.sx(x) + (o.dx || 0), y: this.sy(y) + (o.dy || 0), "text-anchor": o.a || "start", class: "wnote", fill: o.c || "currentColor" }, this.g); t.textContent = s; return t; }
    legend(items, o = {}) {
      let y = this.m.t + 8; const lw = o.width || 210, x = o.right ? this.w - this.m.r - lw : this.m.l + 12;
      svg("rect", { x: x - 6, y: y - 10, width: lw, height: items.length * 17 + 4, class: "wleg" }, this.g);
      for (const [label, c, dash] of items) {
        svg("line", { x1: x, x2: x + 22, y1: y, y2: y, stroke: c, "stroke-width": 2.5, "stroke-dasharray": dash || "" }, this.g);
        svg("text", { x: x + 28, y: y + 4, class: "wnote" }, this.g).textContent = label; y += 17;
      }
    }
  }

  // ---------------- 2 次元の地形（canvas） ----------------
  const ALIM = [Math.log(0.006), Math.log(0.07)], BLIM = [logit(0.15), logit(0.97)];
  const LEVELS = [1, 3, 10, 30, 100, 300];
  const SHADES = ["#1f5fa8", "#3c7fc4", "#6aa0d6", "#9bc0e4", "#c6dcef", "#e3edf7", "#f4f8fb"];
  function landscape(host, o) {
    const W = 620, H = 430, m = { l: 62, r: 14, t: 12, b: 46 };
    const cv = h("canvas", { width: W * 2, height: H * 2, class: "wcanvas" }, host);
    const ctx = cv.getContext("2d"); ctx.scale(2, 2);
    const sx = a => m.l + (a - ALIM[0]) / (ALIM[1] - ALIM[0]) * (W - m.l - m.r);
    const sy = b => H - m.b - (b - BLIM[0]) / (BLIM[1] - BLIM[0]) * (H - m.t - m.b);
    const ix = px => ALIM[0] + (px - m.l) / (W - m.l - m.r) * (ALIM[1] - ALIM[0]);
    const iy = py => BLIM[0] + (H - m.b - py) / (H - m.t - m.b) * (BLIM[1] - BLIM[0]);
    let bg = null, use2 = o.use2;
    function field() {
      const nx = 150, ny = 110, Z = [];
      let zmin = Infinity;
      for (let j = 0; j < ny; j++) { const row = []; for (let i = 0; i < nx; i++) { const a = ALIM[0] + (ALIM[1] - ALIM[0]) * (i + 0.5) / nx, b = BLIM[0] + (BLIM[1] - BLIM[0]) * (j + 0.5) / ny; const z = nllT(a, b, use2); row.push(z); zmin = Math.min(zmin, z); } Z.push(row); }
      const off = document.createElement("canvas"); off.width = nx; off.height = ny;
      const oc = off.getContext("2d"), img = oc.createImageData(nx, ny);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const z = Z[j][i] - zmin; let k = LEVELS.findIndex(L => z < L); if (k < 0) k = LEVELS.length;
        const col = SHADES[k], p = ((ny - 1 - j) * nx + i) * 4;
        img.data[p] = parseInt(col.slice(1, 3), 16); img.data[p + 1] = parseInt(col.slice(3, 5), 16); img.data[p + 2] = parseInt(col.slice(5, 7), 16); img.data[p + 3] = 255;
      }
      oc.putImageData(img, 0, 0);
      bg = { off, zmin };
    }
    function draw(extra) {
      const fg = getComputedStyle(host).color;
      ctx.clearRect(0, 0, W, H);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(bg.off, m.l, m.t, W - m.l - m.r, H - m.t - m.b);
      ctx.fillStyle = fg; ctx.strokeStyle = fg; ctx.font = "11px sans-serif"; ctx.lineWidth = 1;
      ctx.strokeRect(m.l, m.t, W - m.l - m.r, H - m.t - m.b);
      ctx.textAlign = "center";
      for (const l of [0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06]) { const x = sx(Math.log(l)); ctx.fillText(l, x, H - m.b + 15); ctx.beginPath(); ctx.moveTo(x, H - m.b); ctx.lineTo(x, H - m.b + 4); ctx.stroke(); }
      ctx.fillText("病変ができる率 λ（目盛りは log）", (m.l + W - m.r) / 2, H - 8);
      ctx.textAlign = "right";
      for (const d of [0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]) { const y = sy(logit(d)); ctx.fillText(d, m.l - 6, y + 4); ctx.beginPath(); ctx.moveTo(m.l - 4, y); ctx.lineTo(m.l, y); ctx.stroke(); }
      ctx.save(); ctx.translate(14, (m.t + H - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("発見能 d（目盛りは logit）", 0, 0); ctx.restore();
      ctx.textAlign = "left"; ctx.fillStyle = "#1d2127"; ctx.font = "10.5px sans-serif";
      ctx.fillText("色：谷底からの NLL の上がり（濃い順に <1, <3, <10, <30, <100, <300）", m.l + 6, m.t + 14);
      if (extra) { ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t, W - m.l - m.r, H - m.t - m.b); ctx.clip(); extra(ctx, sx, sy); ctx.restore(); }
    }
    field();
    return {
      cv, sx, sy, ix, iy, draw,
      setUse2(v) { use2 = v; field(); },
      get use2() { return use2; },
      toLocal(ev) { const r = cv.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * W, (ev.clientY - r.top) / r.height * H]; },
      inside(px, py) { return px > m.l && px < W - m.r && py > m.t && py < H - m.b; },
    };
  }
  function arrow(ctx, x0, y0, x1, y1, col, w = 2) {
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = w;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    const a = Math.atan2(y1 - y0, x1 - x0), L = 8;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - L * Math.cos(a - 0.4), y1 - L * Math.sin(a - 0.4)); ctx.lineTo(x1 - L * Math.cos(a + 0.4), y1 - L * Math.sin(a + 0.4)); ctx.fill();
  }
  function ellipse(ctx, sx, sy, c, H, level, col) {
    // (θ−c)ᵀ H (θ−c) / 2 = level の楕円
    const [[l1, v1], [l2, v2]] = eig2(H);
    if (l1 <= 0) return;
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = 0; k <= 100; k++) {
      const t = 2 * Math.PI * k / 100, r1 = Math.sqrt(2 * level / l1) * Math.cos(t), r2 = Math.sqrt(2 * level / l2) * Math.sin(t);
      const a = c[0] + r1 * v1[0] + r2 * v2[0], b = c[1] + r1 * v1[1] + r2 * v2[1];
      k ? ctx.lineTo(sx(a), sy(b)) : ctx.moveTo(sx(a), sy(b));
    }
    ctx.stroke();
  }
  let MLE = null;
  function mle(use2 = true) {
    // 準ニュートン法の代わりに、ニュートン法を数回（出発点は本文の最尤推定値の近く）
    let v = [Math.log(0.02), logit(0.6)];
    const f = x => nllT(x[0], x[1], use2);
    for (let k = 0; k < 30; k++) {
      const g = grad(f, v), H = hess(f, v), det = H[0][0] * H[1][1] - H[0][1] ** 2;
      if (det <= 0) break;
      const s = [(H[1][1] * g[0] - H[0][1] * g[1]) / det, (-H[0][1] * g[0] + H[0][0] * g[1]) / det];
      v = [v[0] - s[0], v[1] - s[1]];
      if (Math.hypot(s[0], s[1]) < 1e-9) break;
    }
    return v;
  }

  // ---------------- 図の一覧 ----------------
  const W = {};

  // 率と確率（第 2 章、M.2）
  W.expprob = host => {
    const { ctrl, fig, out } = frame(host, "率と確率：p(t) = 1 − e^(−λt)");
    const lam = slider(ctrl, "率 λ（1 年あたり）", 0.005, 0.3, 0.005, 0.02, v => v.toFixed(3), draw);
    const P = new Plot(fig, { xlim: [0, 35], ylim: [0, 1], xlabel: "期間 t（年）", ylabel: "確率" });
    function draw() {
      P.clear(); const ts = linspace(0, 35, 141), l = lam.v;
      P.line(ts, ts.map(t => 1 - Math.exp(-l * t)), { c: C[0] });
      P.line(ts, ts.map(t => l * t), { c: C[1], dash: "6 4" });
      P.line(ts, ts.map(t => Math.exp(-l * t)), { c: GREY });
      P.legend([["確率 1 − e^(−λt)", C[0]], ["近似 λt", C[1], "6 4"], ["まだ移っていない割合 e^(−λt)", GREY]], { right: true });
      out.textContent = `1 年：確率 ${(1 - Math.exp(-l)).toFixed(4)}（近似 ${l.toFixed(4)}）　10 年：${(1 - Math.exp(-10 * l)).toFixed(3)}（近似 ${(10 * l).toFixed(3)}）　35 年：${(1 - Math.exp(-35 * l)).toFixed(3)}（近似 ${(35 * l).toFixed(3)}）`;
    }
    draw();
  };

  // log と logit（M.1）
  W.logit = host => {
    const { ctrl, fig, out } = frame(host, "logit と expit：θ を動かすと d はどう動くか");
    const th = slider(ctrl, "θ = logit d", -5, 5, 0.05, 0.43, v => v.toFixed(2), draw);
    const P = new Plot(fig, { xlim: [-5, 5], ylim: [0, 1], xlabel: "θ（変換した値）", ylabel: "d = 1 / (1 + e^(−θ))" });
    function draw() {
      P.clear(); const xs = linspace(-5, 5, 201), t = th.v, d = expit(t), s = d * (1 - d);
      P.line(xs, xs.map(expit), { c: C[0] });
      P.line([t - 1.5, t + 1.5], [d - 1.5 * s, d + 1.5 * s], { c: C[1], dash: "6 4" });
      P.dots([t], [d], { c: C[1], r: 5 });
      out.textContent = `d = ${d.toFixed(3)}　傾き dd/dθ = d(1 − d) = ${s.toFixed(3)}（d = 0.5 で最大 0.25、端では 0 に近づく）`;
    }
    draw();
  };

  // 2 次の近似（M.5）
  W.taylor = host => {
    const { ctrl, fig, out } = frame(host, "テイラー展開：1 次（接線）と 2 次（放物線）で近似する");
    const p0 = slider(ctrl, "展開する点 p₀", 0.06, 0.16, 0.001, 0.13, v => v.toFixed(3), draw);
    const f = p => -(X1 * Math.log(p) + (N1 - X1) * Math.log(1 - p));
    const ph = X1 / N1, fmin = f(ph);
    const P = new Plot(fig, { xlim: [0.06, 0.16], ylim: [0, 40], xlabel: "見つかる割合 p", ylabel: "NLL − 最小値" });
    function draw() {
      P.clear(); const xs = linspace(0.06, 0.16, 201), a = p0.v;
      const f1 = -(X1 / a - (N1 - X1) / (1 - a)), f2 = X1 / a ** 2 + (N1 - X1) / (1 - a) ** 2;
      P.line(xs, xs.map(p => f(p) - fmin), { c: "currentColor", w: 2.5 });
      P.line(xs, xs.map(p => f(a) - fmin + f1 * (p - a)), { c: C[1], dash: "6 4" });
      P.line(xs, xs.map(p => f(a) - fmin + f1 * (p - a) + 0.5 * f2 * (p - a) ** 2), { c: C[0] });
      P.dots([a], [f(a) - fmin], { c: C[1], r: 5 });
      P.legend([["NLL（1 回目の検査、315/3,000）", "currentColor"], ["1 次の近似（接線）", C[1], "6 4"], ["2 次の近似（放物線）", C[0]]], { right: true });
      out.textContent = `p₀ = ${a.toFixed(3)} での傾き ${f1.toFixed(0)}、曲がり具合（2 階微分）${f2.toFixed(0)}。p₀ を谷底 ${ph.toFixed(3)} に近づけると、傾きは 0 になり、放物線が谷全体によく合う。`;
    }
    draw();
  };

  // NLL の地形（M.3、M.5、M.7、第 7・8・9 章）
  W.nll2d = host => {
    const mode = host.dataset.mode || "grad";
    const { ctrl, fig, out } = frame(host, {
      grad: "NLL の地形：クリックした点の勾配と、坂の下り方",
      ellipse: "谷底の曲がり具合（ヘッセ行列）と 95% の楕円",
      ridge: "1 回目の検査だけ vs 2 回目も：谷の形が変わる",
    }[mode]);
    const L = landscape(fig, { use2: host.dataset.use2 !== "0" });
    const u2 = check(ctrl, "2 回目の検査も尤度に入れる", L.use2, () => { L.setUse2(u2.v); path = [path[0]]; render(); });
    let eta = null;
    if (mode === "grad") eta = slider(ctrl, "勾配降下の歩幅 η", 0.0002, 0.004, 0.0002, 0.0016, v => v.toFixed(4), () => { });
    let path = [[Math.log(0.035), logit(0.35)]];
    const f = x => nllT(x[0], x[1], L.use2);
    if (mode === "grad") {
      button(ctrl, "勾配降下で 10 歩", () => { for (let k = 0; k < 10; k++) { const v = path[path.length - 1], g = grad(f, v); path.push([v[0] - eta.v * g[0], v[1] - eta.v * g[1]]); } render(); });
      button(ctrl, "ニュートン法で 1 歩", () => { const v = path[path.length - 1], g = grad(f, v), H = hess(f, v), det = H[0][0] * H[1][1] - H[0][1] ** 2; if (det > 0) { const s = [(H[1][1] * g[0] - H[0][1] * g[1]) / det, (-H[0][1] * g[0] + H[0][0] * g[1]) / det]; let st = 1; while (st > 1e-3 && !(f([v[0] - st * s[0], v[1] - st * s[1]]) < f(v))) st /= 2; path.push([v[0] - st * s[0], v[1] - st * s[1]]); } render(); });
      button(ctrl, "やり直す", () => { path = [path[0]]; render(); });
    }
    L.cv.addEventListener("click", ev => { const [px, py] = L.toLocal(ev); if (!L.inside(px, py)) return; path = [[L.ix(px), L.iy(py)]]; render(); });
    function render() {
      const v = path[path.length - 1], g = grad(f, v), Hm = hess(f, v), e = eig2(Hm);
      const best = mle(L.use2);
      L.draw((ctx, sx, sy) => {
        if (mode !== "grad" && L.use2) {
          const Hb = hess(f, best);
          if (eig2(Hb)[0][0] > 1e-3) ellipse(ctx, sx, sy, best, Hb, 3.0, C[1]);
        }
        if (path.length > 1) { ctx.strokeStyle = C[1]; ctx.lineWidth = 2; ctx.beginPath(); path.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1]))); ctx.stroke(); path.forEach(p => { ctx.fillStyle = C[1]; ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 2.5, 0, 7); ctx.fill(); }); }
        // 勾配の反対向き（下る向き）
        const n = Math.hypot(g[0], g[1]);
        if (n > 1e-9) { const s = 0.25 / n; arrow(ctx, sx(v[0]), sy(v[1]), sx(v[0] - s * g[0]), sy(v[1] - s * g[1]), "#c0392b", 2.5); }
        // 固有ベクトル
        if (mode !== "grad") for (const [lam, vec] of e) if (lam > 0) { const r = Math.min(Math.sqrt(2 * 3 / lam), 1.5); arrow(ctx, sx(v[0]), sy(v[1]), sx(v[0] + r * vec[0]), sy(v[1] + r * vec[1]), C[2], 2); }
        ctx.fillStyle = "#000"; ctx.beginPath(); ctx.arc(sx(v[0]), sy(v[1]), 5, 0, 7); ctx.fill();
        ctx.fillStyle = "#000"; ctx.font = "16px sans-serif"; ctx.fillText("★", sx(Math.log(0.02)) - 6, sy(logit(0.6)) + 6);
      });
      const lam = Math.exp(v[0]), d = expit(v[1]);
      let s = `点 λ ${lam.toFixed(4)}、d ${d.toFixed(3)}　NLL ${f(v).toFixed(2)}　勾配 (${g[0].toFixed(1)}, ${g[1].toFixed(1)})　ヘッセ行列の固有値 ${e[0][0].toFixed(1)}、${e[1][0].toFixed(1)}`;
      if (mode === "grad") s += `　歩数 ${path.length - 1}`;
      if (mode !== "grad" && !L.use2) s += `　｜1 回目だけ：谷底は濃い帯（尾根）全体で、1 点に決まらない。尾根の向きの固有値が 0 に近く、SE は出せない`;
      else if (mode !== "grad") { const Hb = hess(f, best), det = Hb[0][0] * Hb[1][1] - Hb[0][1] ** 2; const se = [Math.sqrt(Hb[1][1] / det), Math.sqrt(Hb[0][0] / det)]; s += `　｜谷底 λ ${Math.exp(best[0]).toFixed(4)}、d ${expit(best[1]).toFixed(3)}、SE（log λ, logit d）${isFinite(se[0]) ? se[0].toFixed(3) : "—"}、${isFinite(se[1]) ? se[1].toFixed(3) : "—"}、相関 ${(-Hb[0][1] / Math.sqrt(Hb[0][0] * Hb[1][1])).toFixed(2)}`; }
      out.textContent = s + "。赤い矢印は下る向き（勾配の反対）" + (mode !== "grad" ? "、緑の矢印は固有ベクトル（長さは 95% の楕円の半径）、橙の楕円は 2 次近似の 95% 同時領域。" : "。図をクリックすると出発点を変えられる。") + " ★は真の値。";
    }
    render();
  };

  // 2×2 の行列の固有値（M.7）
  W.eig = host => {
    const { ctrl, fig, out } = frame(host, "固有値と固有ベクトル：½ θᵀHθ = 1 の楕円");
    const a = slider(ctrl, "H₁₁", 1, 600, 1, 511, v => v.toFixed(0), draw);
    const b = slider(ctrl, "H₁₂ = H₂₁", -200, 200, 1, 142, v => v.toFixed(0), draw);
    const c = slider(ctrl, "H₂₂", 1, 600, 1, 58, v => v.toFixed(0), draw);
    const P = new Plot(fig, { w: 420, h: 380, xlim: [-0.45, 0.45], ylim: [-0.45, 0.45], xlabel: "log λ のずれ", ylabel: "logit d のずれ" });
    function draw() {
      P.clear(); const H = [[a.v, b.v], [b.v, c.v]], e = eig2(H);
      if (e[0][0] <= 0) { out.textContent = `固有値 ${e[0][0].toFixed(1)}、${e[1][0].toFixed(1)}：0 以下の固有値があり、谷底ではない（鞍点か平らな尾根）。行列式 = ${(a.v * c.v - b.v * b.v).toFixed(0)}`; return; }
      const ts = linspace(0, 2 * Math.PI, 200);
      const pts = ts.map(t => { const r1 = Math.sqrt(2 / e[0][0]) * Math.cos(t), r2 = Math.sqrt(2 / e[1][0]) * Math.sin(t); return [r1 * e[0][1][0] + r2 * e[1][1][0], r1 * e[0][1][1] + r2 * e[1][1][1]]; });
      P.line(pts.map(p => p[0]), pts.map(p => p[1]), { c: C[0] });
      for (const [k, [lam, v]] of e.entries()) { const r = Math.sqrt(2 / lam); P.line([0, r * v[0]], [0, r * v[1]], { c: k ? C[1] : C[2], w: 3 }); }
      P.dots([0], [0], { c: "currentColor", r: 3 });
      const det = a.v * c.v - b.v * b.v;
      out.textContent = `固有値 ${e[0][0].toFixed(1)}（緑、なだらかな向き ${e[0][1].map(x => x.toFixed(2)).join(", ")}）と ${e[1][0].toFixed(1)}（橙、急な向き）。半径の比 ${Math.sqrt(e[1][0] / e[0][0]).toFixed(1)} 倍。行列式 ${det.toFixed(0)}、逆行列から相関 ${(-b.v / Math.sqrt(a.v * c.v)).toFixed(2)}。H₁₂ を大きくすると楕円が傾き、固有値の片方が 0 に近づくと楕円が無限に伸びる（識別できない）。`;
    }
    draw();
  };

  // 遷移確率行列とコホート（第 2・3 章、M.6、M.8）
  W.markov = host => {
    const { ctrl, fig, out } = frame(host, "率の行列 Q から遷移確率行列 P(t) = exp(Qt) へ");
    const lam = slider(ctrl, "正常 → 病変 λ", 0.005, 0.1, 0.001, 0.02, v => v.toFixed(3), draw);
    const mu = slider(ctrl, "病変 → がん μ", 0.002, 0.08, 0.001, 0.01, v => v.toFixed(3), draw);
    const t = slider(ctrl, "期間 t（年）", 0, 35, 0.5, 10, v => v.toFixed(1), draw);
    const row = h("div", { class: "wrow" }, fig);
    const tb = h("div", { class: "wmat" }, row);
    const pf = h("div", { class: "wgrow" }, row);
    const P = new Plot(pf, { w: 460, h: 280, xlim: [0, 35], ylim: [0, 1], xlabel: "50 歳からの年数", ylabel: "割合" });
    const names = ["正常", "病変", "がん"];
    function draw() {
      const M = Pt(lam.v, mu.v, t.v);
      let s = `<table><tr><th>今 \\ ${t.v} 年後</th>${names.map(n => `<th>${n}</th>`).join("")}</tr>`;
      M.forEach((r, i) => { s += `<tr><th>${names[i]}</th>${r.map(v => `<td style="background:rgba(42,120,214,${(0.08 + 0.7 * v).toFixed(2)})">${v.toFixed(4)}</td>`).join("")}</tr>`; });
      tb.innerHTML = s + "</table>";
      P.clear(); const ts = linspace(0, 35, 141);
      const rows = ts.map(x => Pt(lam.v, mu.v, x)[0]);
      [0, 1, 2].forEach(k => P.line(ts, rows.map(r => r[k]), { c: [C[0], C[1], "currentColor"][k] }));
      P.vline(t.v);
      P.legend([["正常", C[0]], ["病変", C[1]], ["がん", "currentColor"]], { right: true });
      const naive = 0;
      out.textContent = `正常 → がん（${t.v} 年）= ${M[0][2].toFixed(4)}。矢印ごとに 1 − e^(−率 × t) を並べるだけだと、2 段進む分が落ちてこれが ${naive} になる。表の各行の和は 1。右の図は 50 歳で全員正常のコホート（表の 1 行目を t ごとに描いたもの）。`;
    }
    draw();
  };

  // モンテカルロ誤差（第 3 章、M.12）
  W.mcerror = host => {
    const { ctrl, fig, out } = frame(host, "マイクロシミュレーションのぶれ：人数 N と標準誤差");
    const lg = slider(ctrl, "人数 N", 1, 5, 0.1, 2, v => Math.round(10 ** v).toLocaleString(), draw);
    button(ctrl, "乱数を変えてもう一度", draw);
    const p = 0.503, K = 40;
    const P = new Plot(fig, { xlim: [0, K + 1], ylim: [0.2, 0.8], xlabel: "回（乱数を変えて 40 回）", ylabel: "85 歳で病変またはがんの割合" });
    function draw() {
      const N = Math.round(10 ** lg.v); P.clear();
      const se = Math.sqrt(p * (1 - p) / N);
      P.area([0, K + 1], [p - 2 * se, p - 2 * se], [p + 2 * se, p + 2 * se], { c: C[0], op: 0.15 });
      P.hline(p, { c: "currentColor", dash: "", w: 1.5 });
      const xs = [], ys = [];
      for (let k = 1; k <= K; k++) { let s = 0; if (N <= 20000) { for (let i = 0; i < N; i++) s += rand() < p; } else s = N * p + Math.sqrt(N * p * (1 - p)) * randn(); xs.push(k); ys.push(s / N); }
      P.dots(xs, ys, { c: C[1], r: 3.5 });
      const sd = Math.sqrt(ys.reduce((a, y) => a + (y - p) ** 2, 0) / K);
      out.textContent = `N = ${N.toLocaleString()}：理論の SE = √(p(1−p)/N) = ${se.toFixed(4)}、40 回の実際の SD = ${sd.toFixed(4)}。帯は ±2SE。N を 100 倍にすると帯は 10 分の 1。黒線はコホートモデルの答え 0.503。`;
    }
    draw();
  };

  // 所見なしの後に病変が残る確率（第 4 章）
  W.negpost = host => {
    const { ctrl, fig, out } = frame(host, "所見なしの後に、病変が残っている確率 π(1 − d) / (1 − πd)");
    const pi = slider(ctrl, "検査前の有病率 π", 0.01, 0.6, 0.01, 0.17, v => v.toFixed(2), draw);
    const d = slider(ctrl, "発見能 d", 0, 1, 0.01, 0.6, v => v.toFixed(2), draw);
    const P = new Plot(fig, { xlim: [0, 1], ylim: [0, 0.6], xlabel: "発見能 d", ylabel: "所見なしの後に病変がある確率" });
    function draw() {
      P.clear(); const xs = linspace(0, 1, 101), f = (p, x) => p * (1 - x) / (1 - p * x);
      P.line(xs, xs.map(x => x), { c: "transparent" });
      P.line(xs, xs.map(x => f(pi.v, x)), { c: C[0] });
      P.hline(pi.v, { c: GREY });
      P.dots([d.v], [f(pi.v, d.v)], { c: C[1], r: 5 });
      P.text(0.02, pi.v, "検査前の π", { dy: -5, c: GREY });
      out.textContent = `所見なしの後：${(100 * f(pi.v, d.v)).toFixed(1)}%（検査前 ${(100 * pi.v).toFixed(0)}%）。1 回で見つかる人は ${(100 * pi.v * d.v).toFixed(1)}%。d = 1 でなければ、所見なしでも 0 にはならない。`;
    }
    draw();
  };

  // 観測フィッシャー情報量（第 6 章、M.14）
  W.fisher = host => {
    const { ctrl, fig, out } = frame(host, "人数と尤度の鋭さ：NLL と 2 次近似、95% 区間");
    const lg = slider(ctrl, "人数 N", 2, 4.5, 0.05, 3.477, v => Math.round(10 ** v).toLocaleString(), draw);
    const ph = 0.105;
    const P = new Plot(fig, { xlim: [0.04, 0.2], ylim: [0, 8], xlabel: "見つかる割合 p", ylabel: "NLL − 最小値" });
    function draw() {
      P.clear(); const N = Math.round(10 ** lg.v), y = ph * N, xs = linspace(0.04, 0.2, 321);
      const f = p => -(y * Math.log(p) + (N - y) * Math.log(1 - p)), f0 = f(ph), I = N / (ph * (1 - ph)), se = 1 / Math.sqrt(I);
      P.line(xs, xs.map(p => f(p) - f0), { c: C[0], w: 2.5 });
      P.line(xs, xs.map(p => 0.5 * I * (p - ph) ** 2), { c: C[1], dash: "6 4" });
      P.hline(1.92);
      const lo = xs.find(p => p < ph && f(p) - f0 < 1.92), hi = [...xs].reverse().find(p => p > ph && f(p) - f0 < 1.92);
      P.legend([["実際の NLL", C[0]], ["2 次近似（I/2)(p − p̂)²", C[1], "6 4"]], { right: true });
      out.textContent = `N = ${N.toLocaleString()}：I = N / (p̂(1 − p̂)) = ${Math.round(I).toLocaleString()}、SE = ${se.toFixed(4)}。区間：2 次近似 ${(ph - 1.96 * se).toFixed(3)}〜${(ph + 1.96 * se).toFixed(3)}、尤度（1.92 の線）${lo ? lo.toFixed(3) : "<0.04"}〜${hi ? hi.toFixed(3) : ">0.2"}。人数が少ないほど谷が左右非対称になり、2 つがずれる。`;
    }
    draw();
  };

  // デルタ法（M.15）
  W.delta = host => {
    const { ctrl, fig, out } = frame(host, "logit スケールの区間を戻す vs デルタ法");
    const dh = slider(ctrl, "推定値 d̂", 0.05, 0.97, 0.01, 0.61, v => v.toFixed(2), draw);
    const se = slider(ctrl, "logit d の SE", 0.05, 1.5, 0.01, 0.23, v => v.toFixed(2), draw);
    const P = new Plot(fig, { xlim: [0, 1], ylim: [0, 1], xlabel: "d", ylabel: "密度（最大を 1 に）", yfmt: v => v.toFixed(1) });
    function draw() {
      P.clear(); const xs = linspace(0.001, 0.999, 500), m = logit(dh.v), s = se.v;
      let ys = xs.map(x => normPdf(logit(x), m, s) / (x * (1 - x))); const mx = Math.max(...ys); ys = ys.map(y => y / mx);
      const sd = dh.v * (1 - dh.v) * s; let yd = xs.map(x => normPdf(x, dh.v, sd)); const md = Math.max(...yd); yd = yd.map(y => y / md);
      P.line(xs, ys, { c: C[0] }); P.line(xs, yd, { c: C[1], dash: "6 4" });
      const lo = expit(m - 1.96 * s), hi = expit(m + 1.96 * s), lo2 = dh.v - 1.96 * sd, hi2 = dh.v + 1.96 * sd;
      P.vline(lo, { c: C[0] }); P.vline(hi, { c: C[0] });
      P.legend([["logit で正規 → 戻した分布", C[0]], ["デルタ法の正規近似", C[1], "6 4"]]);
      out.textContent = `logit で作って戻した区間 ${lo.toFixed(3)}〜${hi.toFixed(3)}（縦線）　デルタ法 SE ${sd.toFixed(3)}、区間 ${lo2.toFixed(3)}〜${hi2.toFixed(3)}${(lo2 < 0 || hi2 > 1) ? "（0〜1 をはみ出す）" : ""}。d̂ を 0 や 1 に近づけるか、SE を大きくすると 2 つがずれる。`;
    }
    draw();
  };

  // よく出る分布（M.10）
  W.dists = host => {
    const { ctrl, fig, out } = frame(host, "よく出る確率分布");
    const sel = h("select", {}, ctrl);
    const opts = { binom: "二項 Bin(N, p)", pois: "ポアソン Pois(μ)", nb: "負の二項 NB(μ, k)", gamma: "ガンマ Gamma(k, k)（平均 1）", beta: "ベータ Beta(a, b)", norm: "正規 N(m, s²)", lnorm: "対数正規（log が正規）" };
    for (const k in opts) { const o = h("option", { value: k }, sel, opts[k]); }
    const box = h("div", { class: "wctrl" }, ctrl);
    const plotBox = h("div", {}, fig);
    let P, ss = [];
    function build() {
      box.innerHTML = ""; plotBox.innerHTML = ""; const k = sel.value;
      const mk = (lab, a, b, st, v, sh) => slider(box, lab, a, b, st, v, sh || (x => (+x.toFixed(3)).toString()), draw);
      ss = {
        binom: () => [mk("N", 1, 100, 1, 20), mk("p", 0.01, 0.99, 0.01, 0.3)],
        pois: () => [mk("μ", 0.1, 15, 0.1, 2)],
        nb: () => [mk("μ", 0.1, 15, 0.1, 2), mk("k", 0.1, 20, 0.1, 1)],
        gamma: () => [mk("k", 0.2, 20, 0.1, 2)],
        beta: () => [mk("a", 0.5, 60, 0.5, 30), mk("b", 0.5, 60, 0.5, 20)],
        norm: () => [mk("m", -3, 3, 0.1, 0), mk("s", 0.2, 3, 0.05, 1)],
        lnorm: () => [mk("中央値", 0.005, 0.06, 0.001, 0.02), mk("log の SD", 0.05, 1.5, 0.05, 0.5)],
      }[k]();
      draw();
    }
    sel.addEventListener("change", build);
    function draw() {
      const k = sel.value, v = ss.map(s => s.v); plotBox.innerHTML = ""; let xs, ys, disc = false, xl, mean, vr;
      if (k === "binom") { const [n, p] = v; disc = true; xs = Array.from({ length: n + 1 }, (_, i) => i); ys = xs.map(x => Math.exp(lgamma(n + 1) - lgamma(x + 1) - lgamma(n - x + 1) + x * Math.log(p) + (n - x) * Math.log(1 - p))); mean = n * p; vr = n * p * (1 - p); }
      if (k === "pois") { const [m] = v; disc = true; xs = Array.from({ length: Math.ceil(m + 5 * Math.sqrt(m) + 5) }, (_, i) => i); ys = xs.map(x => Math.exp(x * Math.log(m) - m - lgamma(x + 1))); mean = m; vr = m; }
      if (k === "nb") { const [m, kk] = v; disc = true; xs = Array.from({ length: Math.ceil(m + 6 * Math.sqrt(m + m * m / kk) + 5) }, (_, i) => i).slice(0, 60); ys = xs.map(x => Math.exp(lgamma(kk + x) - lgamma(kk) - lgamma(x + 1) + kk * Math.log(kk / (kk + m)) + x * Math.log(m / (kk + m)))); mean = m; vr = m + m * m / kk; }
      if (k === "gamma") { const [kk] = v; xs = linspace(0.005, 4, 300); ys = xs.map(x => Math.exp(kk * Math.log(kk) - lgamma(kk) + (kk - 1) * Math.log(x) - kk * x)); mean = 1; vr = 1 / kk; }
      if (k === "beta") { const [a, b] = v; xs = linspace(0.001, 0.999, 300); ys = xs.map(x => betaPdf(x, a, b)); mean = a / (a + b); vr = a * b / ((a + b) ** 2 * (a + b + 1)); }
      if (k === "norm") { const [m, s] = v; xs = linspace(-6, 6, 300); ys = xs.map(x => normPdf(x, m, s)); mean = m; vr = s * s; }
      if (k === "lnorm") { const [md, s] = v; xs = linspace(0.0005, 0.1, 300); ys = xs.map(x => normPdf(Math.log(x), Math.log(md), s) / x); mean = md * Math.exp(s * s / 2); vr = (Math.exp(s * s) - 1) * mean * mean; }
      const ymax = Math.max(...ys.filter(isFinite)) * 1.15;
      xl = disc ? [-0.6, xs[xs.length - 1] + 0.6] : [xs[0], xs[xs.length - 1]];
      P = new Plot(plotBox, { xlim: xl, ylim: [0, Math.min(ymax, 50)], xlabel: disc ? "値（個数・人数）" : "値", ylabel: disc ? "確率" : "確率密度" });
      if (disc) P.bars(xs, ys, { c: C[0], bw: 0.7 }); else { P.area(xs, xs.map(() => 0), ys, { c: C[0], op: 0.15 }); P.line(xs, ys, { c: C[0] }); }
      P.vline(mean, { c: C[1] });
      let extra = "";
      if (k === "nb") extra = `　0 個の確率 ${ys[0].toFixed(3)}（同じ平均のポアソンなら ${Math.exp(-v[0]).toFixed(3)}）`;
      if (k === "beta" || k === "lnorm" || k === "gamma") { const step = xs[1] - xs[0]; extra = `　95% の範囲 ${fmt(quantileFromPdf(xs, ys.map(y => y * step), 0.025))}〜${fmt(quantileFromPdf(xs, ys.map(y => y * step), 0.975))}`; }
      out.textContent = `平均 ${fmt(mean)}（橙の線）、分散 ${fmt(vr)}、SD ${fmt(Math.sqrt(vr))}${extra}`;
    }
    build();
  };

  // ベイズの定理（M.11、第 12 章）
  W.bayes = host => {
    const { ctrl, fig, out } = frame(host, "事前分布 × 尤度 → 事後分布（d の例、ベータ分布）");
    const a = slider(ctrl, "事前 a", 0.5, 60, 0.5, 2, v => v.toFixed(1), draw);
    const b = slider(ctrl, "事前 b", 0.5, 60, 0.5, 2, v => v.toFixed(1), draw);
    const n = slider(ctrl, "見た病変の数 n", 0, 300, 1, 20, v => v.toFixed(0), draw);
    const r = slider(ctrl, "そのうち見つかった割合", 0, 1, 0.01, 0.6, v => v.toFixed(2), draw);
    const P = new Plot(fig, { xlim: [0, 1], ylim: [0, 1], xlabel: "発見能 d", ylabel: "密度（最大を 1 に）", yfmt: v => v.toFixed(1) });
    function draw() {
      P.clear(); const xs = linspace(0.002, 0.998, 400), x = Math.round(n.v * r.v);
      const norm = ys => { const m = Math.max(...ys); return ys.map(y => y / m); };
      const pr = norm(xs.map(t => betaPdf(t, a.v, b.v))), lk = norm(xs.map(t => Math.exp(x * Math.log(t) + (n.v - x) * Math.log(1 - t)))), po = norm(xs.map(t => betaPdf(t, a.v + x, b.v + n.v - x)));
      P.line(xs, pr, { c: GREY, dash: "6 4" }); P.line(xs, lk, { c: C[1] }); P.area(xs, xs.map(() => 0), po, { c: C[0], op: 0.18 }); P.line(xs, po, { c: C[0], w: 2.5 });
      P.legend([["事前分布 Beta(a, b)", GREY, "6 4"], ["尤度（データ）", C[1]], ["事後分布 Beta(a + x, b + n − x)", C[0]]], { right: true });
      const A = a.v + x, B = b.v + n.v - x, st = xs[1] - xs[0];
      const pd = xs.map(t => betaPdf(t, A, B) * st);
      out.textContent = `データ ${x}/${n.v}。事後の平均 ${(A / (A + B)).toFixed(3)}、95% 区間 ${quantileFromPdf(xs, pd, 0.025).toFixed(2)}〜${quantileFromPdf(xs, pd, 0.975).toFixed(2)}。n を増やすと事後は尤度に寄り、n = 0 なら事前のまま。a、b を大きくした強い事前分布は、データが少ないと事後を引っぱる。`;
    }
    draw();
  };

  // MCMC（M.13、第 12 章）
  W.mcmc = host => {
    const { ctrl, fig, out } = frame(host, "MCMC：ランダムウォークと HMC で、例の事後分布を歩く");
    const kind = h("select", {}, ctrl); h("option", { value: "rw" }, kind, "ランダムウォーク・メトロポリス"); h("option", { value: "hmc" }, kind, "HMC（リープフロッグ 20 歩）");
    const step = slider(ctrl, "歩幅", 0.005, 0.3, 0.005, 0.05, v => v.toFixed(3), () => { });
    const L = landscape(fig, { use2: true });
    let chain = [], acc = 0, tries = 0;
    const lp = v => -nllT(v[0], v[1], true);
    function reset() { chain = [[Math.log(0.035), logit(0.35)]]; acc = 0; tries = 0; render(); }
    button(ctrl, "50 回進める", () => { for (let k = 0; k < 50; k++) stepOnce(); render(); });
    button(ctrl, "やり直す", reset);
    kind.addEventListener("change", reset);
    function stepOnce() {
      const v = chain[chain.length - 1]; tries++;
      if (kind.value === "rw") {
        const c = [v[0] + step.v * randn(), v[1] + step.v * randn()];
        if (Math.log(rand()) < lp(c) - lp(v)) { chain.push(c); acc++; } else chain.push(v);
      } else {
        // 質量行列は事後の 2 次近似（谷底のヘッセ行列の逆）で、細長い谷にそろえる
        const Hb = hess(x => -lp(x), MLE || (MLE = mle(true))), det = Hb[0][0] * Hb[1][1] - Hb[0][1] ** 2;
        const Minv = [[Hb[1][1] / det, -Hb[0][1] / det], [-Hb[0][1] / det, Hb[0][0] / det]];
        const Lc = [[Math.sqrt(Hb[0][0]), 0], [Hb[0][1] / Math.sqrt(Hb[0][0]), Math.sqrt(Hb[1][1] - Hb[0][1] ** 2 / Hb[0][0])]];
        const z = [randn(), randn()], p0 = [Lc[0][0] * z[0], Lc[1][0] * z[0] + Lc[1][1] * z[1]];
        const kin = p => 0.5 * (p[0] * (Minv[0][0] * p[0] + Minv[0][1] * p[1]) + p[1] * (Minv[1][0] * p[0] + Minv[1][1] * p[1]));
        const eps = step.v * 0.6;
        let x = v.slice(), p = p0.slice(), g = grad(lp, x);
        for (let i = 0; i < 20; i++) {
          p = [p[0] + eps / 2 * g[0], p[1] + eps / 2 * g[1]];
          x = [x[0] + eps * (Minv[0][0] * p[0] + Minv[0][1] * p[1]), x[1] + eps * (Minv[1][0] * p[0] + Minv[1][1] * p[1])];
          g = grad(lp, x); p = [p[0] + eps / 2 * g[0], p[1] + eps / 2 * g[1]];
        }
        const dH = (lp(x) - kin(p)) - (lp(v) - kin(p0));
        if (isFinite(dH) && Math.log(rand()) < dH) { chain.push(x); acc++; } else chain.push(v);
      }
    }
    function render() {
      L.draw((ctx, sx, sy) => {
        ctx.strokeStyle = "rgba(217,98,43,0.8)"; ctx.lineWidth = 1.2; ctx.beginPath();
        chain.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1]))); ctx.stroke();
        ctx.fillStyle = C[1]; chain.forEach(p => { ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 2, 0, 7); ctx.fill(); });
        const v = chain[chain.length - 1]; ctx.fillStyle = "#000"; ctx.beginPath(); ctx.arc(sx(v[0]), sy(v[1]), 4.5, 0, 7); ctx.fill();
      });
      const burn = chain.slice(Math.floor(chain.length / 2));
      const m = burn.reduce((s, p) => [s[0] + Math.exp(p[0]) / burn.length, s[1] + expit(p[1]) / burn.length], [0, 0]);
      out.textContent = `${tries} 回：受け入れ ${tries ? (100 * acc / tries).toFixed(0) : 0}%。後半の平均 λ ${m[0].toFixed(4)}、d ${m[1].toFixed(3)}（事後の中央値は λ 0.0198、d 0.60）。ランダムウォークは歩幅が大きいと断られ、小さいと進まない。HMC は勾配に沿って谷を長く転がる。`;
    }
    reset();
  };

  // 目標値と χ²（第 13 章、M.16）
  W.chi2 = host => {
    const { ctrl, fig, out } = frame(host, "2 つの目標値と χ²：λ と d を動かして合わせる");
    const lam = slider(ctrl, "λ", 0.008, 0.05, 0.0005, 0.04, v => v.toFixed(4), draw);
    const d = slider(ctrl, "d", 0.2, 0.98, 0.005, 0.33, v => v.toFixed(3), draw);
    const o1 = X1 / N1, o2 = X2 / N2, s1 = Math.sqrt(o1 * (1 - o1) / N1), s2 = Math.sqrt(o2 * (1 - o2) / N2);
    const P = new Plot(fig, { xlim: [-0.5, 1.5], ylim: [0, 0.16], xlabel: "", ylabel: "割合", xfmt: v => v === 0 ? "目標 1：1 回目" : v === 1 ? "目標 2：2 回目" : "", yfmt: v => (100 * v).toFixed(0) + "%" });
    function draw() {
      P.clear(); const [m1, m2] = exactTargets(lam.v, d.v);
      for (const [x, o, s] of [[0, o1, s1], [1, o2, s2]]) { P.line([x - 0.06, x - 0.06], [o - 1.96 * s, o + 1.96 * s], { c: "currentColor", w: 2 }); P.dots([x - 0.06], [o], { c: "currentColor", r: 5 }); }
      P.dots([0.06, 1.06], [m1, m2], { c: C[1], r: 6 });
      const z1 = (m1 - o1) / s1, z2 = (m2 - o2) / s2;
      P.legend([["観測 ± 95%", "currentColor"], ["モデル（閉じた式）", C[1]]], { right: true });
      out.textContent = `モデル ${(100 * m1).toFixed(2)}%、${(100 * m2).toFixed(2)}%（観測 ${(100 * o1).toFixed(2)}%、${(100 * o2).toFixed(2)}%）。χ² = (${z1.toFixed(2)})² + (${z2.toFixed(2)})² = ${(z1 * z1 + z2 * z2).toFixed(2)}。尾根に沿って λ を上げ d を下げると目標 1 は合ったまま、目標 2 だけが動く。χ² = 0 は λ 0.0186、d 0.645 付近。`;
    }
    draw();
  };

  // 最小 2 乗法（A6）
  W.lsq = host => {
    const { ctrl, fig, out } = frame(host, "最小 2 乗法：多項式の次数を変えて当てはめる");
    const deg = slider(ctrl, "次数", 0, 9, 1, 3, v => v.toFixed(0), draw);
    const xs = linspace(-1, 1, 14); seed = 7;
    const ys = xs.map(x => 0.3 + 0.8 * Math.tanh(1.6 * x) + 0.12 * randn());
    const P = new Plot(fig, { xlim: [-1.1, 1.1], ylim: [-1, 1.6], xlabel: "x", ylabel: "y" });
    function solve(A, y) {
      const n = A[0].length, M = Array.from({ length: n }, (_, i) => Array.from({ length: n + 1 }, (_, j) => j < n ? A.reduce((s, r) => s + r[i] * r[j], 0) : A.reduce((s, r, k) => s + r[i] * y[k], 0)));
      for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; [M[i], M[p]] = [M[p], M[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; } }
      return M.map((r, i) => r[n] / r[i]);
    }
    function draw() {
      P.clear(); const k = deg.v, F = xs.map(x => Array.from({ length: k + 1 }, (_, j) => x ** j)), beta = solve(F, ys);
      const f = x => beta.reduce((s, b, j) => s + b * x ** j, 0), gx = linspace(-1.1, 1.1, 300);
      P.line(gx, gx.map(f), { c: C[0] }); P.dots(xs, ys, { c: C[1], r: 4.5 });
      const rss = ys.reduce((s, y, i) => s + (y - f(xs[i])) ** 2, 0);
      out.textContent = `係数 ${k + 1} 個、残差の 2 乗和 ${rss.toFixed(3)}。次数を上げると点には近づきますが、点と点の間や端で暴れます（臨床の本の第 9 章の過学習、シミュレーション本の第 15 章の「範囲の端では外れやすい」）。`;
    }
    draw();
  };

  // 例の CEA（第 19 章）
  W.cea = host => {
    const { ctrl, fig, out } = frame(host, "例の CEA：検査なし vs 60〜75 歳に 5 年ごと");
    const lam = slider(ctrl, "λ", 0.01, 0.04, 0.0005, 0.02, v => v.toFixed(4), draw);
    const d = slider(ctrl, "d", 0.2, 0.95, 0.01, 0.6, v => v.toFixed(2), draw);
    const mu = slider(ctrl, "μ", 0.003, 0.03, 0.0005, 0.01, v => v.toFixed(4), draw);
    const ce = slider(ctrl, "検査の費用（万円）", 1, 15, 0.5, 5, v => v.toFixed(1), draw);
    const cc = slider(ctrl, "がんの費用（万円）", 50, 600, 10, 200, v => v.toFixed(0), draw);
    const ql = slider(ctrl, "がん 1 人で失う QALY", 0.5, 5, 0.1, 2, v => v.toFixed(1), draw);
    const P = new Plot(fig, { xlim: [50, 85], ylim: [0, 0.2], xlabel: "年齢", ylabel: "がんの累積", yfmt: v => (100 * v).toFixed(0) + "%" });
    function draw() {
      P.clear(); const [xa] = cohort(lam.v, mu.v, d.v, []), [xb, ne] = cohort(lam.v, mu.v, d.v, [60, 65, 70, 75]);
      const ages = linspace(50, 85, 36);
      P.line(ages, xa.map(x => x[2]), { c: C[1] }); P.line(ages, xb.map(x => x[2]), { c: C[0] });
      P.legend([["検査なし", C[1]], ["60・65・70・75 歳に検査", C[0]]]);
      const ca = xa[35][2], cb = xb[35][2], dc = ne * ce.v * 1e4 + (cb - ca) * cc.v * 1e4, dq = (ca - cb) * ql.v;
      out.textContent = `85 歳までのがん ${(100 * ca).toFixed(2)}% → ${(100 * cb).toFixed(2)}%。増分費用 ${(dc / 1e4).toFixed(1)} 万円、増分 QALY ${dq.toFixed(4)}、ICER ${dq > 0 ? (dc / dq / 1e4).toFixed(0) + " 万円/QALY" : "—"}（基本の値で約 101 万円）。`;
    }
    draw();
  };

  window.mountWidgets = function (root) {
    root.querySelectorAll("div.w[data-w]").forEach(el => {
      if (el.dataset.mounted) return;
      el.dataset.mounted = "1";
      const f = W[el.dataset.w];
      if (!f) { el.textContent = "（図 " + el.dataset.w + " はありません）"; return; }
      try { f(el); } catch (e) { el.textContent = "図を描けませんでした：" + e.message; console.error(e); }
    });
  };

  // MkDocs Material: document$ fires on the first load and after each instant navigation.
  if (window.document$) window.document$.subscribe(({ body }) => window.mountWidgets(body));
})();
