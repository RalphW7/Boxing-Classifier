// Punch detection + classification from MediaPipe pose world landmarks.
// Pure functions (no DOM) so they can be tested outside the browser.

export const KINDS = ["jab", "cross", "hook", "uppercut"];
export const IDX = { nose: 0, lsh: 11, rsh: 12, lel: 13, rel: 14, lwr: 15, rwr: 16, lhip: 23, rhip: 24 };

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const n = norm(a) || 1; return mul(a, 1 / n); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const angleDeg = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(unit(a), unit(b))))) * 180 / Math.PI;

// Turn one MediaPipe worldLandmarks array into the joints we use.
export function toFrame(t, lm) {
  const p = (i) => [lm[i].x, lm[i].y, lm[i].z];
  return {
    t,
    L: { sh: p(IDX.lsh), el: p(IDX.lel), wr: p(IDX.lwr) },
    R: { sh: p(IDX.rsh), el: p(IDX.rel), wr: p(IDX.rwr) },
    hip: mul(add(p(IDX.lhip), p(IDX.rhip)), 0.5),
    vis: Math.min(lm[IDX.lwr].visibility ?? 1, lm[IDX.rwr].visibility ?? 1),
  };
}

// Body-relative axes: "up" along the torso (hips -> shoulders), "in" across the shoulders,
// "fwd" perpendicular to both. Independent of how MediaPipe orients its axes.
function axes(f) {
  const shMid = mul(add(f.L.sh, f.R.sh), 0.5);
  const up = unit(sub(shMid, f.hip));
  const across = unit(sub(f.R.sh, f.L.sh));      // left shoulder -> right shoulder
  const fwd = unit(cross3(up, across));
  return { up, across, fwd };
}

// How far a wrist must travel (in arm lengths) for the motion to count as a punch at all.
// Small guard adjustments and pose-tracking jitter stay under these.
export const MIN_REACH = { extend: 0.18, up: 0.25, across: 0.25 };

export class Detector {
  constructor(opts = {}) {
    this.threshold = opts.threshold ?? 1.2;  // wrist speed in m/s that starts a punch
    this.pre = opts.pre ?? 0.3;              // s of motion before the speed peak used for features
    this.maxWait = opts.maxWait ?? 1.0;      // s after the peak to wait for the arm to come back
    this.frames = [];
    this.checked = 0;                        // frames[0..checked) already examined as peak candidates
    this.pending = { L: null, R: null };     // punch on each side that has started but not finished
    this.lastEmit = { L: -1e9, R: -1e9 };
  }

  push(frame) {
    const prev = this.frames[this.frames.length - 1];
    if (prev && frame.t <= prev.t) return [];
    // smooth wrist positions a little: pose tracking jitters frame to frame
    for (const s of ["L", "R"]) frame[s].sw = prev ? add(mul(prev[s].sw, 0.5), mul(frame[s].wr, 0.5)) : frame[s].wr;
    this.frames.push(frame);
    // speed over the last ~60 ms, not frame to frame, so jitter doesn't read as fast motion
    let j = this.frames.length - 1;
    while (j > 0 && frame.t - this.frames[j - 1].t <= 0.06) j--;
    const back = this.frames[Math.max(0, j - 1)];
    for (const s of ["L", "R"]) frame[s].speed = back === frame ? 0 : norm(sub(frame[s].sw, back[s].sw)) / (frame.t - back.t);
    while (this.frames.length && frame.t - this.frames[0].t > 3.0) { this.frames.shift(); this.checked = Math.max(0, this.checked - 1); }

    // 1. find new speed peaks (needs ~0.12 s after the peak to know it's the top)
    while (this.checked < this.frames.length && this.frames[this.checked].t <= frame.t - 0.12) {
      const fk = this.frames[this.checked++];
      for (const side of ["L", "R"]) {
        const v = fk[side].speed;
        if (v < this.threshold || this.pending[side] || fk.t - this.lastEmit[side] < 0.25) continue;
        if (this.frames.some((f) => Math.abs(f.t - fk.t) <= 0.12 && f[side].speed > v)) continue;
        this.pending[side] = { side, peak: fk, speed: v, startT: fk.t - this.pre };
      }
    }

    // 2. a punch is finished once that wrist has come most of the way back and slowed down
    const out = [];
    for (const side of ["L", "R"]) {
      const p = this.pending[side];
      if (!p) continue;
      const seg = this.frames.filter((f) => f.t >= p.startT);
      const reach = seg.map((f) => norm(sub(f[side].sw, f[side].sh)));
      const start = reach[0], far = Math.max(...reach), nowR = reach[reach.length - 1];
      const cameBack = far - start > 0.02 && nowR <= start + 0.45 * (far - start);
      const settled = frame[side].speed < 0.45 * this.threshold;
      const timedOut = frame.t - p.peak.t > this.maxWait;
      if (!((cameBack && settled) || timedOut)) continue;
      this.pending[side] = null;
      this.lastEmit[side] = frame.t;
      if (seg.length < 6) continue;
      out.push({ t: p.peak.t, doneT: frame.t, side, speed: p.speed, win: seg, peak: p.peak, completed: cameBack });
    }
    return out;
  }
}

// Did the wrist actually go somewhere? Filters out twitches and tracking noise.
export function isRealPunch(named) {
  return named.extGain >= MIN_REACH.extend || named.upTravel >= MIN_REACH.up || named.inTravel >= MIN_REACH.across;
}

// Features for one punch. stance: "orthodox" (left hand leads) or "southpaw".
export function features(ev, stance) {
  const S = ev.side, O = S === "L" ? "R" : "L";
  const lead = stance === "southpaw" ? "R" : "L";
  const hand = S === lead ? 0 : 1;            // 0 = lead hand, 1 = rear hand
  const ax = axes(ev.win[0]);
  const inward = S === "L" ? ax.across : mul(ax.across, -1);
  const armLen = ev.win.reduce((s, f) => s + norm(sub(f[S].sh, f[S].el)) + norm(sub(f[S].el, f[S].wr)), 0) / ev.win.length || 0.6;

  const rel = ev.win.map((f) => sub(f[S].wr, f[S].sh));
  const dist = rel.map((r) => norm(r) / armLen);
  const elbow = ev.win.map((f) => angleDeg(sub(f[S].sh, f[S].el), sub(f[S].wr, f[S].el)));
  let ext = 0; dist.forEach((d, i) => { if (d > dist[ext]) ext = i; });
  const d0 = rel[0];
  const disp = rel.map((r) => mul(sub(r, d0), 1 / armLen));
  const comp = (v) => [dot(v, inward), dot(v, ax.up), dot(v, ax.fwd)];
  const dExt = comp(disp[ext]);
  const upTravel = Math.max(...disp.map((v) => dot(v, ax.up)));
  const inTravel = Math.max(...disp.map((v) => dot(v, inward)));
  let path = 0; for (let i = 1; i <= ext; i++) path += norm(sub(rel[i], rel[i - 1])) / armLen;
  const straight = path > 0 ? norm(disp[ext]) / path : 0;
  const elbowUp = dot(sub(ev.win[ext][S].el, ev.win[ext][S].sh), ax.up) / armLen;
  const other = ev.peak[O].speed / (ev.peak[S].speed || 1);

  // 6-point trajectory of the wrist in body coordinates (for the trained model)
  const traj = [];
  for (let j = 0; j < 6; j++) {
    const i = Math.round((j / 5) * (disp.length - 1));
    traj.push(...comp(disp[i]));
  }
  const named = {
    hand, extRatio: dist[ext], extGain: dist[ext] - dist[0], elbowAtExt: elbow[ext],
    dIn: dExt[0], dUp: dExt[1], dFwd: dExt[2], upTravel, inTravel, straight, elbowUp, other,
  };
  const vec = [hand * 2, named.extRatio, named.extGain, named.elbowAtExt / 60, dExt[0], dExt[1], dExt[2],
    upTravel, inTravel, straight, elbowUp, Math.min(other, 2), ...traj.map((x) => x * 0.5)];
  return { named, vec };
}

// No training data: simple rules.
// Returns null when the motion doesn't clearly look like any punch, so nothing is shown.
export function ruleClassify(named) {
  const { hand, elbowAtExt, extGain, upTravel, inTravel } = named;
  if (!isRealPunch(named)) return null;
  if (elbowAtExt > 140 && extGain > MIN_REACH.extend && upTravel < 0.35) return hand === 0 ? "jab" : "cross";
  if (upTravel >= MIN_REACH.up && upTravel >= inTravel) return "uppercut";
  if (inTravel >= MIN_REACH.across) return "hook";
  return null;
}

// k-nearest neighbours on standardized features, trained on recorded samples.
export class KNN {
  constructor(samples, k = 5) {
    this.samples = samples.filter((s) => KINDS.includes(s.label) && Array.isArray(s.vec));
    this.k = k;
    const dim = this.samples[0]?.vec.length || 0;
    this.mean = Array(dim).fill(0); this.std = Array(dim).fill(1);
    if (!this.samples.length) return;
    for (let d = 0; d < dim; d++) {
      const col = this.samples.map((s) => s.vec[d]);
      const m = col.reduce((a, b) => a + b, 0) / col.length;
      const sd = Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / col.length) || 1;
      this.mean[d] = m; this.std[d] = sd;
    }
    this.z = this.samples.map((s) => s.vec.map((x, d) => (x - this.mean[d]) / this.std[d]));
  }
  classes() { return [...new Set(this.samples.map((s) => s.label))]; }
  predict(vec, skip = -1) {
    const q = vec.map((x, d) => (x - this.mean[d]) / this.std[d]);
    const dists = this.z.map((z, i) => [i === skip ? Infinity : Math.hypot(...z.map((v, d) => v - q[d])), i])
      .sort((a, b) => a[0] - b[0]).slice(0, this.k);
    const votes = {};
    for (const [d, i] of dists) if (d < Infinity) votes[this.samples[i].label] = (votes[this.samples[i].label] || 0) + 1 / (d + 1e-3);
    const total = Object.values(votes).reduce((a, b) => a + b, 0) || 1;
    let best = null; for (const c in votes) if (!best || votes[c] > votes[best]) best = c;
    return { label: best, confidence: best ? votes[best] / total : 0 };
  }
  // leave-one-out accuracy on the recorded samples
  selfTest() {
    let ok = 0; const conf = {};
    this.samples.forEach((s, i) => {
      const p = this.predict(s.vec, i).label;
      if (p === s.label) ok++;
      conf[s.label] = conf[s.label] || {}; conf[s.label][p] = (conf[s.label][p] || 0) + 1;
    });
    return { accuracy: this.samples.length ? ok / this.samples.length : 0, confusion: conf, n: this.samples.length };
  }
}
