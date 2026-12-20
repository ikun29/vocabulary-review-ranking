'use strict';
/**
 * v3_algo Stage 1B: 100-Seed Paired CRN Evaluation of Scale-Invariant Multi-Model Consensus Policies
 * (fixing raw gain amplitude imbalance across P_cal, L, and M_S):
 *   - norm_ens:     mean of mean-normalized gains across {P_cal, L, M_S}
 *   - norm_minimax: min of mean-normalized gains across {P_cal, L, M_S}
 *   - norm_lcb05:   mean - 0.5*sd of mean-normalized gains
 *   - rank_ens:     Borda average percentile rank across {P_cal, L, M_S}
 *   - rank_minimax: worst-case percentile rank across {P_cal, L, M_S}
 *   - norm_pm:      mean-normalized 2-model spacing-aware ensemble {P_cal, M_S}
 */
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

const REPO = path.resolve(__dirname, '..');
const V2_DATA = path.join(REPO, 'v2_rev/data');
const V3_RES = path.join(REPO, 'v3_algo/results');

const day = 86400000;
const W = [0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666,
           0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542];
const A_DEF = W[20];
const round8 = x => Math.round(x * 1e8) * 1e-8;
const F_DEF = round8(Math.exp((-1 / A_DEF) * Math.log(0.9)) - 1);
const EXP_W8 = Math.exp(W[8]);
const INV_EXP_ST = 1 / Math.exp(W[17] * W[18]);
const S_MIN = 0.001;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

const INIT_S_GOOD = W[2];
const INIT_D_GOOD = clamp(round8(W[4] - Math.exp(W[5] * 2) + 1), 1, 10);
const INIT_D_EASY = round8(W[4] - Math.exp(W[5] * 3) + 1);
const INIT_IVL_GOOD = clamp(Math.round(INIT_S_GOOD), 1, 3650);

function draw(k) {
  k = Math.imul(k ^ (k >>> 16), 0x21f0aaad);
  k = Math.imul(k ^ (k >>> 15), 0x735a2d97);
  return ((k ^ (k >>> 15)) >>> 0) / 4294967296;
}
function rPower(dt, S, k = 1.0) { return Math.pow(1 + F_DEF * dt / (k * S > 1e-9 ? k * S : 1e-9), -A_DEF); }
function rExp(dt, S, k = 1.0) { return Math.pow(0.9, dt / (k * S > 1e-9 ? k * S : 1e-9)); }
function rHLR(dt, C, F, w) {
  const h = w[0] * Math.pow(1 + C, w[1]) * Math.pow(1 + F, w[2]);
  return Math.exp(-Math.LN2 * dt / (h > 1e-9 ? h : 1e-9));
}
function rMS(dt, prevIvl, C, F, w) {
  const ldt = Math.log1p(dt > 0 ? dt : 0), lpi = Math.log1p(prevIvl > 0 ? prevIvl : 0);
  const lc = Math.log1p(C > 0 ? C : 0), lf = Math.log1p(F > 0 ? F : 0);
  const z = clamp(w[0] + w[1] * ldt + w[2] * lpi + w[3] * lc + w[4] * lf + w[5] * ldt * lpi, -30, 30);
  return 1 / (1 + Math.exp(-z));
}
function fastNextS(S, D, tInt, g) {
  if (tInt === 0) {
    const sinc = Math.pow(S, -W[19]) * Math.exp(W[17] * (g - 3 + W[18]));
    const masked = g >= 2 ? (sinc > 1 ? sinc : 1) : sinc;
    return round8(clamp(S * masked, S_MIN, 36500));
  }
  const r = round8(Math.pow(1 + F_DEF * tInt / S, -A_DEF));
  if (g === 1) {
    const sf = round8(clamp(W[11] * Math.pow(D, -W[12]) * (Math.pow(S + 1, W[13]) - 1) * Math.exp((1 - r) * W[14]), S_MIN, 36500));
    const smin = round8(S * INV_EXP_ST);
    return clamp(smin, S_MIN, sf);
  }
  return round8(clamp(S * (1 + EXP_W8 * (11 - D) * Math.pow(S, -W[9]) * (Math.exp((1 - r) * W[10]) - 1)), S_MIN, 36500));
}
function fastNextD(D, g) {
  const delta = -W[6] * (g - 3);
  return clamp(round8(W[7] * INIT_D_EASY + (1 - W[7]) * (D + round8(delta * (10 - D) / 9))), 1, 10);
}
function gainP(S, D, t, H, k = 1.0) {
  const tInt = Math.floor(t), p = rPower(t, S, k);
  const g = p * rPower(H, fastNextS(S, D, tInt, 3), k) + (1 - p) * rPower(H, fastNextS(S, D, tInt, 1), k) - rPower(t + H, S, k);
  return g > 0 ? g : 0;
}
function gainL(t, C, F, H, lCoef) {
  const p = rHLR(t, C, F, lCoef);
  const g = p * rHLR(H, C + 1, F, lCoef) + (1 - p) * rHLR(H, C, F + 1, lCoef) - rHLR(t + H, C, F, lCoef);
  return g > 0 ? g : 0;
}
function gainMS(t, prevIvl, C, F, H, msCoef) {
  const p = rMS(t, prevIvl, C, F, msCoef);
  const g = p * rMS(H, t, C + 1, F, msCoef) + (1 - p) * rMS(H, t, C, F + 1, msCoef) - rMS(t + H, prevIvl, C, F, msCoef);
  return g > 0 ? g : 0;
}
function probModel(m, dt, c, opp) {
  if (m === 'P_cal') return rPower(dt, c.S, opp.k_p);
  if (m === 'E_cal') return rExp(dt, c.S, opp.k_e);
  if (m === 'L') return rHLR(dt, c.ok, c.bad, opp.l_coef);
  if (m === 'M_S') return rMS(dt, c.prev_ivl || 0, c.ok, c.bad, opp.ms_coef);
  throw new Error(m);
}

const BASE_10_SEEDS = [9377, 73259, 11213, 28411, 37783, 49727, 59509, 68491, 79031, 81547];
const SEEDS_100 = BASE_10_SEEDS.slice();
for (let i = 10; i < 100; i++) SEEDS_100.push((100003 + i * 7919) >>> 0);

function toRanks(vals) {
  const n = vals.length;
  if (n <= 1) return new Float64Array(n).fill(1.0);
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => vals[a] - vals[b]);
  const r = new Float64Array(n);
  for (let i = 0; i < n; i++) r[idx[i]] = i / (n - 1);
  return r;
}

function runNormSim(deck, policy, genModel, seed, oppParams, scorers, trackDecomp = false) {
  const limit = 20, H = 7, days = 14, newWords = 20, pause = 7;
  const w = deck.cards.map(a => ({
    S: a.S, D: a.D, at: a.at, interval: a.interval, prev_ivl: a.prev_ivl || 0,
    due: a.due, first: a.first, id: a.id, ok: a.ok, bad: a.bad, isInit: 1,
  }));
  const U = seed ^ deck.seed;
  const needRank = (policy === 'rank_ens' || policy === 'rank_minimax');

  for (let t = 0; t < days; t++) {
    const at = deck.start + t * day;
    const dueIdx = [];
    for (let i = 0; i < w.length; i++) if (w[i].due <= at) dueIdx.push(i);
    const M = dueIdx.length;
    if (M > 0) {
      const gp = new Float64Array(M), gl = new Float64Array(M), gm = new Float64Array(M);
      const elArr = new Float64Array(M);
      let sp = 0, sl = 0, sm = 0;
      for (let j = 0; j < M; j++) {
        const s = w[dueIdx[j]];
        const el = (at - s.at) / day;
        elArr[j] = el;
        const vp = gainP(s.S, s.D, el, H, oppParams.k_p);
        const vl = gainL(el, s.ok, s.bad, H, oppParams.l_coef);
        const vm = gainMS(el, s.prev_ivl || 0, s.ok, s.bad, H, oppParams.ms_coef);
        gp[j] = vp; gl[j] = vl; gm[j] = vm;
        sp += vp; sl += vl; sm += vm;
      }
      const mp = sp / M + 1e-9, ml = sl / M + 1e-9, mm = sm / M + 1e-9;
      let rp, rl, rm;
      if (needRank) { rp = toRanks(gp); rl = toRanks(gl); rm = toRanks(gm); }

      const tMul1 = Math.imul(t + 1, 2654435761);
      const cands = new Array(M);
      for (let j = 0; j < M; j++) {
        const s = w[dueIdx[j]];
        const np = gp[j] / mp, nl = gl[j] / ml, nm = gm[j] / mm;
        let g;
        if (policy === 'norm_ens') g = (np + nl + nm) / 3;
        else if (policy === 'norm_minimax') g = Math.min(np, nl, nm);
        else if (policy === 'norm_lcb05') {
          const mu = (np + nl + nm) / 3;
          const sd = Math.sqrt(((np - mu) ** 2 + (nl - mu) ** 2 + (nm - mu) ** 2) / 3);
          g = mu - 0.5 * sd;
        } else if (policy === 'rank_ens') g = (rp[j] + rl[j] + rm[j]) / 3;
        else if (policy === 'rank_minimax') g = Math.min(rp[j], rl[j], rm[j]);
        else if (policy === 'norm_pm') g = 0.5 * (np + nm);
        cands[j] = { s, g, elapsed: elArr[j], tie: draw(U ^ s.id ^ tMul1) };
      }
      cands.sort((a, b) => b.g - a.g || a.tie - b.tie || a.s.id - b.s.id);
      const take = M < limit ? M : limit;
      const tMulH = Math.imul(t + 1, 104729);
      for (let i = 0; i < take; i++) {
        const x = cands[i], s = x.s;
        const hit = draw(U ^ s.id ^ tMulH) < probModel(genModel, x.elapsed, s, oppParams);
        const grade = hit ? 3 : 1;
        const newS = fastNextS(s.S, s.D, Math.floor(x.elapsed), grade);
        const newD = fastNextD(s.D, grade);
        const newIvl = clamp(Math.round(newS), 1, 3650);
        s.prev_ivl = x.elapsed; s.S = newS; s.D = newD; s.at = at; s.interval = newIvl; s.due = at + day * newIvl;
        if (hit) s.ok++; else s.bad++;
      }
    }
    for (let k = 0; k < newWords; k++) {
      w.push({
        S: INIT_S_GOOD, D: INIT_D_GOOD, at, interval: INIT_IVL_GOOD, prev_ivl: 0,
        due: at + day * INIT_IVL_GOOD, first: at, id: 1000000 + t * 100 + k, ok: 1, bad: 0, isInit: 0,
      });
    }
  }
  const endAt = deck.start + (days + pause) * day;
  const out = {};
  for (const sc of scorers) {
    let tot = 0, initTot = 0, newTot = 0;
    for (let i = 0; i < w.length; i++) {
      const s = w[i];
      const p = probModel(sc, (endAt - s.at) / day, s, oppParams);
      tot += p;
      if (trackDecomp) { if (s.isInit) initTot += p; else newTot += p; }
    }
    out[sc] = trackDecomp ? { tot, init: initTot, new: newTot } : tot;
  }
  return out;
}

if (!isMainThread) {
  const { tasks } = workerData;
  const policies = ['norm_ens', 'norm_minimax', 'norm_lcb05', 'rank_ens', 'rank_minimax', 'norm_pm'];
  const gens = ['P_cal', 'L', 'M_S'];
  const scorers = ['P_cal', 'L', 'M_S', 'E_cal'];
  const out = [];
  for (const { deck, oppParams } of tasks) {
    const res = { user: deck.unit, scores: {}, decomp: {} };
    for (const g of gens) {
      res.scores[g] = {};
      for (const pol of policies) {
        const sumSc = { P_cal: 0, L: 0, M_S: 0, E_cal: 0 };
        let dInit = 0, dNew = 0;
        const doD = (g === 'P_cal');
        for (const seed of SEEDS_100) {
          const r = runNormSim(deck, pol, g, seed, oppParams, scorers, doD);
          for (const sc of scorers) sumSc[sc] += doD ? r[sc].tot : r[sc];
          if (doD) { dInit += r.P_cal.init; dNew += r.P_cal.new; }
        }
        res.scores[g][pol] = {};
        for (const sc of scorers) res.scores[g][pol][sc] = sumSc[sc] / 100;
        if (doD) res.decomp[pol] = { init: dInit / 100, new: dNew / 100 };
      }
    }
    out.push(res);
  }
  parentPort.postMessage(out);
  process.exit(0);
}

function runPool(allTasks) {
  const nWorkers = Math.min(Math.max(1, os.cpus().length - 1), allTasks.length, 24);
  const buckets = Array.from({ length: nWorkers }, () => []);
  allTasks.forEach((t, i) => buckets[i % nWorkers].push(t));
  return new Promise((resolve, reject) => {
    const merged = [];
    let done = 0;
    for (let w = 0; w < nWorkers; w++) {
      const worker = new Worker(__filename, { workerData: { tasks: buckets[w] } });
      worker.on('message', msg => merged.push(...msg));
      worker.on('error', reject);
      worker.on('exit', code => {
        if (code !== 0) reject(new Error(`Worker exited ${code}`));
        if (++done === nWorkers) resolve(merged.sort((a,b) => a.user - b.user));
      });
    }
  });
}

(async () => {
  const t0 = Date.now();
  const appData = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'app_data.json'), 'utf8'));
  const maiData = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'mai_data.json'), 'utf8'));
  const fitted = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'fitted_params.json'), 'utf8'));

  console.log('1/2 Running Scale-Invariant Consensus (App n=31 x 100 seeds)...');
  const appNorm = await runPool(appData.decks240.map(d => ({ deck: d, oppParams: fitted.app_recall[1 - (d.unit % 2)] })));
  console.log(`  App done in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

  console.log('2/2 Running Scale-Invariant Consensus (MaiMemo n=283 x 100 seeds)...');
  const t1 = Date.now();
  const maiNorm = await runPool(maiData.decks240.map(d => ({ deck: d, oppParams: fitted.mai_recall[1 - (d.unit % 2)] })));
  console.log(`  MaiMemo done in ${((Date.now() - t1) / 1000).toFixed(1)}s`);

  // Merge into algoA_app_100.json & algoA_mai_100.json
  for (const [fn, normArr] of [['algoA_app_100.json', appNorm], ['algoA_mai_100.json', maiNorm]]) {
    const p = path.join(V3_RES, fn);
    const base = JSON.parse(fs.readFileSync(p, 'utf8'));
    const byU = new Map(normArr.map(x => [x.user, x]));
    for (const u of base) {
      const add = byU.get(u.user);
      for (const g of ['P_cal', 'L', 'M_S']) Object.assign(u.scores[g], add.scores[g]);
      Object.assign(u.decomp, add.decomp);
    }
    fs.writeFileSync(p, JSON.stringify(base));
  }
  console.log(`Merged Scale-Invariant Consensus into algoA JSONs in ${((Date.now() - t0) / 1000).toFixed(1)}s!`);
})();

