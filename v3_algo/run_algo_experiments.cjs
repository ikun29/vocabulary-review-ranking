'use strict';
/**
 * v3_algo Stage 1: 100-Seed Paired CRN Evaluation of TWO New Mitigation Algorithms:
 *   Algorithm A (Cross-Model Robust Intraday Ranking):
 *     - PureGain(P_def), PureGain(P_cal), PureGain(L), PureGain(M_S) (full 3x3 Goodhart closure!)
 *     - EnsGain: 1/3 * (g^(P_cal) + g^(L) + g^(M_S))
 *     - MinimaxGain: min(g^(P_cal), g^(L), g^(M_S))
 *     - LCBGain(0.5): mean - 0.5 * sd(g^(P_cal), g^(L), g^(M_S))
 *     - LCBGain(1.0): mean - 1.0 * sd(g^(P_cal), g^(L), g^(M_S))
 *     - GeoMeanGain: (g^(P_cal) * g^(L) * g^(M_S))^(1/3) (multiplicative consensus)
 *     Evaluated across ALL generators {P_cal, L, M_S} x ALL scorers {P_cal, L, M_S, E_cal}
 *     on BOTH App (n=31) and MaiMemo (n=283) with 100 paired CRN seeds!
 *
 *   Algorithm B (Power-Damped Cost-Aware Ranking, g_i / c_i^gamma):
 *     - Sweeps gamma in {0.0, 0.25, 0.50, 0.75, 1.0} for BOTH M4 (LOOCV LP) and Log-OLS (LOOCV)
 *       and Static (c_i) across Duan (primary mean), M4_cal (co-primary mean), and Static (misspecified)
 *       60-second stochastic clocks (both Unmatched Total Effect AND Pairwise 2-Rule Count-Matched vs Static Rate!)
 *     - Also evaluates 100-seed new-vs-initial card decomposition for RobustGain vs PureGain(P) vs Earliest Due!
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

function rPower(dt, S, k = 1.0) {
  return Math.pow(1 + F_DEF * dt / (k * S > 1e-9 ? k * S : 1e-9), -A_DEF);
}
function rExp(dt, S, k = 1.0) {
  return Math.pow(0.9, dt / (k * S > 1e-9 ? k * S : 1e-9));
}
function rHLR(dt, C, F, w) {
  const h = w[0] * Math.pow(1 + C, w[1]) * Math.pow(1 + F, w[2]);
  return Math.exp(-Math.LN2 * dt / (h > 1e-9 ? h : 1e-9));
}
function rMS(dt, prevIvl, C, F, w) {
  const ldt = Math.log1p(dt > 0 ? dt : 0);
  const lpi = Math.log1p(prevIvl > 0 ? prevIvl : 0);
  const lc = Math.log1p(C > 0 ? C : 0);
  const lf = Math.log1p(F > 0 ? F : 0);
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
  const nextD = D + round8(delta * (10 - D) / 9);
  return clamp(round8(W[7] * INIT_D_EASY + (1 - W[7]) * nextD), 1, 10);
}

function gainP(S, D, t, H, k = 1.0) {
  const tInt = Math.floor(t);
  const p = rPower(t, S, k);
  const sG = fastNextS(S, D, tInt, 3);
  const sA = fastNextS(S, D, tInt, 1);
  const g = p * rPower(H, sG, k) + (1 - p) * rPower(H, sA, k) - rPower(t + H, S, k);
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

function probModel(modelName, dt, card, oppParams) {
  if (modelName === 'P_def') return rPower(dt, card.S, 1.0);
  if (modelName === 'P_cal') return rPower(dt, card.S, oppParams.k_p);
  if (modelName === 'E_cal') return rExp(dt, card.S, oppParams.k_e);
  if (modelName === 'L') return rHLR(dt, card.ok, card.bad, oppParams.l_coef);
  if (modelName === 'M_S') return rMS(dt, card.prev_ivl || 0, card.ok, card.bad, oppParams.ms_coef);
  throw new Error('Unknown model: ' + modelName);
}

function predictTiming(b, prevP, D, ebCost, medCost) {
  return clamp(Math.exp(b[0] + b[1] * (1 - prevP) + b[2] * D + b[3] * Math.log(ebCost / medCost) + b[4] * Math.log(medCost)), 0.5, 30);
}

const BASE_10_SEEDS = [9377, 73259, 11213, 28411, 37783, 49727, 59509, 68491, 79031, 81547];
const SEEDS_100 = BASE_10_SEEDS.slice();
for (let i = 10; i < 100; i++) SEEDS_100.push((100003 + i * 7919) >>> 0);

// Priority score for Algorithm A (RobustGain family)
function scoreAlgoA(policy, s, elapsed, H, oppParams) {
  if (policy === 'due') return -s.due;
  if (policy === 'pureP') return gainP(s.S, s.D, elapsed, H, 1.0);
  if (policy === 'purePcal') return gainP(s.S, s.D, elapsed, H, oppParams.k_p);
  if (policy === 'pureL') return gainL(elapsed, s.ok, s.bad, H, oppParams.l_coef);
  if (policy === 'pureMS') return gainMS(elapsed, s.prev_ivl || 0, s.ok, s.bad, H, oppParams.ms_coef);
  // Multi-model consensus family over M = {P_cal, L, M_S}
  const gp = gainP(s.S, s.D, elapsed, H, oppParams.k_p);
  const gl = gainL(elapsed, s.ok, s.bad, H, oppParams.l_coef);
  const gm = gainMS(elapsed, s.prev_ivl || 0, s.ok, s.bad, H, oppParams.ms_coef);
  if (policy === 'ens') return (gp + gl + gm) / 3;
  if (policy === 'minimax') return Math.min(gp, gl, gm);
  if (policy === 'geomean') return Math.cbrt((gp + 1e-6) * (gl + 1e-6) * (gm + 1e-6));
  const mu = (gp + gl + gm) / 3;
  const sd = Math.sqrt(((gp - mu) ** 2 + (gl - mu) ** 2 + (gm - mu) ** 2) / 3);
  if (policy === 'lcb05') return mu - 0.5 * sd;
  if (policy === 'lcb10') return mu - 1.0 * sd;
  throw new Error('Unknown AlgoA policy: ' + policy);
}

function runQuotaSim(deck, policy, genModel, seed, oppParams, scorers, trackDecomp = false) {
  const limit = 20, H = 7, days = 14, newWords = 20, pause = 7;
  const w = deck.cards.map(a => ({
    S: a.S, D: a.D, at: a.at, interval: a.interval, prev_ivl: a.prev_ivl || 0,
    due: a.due, first: a.first, id: a.id, ok: a.ok, bad: a.bad, isInit: 1,
  }));
  const U = seed ^ deck.seed;
  for (let t = 0; t < days; t++) {
    const at = deck.start + t * day;
    const cands = [];
    const tMul1 = Math.imul(t + 1, 2654435761);
    for (let i = 0; i < w.length; i++) {
      const s = w[i];
      if (s.due > at) continue;
      const elapsed = (at - s.at) / day;
      const g = scoreAlgoA(policy, s, elapsed, H, oppParams);
      cands.push({ s, g, elapsed, tie: draw(U ^ s.id ^ tMul1) });
    }
    cands.sort((a, b) => b.g - a.g || a.tie - b.tie || a.s.id - b.s.id);
    const take = cands.length < limit ? cands.length : limit;
    const tMulH = Math.imul(t + 1, 104729);
    for (let i = 0; i < take; i++) {
      const x = cands[i];
      const s = x.s;
      const hit = draw(U ^ s.id ^ tMulH) < probModel(genModel, x.elapsed, s, oppParams);
      const grade = hit ? 3 : 1;
      const newS = fastNextS(s.S, s.D, Math.floor(x.elapsed), grade);
      const newD = fastNextD(s.D, grade);
      const newIvl = clamp(Math.round(newS), 1, 3650);
      s.prev_ivl = x.elapsed;
      s.S = newS; s.D = newD; s.at = at; s.interval = newIvl; s.due = at + day * newIvl;
      if (hit) s.ok++; else s.bad++;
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

// Generator-based 60s stochastic runner for Algorithm B (DampedRate: g_i / c_i^gamma)
function* dampedSimSteps(deck, opts) {
  const { estName, gamma, costCenterMode, timingModels, seed, limit = 60, H = 7, days = 14, newWords = 20 } = opts;
  const w = deck.cards.map(a => ({
    S: a.S, D: a.D, at: a.at, interval: a.interval, prev_ivl: a.prev_ivl || 0,
    due: a.due, first: a.first, id: a.id, ok: a.ok, bad: a.bad, cost: a.cost,
  }));
  const U = seed ^ deck.seed;
  let reviews = 0, meanSelD = 0, selN = 0;

  for (let t = 0; t < days; t++) {
    const at = deck.start + t * day;
    const cands = [];
    const tMul1 = Math.imul(t + 1, 2654435761);
    for (let i = 0; i < w.length; i++) {
      const s = w[i];
      if (s.due > at) continue;
      const elapsed = (at - s.at) / day;
      const prev = rPower(elapsed, s.S, 1.0);
      const eb = s.cost ?? deck.costDefault ?? 1;
      let predCost = eb;
      if (estName !== 'static') {
        predCost = predictTiming(timingModels[estName], prev, s.D, eb, deck.costDefault);
      }
      let center = eb;
      if (costCenterMode !== 'static') {
        center = predictTiming(timingModels[costCenterMode], prev, s.D, eb, deck.costDefault);
      }
      const gRaw = gainP(s.S, s.D, elapsed, H, 1.0);
      const prio = gamma === 0 ? gRaw : (gRaw / Math.pow(predCost, gamma));
      cands.push({ s, g: prio, center, elapsed, tie: draw(U ^ s.id ^ tMul1) });
    }
    cands.sort((a, b) => b.g - a.g || a.tie - b.tie || a.s.id - b.s.id);
    const eligible = [];
    let used = 0;
    const tMulN = Math.imul(t + 1, 54787) ^ 193939;
    const z = deck.costDraw;
    for (let i = 0; i < cands.length; i++) {
      const x = cands[i];
      const u = draw(U ^ x.s.id ^ tMulN);
      const actual = x.center * z[Math.floor(u * z.length)] / deck.costMean;
      if (used + actual > limit + 1e-8) break;
      used += actual;
      eligible.push({ s: x.s, elapsed: x.elapsed });
    }
    const dailyCap = yield eligible.length;
    const cap = dailyCap ?? eligible.length;
    const tMulH = Math.imul(t + 1, 104729);
    for (let i = 0; i < cap; i++) {
      const x = eligible[i];
      const s = x.s;
      selN++; meanSelD += s.D;
      const hit = draw(U ^ s.id ^ tMulH) < rPower(x.elapsed, s.S, 1.0);
      const grade = hit ? 3 : 1;
      const newS = fastNextS(s.S, s.D, Math.floor(x.elapsed), grade);
      const newD = fastNextD(s.D, grade);
      const newIvl = clamp(Math.round(newS), 1, 3650);
      s.prev_ivl = x.elapsed;
      s.S = newS; s.D = newD; s.at = at; s.interval = newIvl; s.due = at + day * newIvl;
      if (hit) s.ok++; else s.bad++;
      reviews++;
    }
    for (let k = 0; k < newWords; k++) {
      w.push({
        S: INIT_S_GOOD, D: INIT_D_GOOD, at, interval: INIT_IVL_GOOD, prev_ivl: 0,
        due: at + day * INIT_IVL_GOOD, first: at, id: 1000000 + t * 100 + k, ok: 1, bad: 0, cost: deck.costDefault,
      });
    }
  }
  const endAt = deck.start + (days + 7) * day;
  let score = 0;
  for (let i = 0; i < w.length; i++) score += rPower((endAt - w[i].at) / day, w[i].S, 1.0);
  return { score, reviews, meanD: selN ? meanSelD / selN : 0 };
}

function runDampedFree(deck, opts) {
  const g = dampedSimSteps(deck, opts);
  let r = g.next();
  while (!r.done) r = g.next(r.value);
  return r.value;
}

function runDampedMatchedPair(deck, optsA, optsB) {
  const gA = dampedSimSteps(deck, optsA);
  const gB = dampedSimSteps(deck, optsB);
  let rA = gA.next(), rB = gB.next();
  while (!rA.done) {
    const cap = rA.value < rB.value ? rA.value : rB.value;
    rA = gA.next(cap);
    rB = gB.next(cap);
  }
  return [rA.value, rB.value];
}

// ==================== WORKER EXECUTION ====================
if (!isMainThread) {
  const { mode, tasks } = workerData;
  const out = [];
  if (mode === 'algoA') {
    const policies = ['due', 'pureP', 'purePcal', 'pureL', 'pureMS', 'ens', 'minimax', 'geomean', 'lcb05', 'lcb10'];
    const gens = ['P_cal', 'L', 'M_S'];
    const scorers = ['P_cal', 'L', 'M_S', 'E_cal'];
    for (const { deck, oppParams } of tasks) {
      const res = { user: deck.unit, scores: {}, decomp: {} };
      for (const g of gens) {
        res.scores[g] = {};
        for (const pol of policies) {
          const sumSc = { P_cal: 0, L: 0, M_S: 0, E_cal: 0 };
          let dInit = 0, dNew = 0;
          const doDecomp = (g === 'P_cal' && (pol === 'due' || pol === 'pureP' || pol === 'ens' || pol === 'minimax' || pol === 'lcb05' || pol === 'pureL'));
          for (const seed of SEEDS_100) {
            const r = runQuotaSim(deck, pol, g, seed, oppParams, scorers, doDecomp);
            for (const sc of scorers) sumSc[sc] += doDecomp ? r[sc].tot : r[sc];
            if (doDecomp) { dInit += r.P_cal.init; dNew += r.P_cal.new; }
          }
          res.scores[g][pol] = {};
          for (const sc of scorers) res.scores[g][pol][sc] = sumSc[sc] / SEEDS_100.length;
          if (doDecomp) res.decomp[pol] = { init: dInit / SEEDS_100.length, new: dNew / SEEDS_100.length };
        }
      }
      out.push(res);
    }
  } else if (mode === 'algoB') {
    const gammas = [0.0, 0.25, 0.50, 0.75, 1.0];
    const centers = ['Duan', 'M4_cal', 'static'];
    const ests = ['M4', 'LogOLS'];
    for (const { deck, timingModels } of tasks) {
      deck.costMean = deck.costDraw.reduce((a, b) => a + b, 0) / deck.costDraw.length;
      const res = { user: deck.unit, free: {}, matched: {} };
      for (const cc of centers) {
        res.free[cc] = {};
        res.matched[cc] = {};
        // Reference: Static Rate (static, gamma=1.0)
        let refSc = 0, refRev = 0, refD = 0;
        for (const seed of SEEDS_100) {
          const r = runDampedFree(deck, { estName: 'static', gamma: 1.0, costCenterMode: cc, timingModels, seed });
          refSc += r.score; refRev += r.reviews; refD += r.meanD;
        }
        res.free[cc]['static_ref'] = { score: refSc / 100, reviews: refRev / 100, meanD: refD / 100 };

        for (const est of ests) {
          res.free[cc][est] = {};
          res.matched[cc][est] = {};
          for (const gam of gammas) {
            const gk = `g${Math.round(gam * 100)}`;
            let fSc = 0, fRev = 0, fD = 0;
            let mEstSc = 0, mRefSc = 0, mRev = 0, mEstD = 0, mRefD = 0;
            for (const seed of SEEDS_100) {
              const rf = runDampedFree(deck, { estName: est, gamma: gam, costCenterMode: cc, timingModels, seed });
              fSc += rf.score; fRev += rf.reviews; fD += rf.meanD;
              const [rA, rB] = runDampedMatchedPair(
                deck,
                { estName: est, gamma: gam, costCenterMode: cc, timingModels, seed },
                { estName: 'static', gamma: 1.0, costCenterMode: cc, timingModels, seed }
              );
              mEstSc += rA.score; mRefSc += rB.score; mRev += rA.reviews; mEstD += rA.meanD; mRefD += rB.meanD;
            }
            res.free[cc][est][gk] = { score: fSc / 100, reviews: fRev / 100, meanD: fD / 100 };
            res.matched[cc][est][gk] = {
              est_score: mEstSc / 100, ref_score: mRefSc / 100, reviews: mRev / 100,
              est_meanD: mEstD / 100, ref_meanD: mRefD / 100,
            };
          }
        }
      }
      out.push(res);
    }
  }
  parentPort.postMessage(out);
  process.exit(0);
}

// ==================== MAIN ORCHESTRATOR ====================
function runPool(mode, allTasks) {
  const nWorkers = Math.min(Math.max(1, os.cpus().length - 1), allTasks.length, 24);
  const buckets = Array.from({ length: nWorkers }, () => []);
  allTasks.forEach((t, i) => buckets[i % nWorkers].push(t));
  return new Promise((resolve, reject) => {
    const merged = [];
    let done = 0;
    for (let w = 0; w < nWorkers; w++) {
      const worker = new Worker(__filename, { workerData: { mode, tasks: buckets[w] } });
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
  fs.mkdirSync(V3_RES, { recursive: true });
  const appData = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'app_data.json'), 'utf8'));
  const maiData = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'mai_data.json'), 'utf8'));
  const fitted = JSON.parse(fs.readFileSync(path.join(V2_DATA, 'fitted_params.json'), 'utf8'));

  console.log('1/3 Running Algorithm A (RobustGain 10-policy x 3-gen x 4-scorer, 100 seeds) on App (n=31)...');
  const appTasksA = appData.decks240.map(deck => ({
    deck, oppParams: fitted.app_recall[1 - (deck.unit % 2)],
  }));
  const appResA = await runPool('algoA', appTasksA);
  console.log(`  App Algo A done in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

  console.log('2/3 Running Algorithm B (DampedRate gamma={0..1}, 100 seeds) on App Timing (n=30)...');
  const t1 = Date.now();
  const appTasksB = appData.decks240.filter(c => c.timing && c.timing.n >= 10).map(deck => ({
    deck, timingModels: fitted.app_timing_loocv[String(deck.unit)],
  }));
  const appResB = await runPool('algoB', appTasksB);
  console.log(`  App Algo B done in ${((Date.now() - t1) / 1000).toFixed(1)}s`);

  console.log('3/3 Running Algorithm A (RobustGain 10-policy x 3-gen x 4-scorer, 100 seeds) on MaiMemo (n=283)...');
  const t2 = Date.now();
  const maiTasksA = maiData.decks240.map(deck => ({
    deck, oppParams: fitted.mai_recall[1 - (deck.unit % 2)],
  }));
  const maiResA = await runPool('algoA', maiTasksA);
  console.log(`  MaiMemo Algo A done in ${((Date.now() - t2) / 1000).toFixed(1)}s`);

  fs.writeFileSync(path.join(V3_RES, 'algoA_app_100.json'), JSON.stringify(appResA));
  fs.writeFileSync(path.join(V3_RES, 'algoA_mai_100.json'), JSON.stringify(maiResA));
  fs.writeFileSync(path.join(V3_RES, 'algoB_damped_100.json'), JSON.stringify(appResB));
  console.log(`ALL v3_algo 100-SEED EXPERIMENTS COMPLETE in ${((Date.now() - t0) / 1000).toFixed(1)}s!`);
})();

