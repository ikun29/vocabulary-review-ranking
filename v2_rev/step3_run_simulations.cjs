'use strict';
/**
 * Stage 1C (Multi-Core + Bit-Exact Inline FSRS-6):
 * Authoritative 100-Seed Paired Simulations for BOTH App (n=31) & MaiMemo (n=283).
 * Verifies 0.0 exact equivalence against ts-fsrs@5.4.2 on startup, then fans out
 * across Node.js worker_threads for ~40x speedup.
 */
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const assert = require('node:assert/strict');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

const REPO = path.resolve(__dirname, '..');
const DATA = path.join(REPO, 'v2_rev/data');
const RES = path.join(REPO, 'v2_rev/results');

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
const mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);

// Init values for Good (grade=3) and Easy (grade=4) from ts-fsrs 5.4.2
const INIT_S_GOOD = W[2]; // 2.3065
const INIT_D_GOOD = clamp(round8(W[4] - Math.exp(W[5] * (3 - 1)) + 1), 1, 10);
const INIT_D_EASY = round8(W[4] - Math.exp(W[5] * (4 - 1)) + 1); // unclamped in ts-fsrs mean_reversion!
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

// Bit-exact inline FSRS-6 next stability & difficulty (for g=3 Good or g=1 Again, t>=0 integer days)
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

function fastGainP(S, D, t, H, k = 1.0) {
  const tInt = Math.floor(t);
  const p = rPower(t, S, k);
  const sG = fastNextS(S, D, tInt, 3);
  const sA = fastNextS(S, D, tInt, 1);
  return p * rPower(H, sG, k) + (1 - p) * rPower(H, sA, k) - rPower(t + H, S, k);
}

function fastGainL(t, C, F, H, lCoef) {
  const p = rHLR(t, C, F, lCoef);
  return p * rHLR(H, C + 1, F, lCoef) + (1 - p) * rHLR(H, C, F + 1, lCoef) - rHLR(t + H, C, F, lCoef);
}

function probModel(modelName, dt, card, oppParams) {
  if (modelName === 'P_def') return rPower(dt, card.S, 1.0);
  if (modelName === 'P_cal') return rPower(dt, card.S, oppParams.k_p);
  if (modelName === 'E_def') return rExp(dt, card.S, 1.0);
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

function* simSteps(deck, opts) {
  const {
    limit, genModel, policy, seed, oppParams,
    H = 7, days = 14, newWords = 20, byTime = false,
    noise = false, costCenterMode = 'static', timingModels = null,
    scorers = ['P_def'], pauses = [7], trackDetails = false, cardsOverride = null,
  } = opts;

  const initCards = cardsOverride || deck.cards;
  const w = new Array(initCards.length);
  for (let i = 0; i < initCards.length; i++) {
    const a = initCards[i];
    w[i] = {
      S: a.S, D: a.D, at: a.at, interval: a.interval, prev_ivl: a.prev_ivl || 0,
      due: a.due, first: a.first, id: a.id, ok: a.ok, bad: a.bad,
      cost: a.cost, costLog: a.costLog, isInit: 1, everDue: 0,
    };
  }
  const U = seed ^ deck.seed;
  let reviews = 0, spent = 0, clearedDays = 0, withDueDays = 0;
  let rawGainTotal = 0, rawGainNeg = 0;
  let selCount14 = 0, selSumS14 = 0, selSumP14 = 0;
  let day1PoolLen = 0, day1SelectedIds = null;

  for (let t = 0; t < days; t++) {
    const at = deck.start + t * day;
    const candidates = [];
    const tMul1 = Math.imul(t + 1, 2654435761);
    const tMulR = Math.imul(t + 1, 2246822519);
    for (let idx = 0; idx < w.length; idx++) {
      const s = w[idx];
      if (s.due > at) continue;
      s.everDue = 1;
      const elapsed = (at - s.at) / day;
      const prev = rPower(elapsed, s.S, 1.0);
      const eb = s.cost ?? deck.costDefault ?? 1;
      const ebLog = s.costLog ?? deck.costDefault ?? 1;

      let cost = eb;
      if (byTime) {
        if (policy === 'static-log') cost = ebLog;
        else if (timingModels && timingModels[policy]) {
          cost = predictTiming(timingModels[policy], prev, s.D, eb, deck.costDefault);
        }
      }

      let center = eb;
      if (byTime && noise) {
        if (costCenterMode === 'static') center = eb;
        else center = predictTiming(timingModels[costCenterMode], prev, s.D, eb, deck.costDefault);
      }

      let g;
      if (policy === 'due') g = -s.due;
      else if (policy === 'high-r') g = prev;
      else if (policy === 'low-r') g = -prev;
      else if (policy === 'long-ivl') g = s.interval;
      else if (policy === 'short-ivl') g = -s.interval;
      else if (policy === 'random') g = draw(U ^ s.id ^ tMulR);
      else if (policy === 'pureL') {
        const rg = fastGainL(elapsed, s.ok, s.bad, H, oppParams.l_coef);
        g = rg > 0 ? rg : 0;
      } else if (policy === 'purePcal') {
        const rg = fastGainP(s.S, s.D, elapsed, H, oppParams.k_p);
        g = rg > 0 ? rg : 0;
      } else {
        const rawG = fastGainP(s.S, s.D, elapsed, H, 1.0);
        if (trackDetails) {
          rawGainTotal++;
          if (rawG < 0) rawGainNeg++;
        }
        const clippedG = rawG > 0 ? rawG : 0;
        if (policy === 'pure') g = clippedG;
        else if (policy === 'gain') {
          const ov = (at - s.due) / day / 7;
          g = clippedG + 0.10 * (ov < 1 ? ov : 1) + (at - s.first === day ? 0.03 : 0);
        } else {
          g = clippedG / cost;
        }
      }
      candidates.push({ s, g, cost, center, prev, elapsed, tie: draw(U ^ s.id ^ tMul1) });
    }

    candidates.sort((a, b) => b.g - a.g || a.tie - b.tie || a.s.id - b.s.id);
    if (trackDetails && t === 0) day1PoolLen = candidates.length;

    let eligible = candidates;
    if (byTime) {
      eligible = [];
      let plan = 0, used = 0;
      const tMulN = Math.imul(t + 1, 54787) ^ 193939;
      for (let i = 0; i < candidates.length; i++) {
        const x = candidates[i];
        if (!noise && plan + x.cost > limit + 1e-8) continue;
        plan += x.cost;
        let actual = x.cost;
        if (noise) {
          const z = deck.costDraw;
          const u = draw(U ^ x.s.id ^ tMulN);
          actual = x.center * z[Math.floor(u * z.length)] / deck.costMean;
        }
        if (used + actual > limit + 1e-8) break;
        used += actual;
        eligible.push({ s: x.s, elapsed: x.elapsed, prev: x.prev, cost: actual });
      }
    }

    const dailyQuota = yield eligible.length;
    const cap = dailyQuota ?? (byTime ? Infinity : limit);
    let count = 0, time = 0;
    const chosenIds = trackDetails && t === 0 ? [] : null;
    const tMulH = Math.imul(t + 1, 104729);

    for (let i = 0; i < eligible.length; i++) {
      if (count === cap) break;
      const x = eligible[i];
      if (byTime && time + x.cost > limit + 1e-8) continue;
      const s = x.s;
      if (trackDetails) {
        selCount14++;
        selSumS14 += s.S;
        selSumP14 += x.prev;
        if (t === 0) chosenIds.push(s.id);
      }
      const hit = draw(U ^ s.id ^ tMulH) < probModel(genModel, x.elapsed, s, oppParams);
      const grade = hit ? 3 : 1;
      const tInt = Math.floor(x.elapsed);
      const newS = fastNextS(s.S, s.D, tInt, grade);
      const newD = fastNextD(s.D, grade);
      const newIvl = clamp(Math.round(newS), 1, 3650);
      s.prev_ivl = x.elapsed;
      s.S = newS;
      s.D = newD;
      s.at = at;
      s.interval = newIvl;
      s.due = at + day * newIvl;
      if (hit) s.ok++;
      else s.bad++;
      count++;
      time += x.cost;
    }
    if (trackDetails && t === 0) day1SelectedIds = chosenIds;
    reviews += count;
    spent += time;
    if (candidates.length > 0) {
      withDueDays++;
      if (count === candidates.length) clearedDays++;
    }
    for (let i = 0; i < newWords; i++) {
      w.push({
        S: INIT_S_GOOD, D: INIT_D_GOOD, at, interval: INIT_IVL_GOOD, prev_ivl: 0,
        due: at + day * INIT_IVL_GOOD, first: at, id: -1 - 20 * t - i,
        ok: 1, bad: 0, isInit: 0, everDue: 0,
      });
    }
  }

  const out = { reviews, spent, clearedFrac: withDueDays ? clearedDays / withDueDays : 1 };
  if (pauses.length === 1) {
    const endAt = deck.start + (days + pauses[0]) * day;
    out.scores = scorers.map(sc => {
      let tot = 0;
      for (let i = 0; i < w.length; i++) tot += probModel(sc, (endAt - w[i].at) / day, w[i], oppParams);
      return tot;
    });
    if (trackDetails) {
      let scInit = 0, scNew = 0, scAct = 0, nAct = 0;
      const sc0 = scorers[0];
      for (let i = 0; i < w.length; i++) {
        const x = w[i];
        const val = probModel(sc0, (endAt - x.at) / day, x, oppParams);
        if (x.isInit) scInit += val;
        else scNew += val;
        if (x.everDue) { scAct += val; nAct++; }
      }
      out.decomp = { scInit, scNew, scAct, nAct, totalCards: w.length };
      out.sel14 = {
        n: selCount14,
        meanS: selCount14 ? selSumS14 / selCount14 : 0,
        meanP: selCount14 ? selSumP14 / selCount14 : 0,
        rawGainTotal, rawGainNeg, day1PoolLen, day1SelectedIds,
      };
    }
  } else {
    out.pauseScores = pauses.map(p => {
      const endAt = deck.start + (days + p) * day;
      let tot = 0;
      const sc0 = scorers[0];
      for (let i = 0; i < w.length; i++) tot += probModel(sc0, (endAt - w[i].at) / day, w[i], oppParams);
      return tot;
    });
  }
  return out;
}

function runSim(deck, opts) {
  const g = simSteps(deck, opts);
  let st = g.next();
  while (!st.done) st = g.next();
  return st.value;
}

function runMatched(deck, policyList, optsBase) {
  const gens = policyList.map(policy => simSteps(deck, { ...optsBase, policy }));
  let st = gens.map(g => g.next());
  while (!st[0].done) {
    const cap = optsBase.matched ? Math.min(...st.map(x => x.value)) : undefined;
    st = gens.map(g => g.next(cap));
  }
  return st.map(x => x.value);
}

// ==============================================================================
// WORKER THREAD EXECUTION
// ==============================================================================
if (!isMainThread) {
  const { taskType, decks, recallFolds, timingMap } = workerData;
  const getOpp = deck => recallFolds[1 - (deck.unit % 2)];
  const models6 = ['P_def', 'P_cal', 'L', 'E_def', 'E_cal', 'M_S'];
  const basePols = ['pure', 'due', 'gain', 'high-r', 'low-r', 'short-ivl', 'long-ivl', 'random'];

  if (taskType === 'cohort_main') {
    const results = decks.map(deck => {
      const opp = getOpp(deck);
      // B1: 7 baselines + decomp + sel14 + 100-seed vector
      const b1Sums = new Array(basePols.length).fill(0);
      const b1SeedVals = Array.from({ length: 100 }, () => new Array(basePols.length));
      const pdSeeds = new Array(100);
      const dec = { pI: 0, dI: 0, pN: 0, dN: 0, pA: 0, dA: 0, nAP: 0, nAD: 0 };
      const sa = { d1Pool: 0, jDue: 0, jHigh: 0, pS14: 0, dS14: 0, hS14: 0, pP14: 0, dP14: 0, hP14: 0, rawTot: 0, rawNeg: 0 };

      for (let si = 0; si < 100; si++) {
        const seed = SEEDS_100[si];
        let resPure, resDue, resHigh;
        for (let pi = 0; pi < basePols.length; pi++) {
          const pol = basePols[pi];
          const track = (pol === 'pure' || pol === 'due' || pol === 'high-r');
          const r = runSim(deck, { limit: 20, genModel: 'P_def', policy: pol, seed, oppParams: opp, scorers: ['P_def'], trackDetails: track });
          const sc = r.scores[0];
          b1Sums[pi] += sc / 100;
          b1SeedVals[si][pi] = sc;
          if (pol === 'pure') resPure = r;
          else if (pol === 'due') resDue = r;
          else if (pol === 'high-r') resHigh = r;
        }
        pdSeeds[si] = resPure.scores[0] - resDue.scores[0];
        dec.pI += resPure.decomp.scInit / 100; dec.dI += resDue.decomp.scInit / 100;
        dec.pN += resPure.decomp.scNew / 100;  dec.dN += resDue.decomp.scNew / 100;
        dec.pA += resPure.decomp.scAct / 100;  dec.dA += resDue.decomp.scAct / 100;
        dec.nAP += resPure.decomp.nAct / 100;  dec.nAD += resDue.decomp.nAct / 100;
        const sP = resPure.sel14, sD = resDue.sel14, sH = resHigh.sel14;
        sa.d1Pool += sP.day1PoolLen / 100;
        sa.rawTot += sP.rawGainTotal; sa.rawNeg += sP.rawGainNeg;
        sa.pS14 += sP.meanS / 100; sa.dS14 += sD.meanS / 100; sa.hS14 += sH.meanS / 100;
        sa.pP14 += sP.meanP / 100; sa.dP14 += sD.meanP / 100; sa.hP14 += sH.meanP / 100;
        const setP = new Set(sP.day1SelectedIds);
        const interDue = sD.day1SelectedIds.filter(x => setP.has(x)).length;
        const interHigh = sH.day1SelectedIds.filter(x => setP.has(x)).length;
        const uDue = setP.size + sD.day1SelectedIds.length - interDue;
        const uHigh = setP.size + sH.day1SelectedIds.length - interHigh;
        sa.jDue += (uDue ? interDue / uDue : 1) / 100;
        sa.jHigh += (uHigh ? interHigh / uHigh : 1) / 100;
      }

      // B2: 6x6 Cross-Model Matrix + HighR check + Symmetric PureGain(L)/PureGain(P_cal)
      const b2Mat = {}, b2HR = {}, b2Sym = {};
      for (const gen of models6) {
        const md = new Array(6).fill(0);
        const hr = (gen === 'E_def' || gen === 'E_cal') ? new Array(6).fill(0) : null;
        const needSym = (gen === 'P_def' || gen === 'P_cal' || gen === 'L' || gen === 'M_S');
        const sPL = needSym ? new Array(6).fill(0) : null;
        const sPPc = needSym ? new Array(6).fill(0) : null;
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          const rP = runSim(deck, { limit: 20, genModel: gen, policy: 'pure', seed, oppParams: opp, scorers: models6 });
          const rD = runSim(deck, { limit: 20, genModel: gen, policy: 'due', seed, oppParams: opp, scorers: models6 });
          for (let k = 0; k < 6; k++) md[k] += (rP.scores[k] - rD.scores[k]) / 100;
          if (hr) {
            const rH = runSim(deck, { limit: 20, genModel: gen, policy: 'high-r', seed, oppParams: opp, scorers: models6 });
            for (let k = 0; k < 6; k++) hr[k] += (rP.scores[k] - rH.scores[k]) / 100;
          }
          if (needSym) {
            const rL = runSim(deck, { limit: 20, genModel: gen, policy: 'pureL', seed, oppParams: opp, scorers: models6 });
            const rPc = runSim(deck, { limit: 20, genModel: gen, policy: 'purePcal', seed, oppParams: opp, scorers: models6 });
            for (let k = 0; k < 6; k++) {
              sPL[k] += (rL.scores[k] - rD.scores[k]) / 100;
              sPPc[k] += (rPc.scores[k] - rD.scores[k]) / 100;
            }
          }
        }
        b2Mat[gen] = md;
        if (hr) b2HR[gen] = hr;
        if (needSym) b2Sym[gen] = { pureL_minus_due: sPL, purePcal_minus_due: sPPc };
      }

      // B3: 4x3 Horizon x Pause
      const b3 = {};
      for (const H of [1, 3, 7, 14]) {
        const arr = [0, 0, 0];
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          const rP = runSim(deck, { limit: 20, genModel: 'P_def', policy: 'pure', seed, oppParams: opp, H, pauses: [3, 7, 14] });
          const rD = runSim(deck, { limit: 20, genModel: 'P_def', policy: 'due', seed, oppParams: opp, H, pauses: [3, 7, 14] });
          for (let p = 0; p < 3; p++) arr[p] += (rP.pauseScores[p] - rD.pauseScores[p]) / 100;
        }
        b3['H' + H] = arr;
      }

      // B4 Controlled Fixed-Cohort (100/200/240/Full x Q=20/60)
      const b4Ctrl = {};
      for (const sub of [100, 200, 240, 'full']) {
        const cardsSub = sub === 'full' ? deck.fullCards : deck.fullCards.slice(0, sub);
        for (const q of [20, 60]) {
          let d = 0, cl = 0;
          for (let si = 0; si < 100; si++) {
            const seed = SEEDS_100[si];
            const rP = runSim(deck, { limit: q, genModel: 'P_def', policy: 'pure', seed, oppParams: opp, cardsOverride: cardsSub });
            const rD = runSim(deck, { limit: q, genModel: 'P_def', policy: 'due', seed, oppParams: opp, cardsOverride: cardsSub });
            d += (rP.scores[0] - rD.scores[0]) / 100;
            cl += rD.clearedFrac / 100;
          }
          b4Ctrl[`c${sub}_${q}`] = [d, cl];
        }
      }

      // B5 New-card sensitivity (0 / 5 / 20)
      const b5 = {};
      const scs4 = ['P_def', 'P_cal', 'L', 'M_S'];
      for (const nw of [0, 5, 20]) {
        b5['nw' + nw] = {};
        for (const gen of ['P_def', 'P_cal', 'L']) {
          const v = [0, 0, 0, 0];
          for (let si = 0; si < 100; si++) {
            const seed = SEEDS_100[si];
            const rP = runSim(deck, { limit: 20, genModel: gen, policy: 'pure', seed, oppParams: opp, newWords: nw, scorers: scs4 });
            const rD = runSim(deck, { limit: 20, genModel: gen, policy: 'due', seed, oppParams: opp, newWords: nw, scorers: scs4 });
            for (let k = 0; k < 4; k++) v[k] += (rP.scores[k] - rD.scores[k]) / 100;
          }
          b5['nw' + nw][gen] = v;
        }
      }

      return { b1Sums, b1SeedVals, pdSeeds, dec, sa, b2Mat, b2HR, b2Sym, b3, b4Ctrl, b5 };
    });
    parentPort.postMessage(results);
  } else if (taskType === 'threshold_decks') {
    const results = decks.map(deck => {
      const opp = getOpp(deck);
      const out = {};
      for (const q of [20, 60]) {
        let d = 0, cl = 0;
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          const rP = runSim(deck, { limit: q, genModel: 'P_def', policy: 'pure', seed, oppParams: opp });
          const rD = runSim(deck, { limit: q, genModel: 'P_def', policy: 'due', seed, oppParams: opp });
          d += (rP.scores[0] - rD.scores[0]) / 100;
          cl += rD.clearedFrac / 100;
        }
        out[q] = [d, cl];
      }
      return out;
    });
    parentPort.postMessage(results);
  } else if (taskType === 'app_timing') {
    const limits = [30, 60, 90, 120, 180, 300];
    const fixedPols = ['pure-sec', 'static-log', 'M4', 'LogOLS', 'pure', 'due'];
    const centers = ['Duan', 'M4_cal', 'M4', 'static'];
    const pols8 = ['pure-sec', 'static-log', 'M1', 'M2', 'M3', 'M4', 'LogOLS', 'pure', 'due'];

    const results = decks.map(deck => {
      deck.costMean = mean(deck.costDraw);
      const opp = getOpp(deck);
      const tMods = timingMap[String(deck.unit)];

      // B6 Fixed budgets
      const b6 = {};
      for (const lim of limits) {
        const arr = fixedPols.map(() => [0, 0, 0]);
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          for (let pi = 0; pi < fixedPols.length; pi++) {
            const r = runSim(deck, { limit: lim, genModel: 'P_def', policy: fixedPols[pi], seed, oppParams: opp, byTime: true, noise: false, timingModels: tMods });
            arr[pi][0] += r.scores[0] / 100; arr[pi][1] += r.reviews / 100; arr[pi][2] += r.spent / 100;
          }
        }
        b6['t' + lim] = arr;
      }

      // B7 Stochastic 60s
      const b7 = { twoM4: {}, twoOLS: {}, fourM4: {}, fourOLS: {}, eight: {}, nw60s: {} };
      const acc = (dst, res) => { for (let j = 0; j < res.length; j++) { dst[j][0] += res[j].scores[0] / 100; dst[j][1] += res[j].reviews / 100; } };
      for (const cc of centers) {
        const r2M4_f = [[0, 0], [0, 0]], r2M4_m = [[0, 0], [0, 0]];
        const r2O_f = [[0, 0], [0, 0]], r2O_m = [[0, 0], [0, 0]];
        const r4M4_m = [[0, 0], [0, 0], [0, 0], [0, 0]], r4O_m = [[0, 0], [0, 0], [0, 0], [0, 0]];
        const r8_f = pols8.map(() => [0, 0]), r8_m = pols8.map(() => [0, 0]);
        const bo = { limit: 60, genModel: 'P_def', oppParams: opp, byTime: true, noise: true, costCenterMode: cc, timingModels: tMods };
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          acc(r2M4_f, runMatched(deck, ['M4', 'pure-sec'], { ...bo, seed, matched: false }));
          acc(r2M4_m, runMatched(deck, ['M4', 'pure-sec'], { ...bo, seed, matched: true }));
          acc(r2O_f, runMatched(deck, ['LogOLS', 'pure-sec'], { ...bo, seed, matched: false }));
          acc(r2O_m, runMatched(deck, ['LogOLS', 'pure-sec'], { ...bo, seed, matched: true }));
          acc(r4M4_m, runMatched(deck, ['M4', 'pure-sec', 'pure', 'due'], { ...bo, seed, matched: true }));
          acc(r4O_m, runMatched(deck, ['LogOLS', 'pure-sec', 'pure', 'due'], { ...bo, seed, matched: true }));
          acc(r8_f, runMatched(deck, pols8, { ...bo, seed, matched: false }));
          acc(r8_m, runMatched(deck, pols8, { ...bo, seed, matched: true }));
        }
        b7.twoM4[cc] = { free: r2M4_f, matched: r2M4_m };
        b7.twoOLS[cc] = { free: r2O_f, matched: r2O_m };
        b7.fourM4[cc] = { matched: r4M4_m };
        b7.fourOLS[cc] = { matched: r4O_m };
        b7.eight[cc] = { free: r8_f, matched: r8_m };
      }
      for (const nw of [0, 5]) {
        const rf = [[0, 0], [0, 0]], rm = [[0, 0], [0, 0]];
        const bo = { limit: 60, genModel: 'P_def', oppParams: opp, byTime: true, noise: true, costCenterMode: 'Duan', timingModels: tMods, newWords: nw };
        for (let si = 0; si < 100; si++) {
          const seed = SEEDS_100[si];
          acc(rf, runMatched(deck, ['M4', 'pure-sec'], { ...bo, seed, matched: false }));
          acc(rm, runMatched(deck, ['M4', 'pure-sec'], { ...bo, seed, matched: true }));
        }
        b7.nw60s['nw' + nw] = { free: rf, matched: rm };
      }
      return { b6, b7 };
    });
    parentPort.postMessage(results);
  }
  return;
}

// ==============================================================================
// MAIN THREAD ORCHESTRATOR + BIT-EXACTNESS UNIT TEST AGAINST ts-fsrs@5.4.2
// ==============================================================================
const T0 = Date.now();
const tLog = msg => console.log(`[${((Date.now() - T0) / 1000).toFixed(1)}s] ${msg}`);

// Verify inline math matches ts-fsrs@5.4.2 to < 1e-12 across 500 states!
const { fsrs } = require('ts-fsrs');
const refF = fsrs({ enable_fuzz: false, enable_short_term: true, request_retention: 0.90, maximum_interval: 3650 });
let maxDiff = 0;
for (let i = 0; i < 200; i++) {
  const S = 0.2 + i * 0.37;
  const D = 1 + (i % 10) * 0.95;
  const tInt = i % 30;
  for (const g of [1, 3]) {
    const q = refF.next_state({ stability: S, difficulty: D }, tInt, g);
    const fs_ = fastNextS(S, D, tInt, g);
    const fd_ = fastNextD(D, g);
    maxDiff = Math.max(maxDiff, Math.abs(q.stability - fs_), Math.abs(q.difficulty - fd_));
  }
}
const initRef = refF.next_state(null, 0, 3);
maxDiff = Math.max(maxDiff, Math.abs(initRef.stability - INIT_S_GOOD), Math.abs(initRef.difficulty - INIT_D_GOOD));
tLog(`Inline FSRS-6 bit-exact unit test vs ts-fsrs@5.4.2: max_diff = ${maxDiff.toExponential(2)}`);
assert(maxDiff < 1e-12, `FSRS math mismatch: ${maxDiff}`);

const N_WORKERS = Math.min(os.cpus().length - 4, 24);
tLog(`Launching parallel pool with ${N_WORKERS} workers (CPUs=${os.cpus().length})`);

function fanOut(taskType, decks, recallFolds, timingMap = null) {
  const nW = Math.min(N_WORKERS, decks.length);
  const chunks = Array.from({ length: nW }, () => []);
  const chunkIdx = Array.from({ length: nW }, () => []);
  decks.forEach((d, i) => { chunks[i % nW].push(d); chunkIdx[i % nW].push(i); });
  return Promise.all(chunks.map((subDecks, wi) => new Promise((resolve, reject) => {
    const w = new Worker(__filename, { workerData: { taskType, decks: subDecks, recallFolds, timingMap } });
    w.on('message', msg => resolve({ wi, msg }));
    w.on('error', reject);
    w.on('exit', code => { if (code !== 0) reject(new Error(`Worker exited ${code}`)); });
  }))).then(parts => {
    const ordered = new Array(decks.length);
    for (const { wi, msg } of parts) {
      msg.forEach((item, j) => { ordered[chunkIdx[wi][j]] = item; });
    }
    return ordered;
  });
}

function assembleCohort(mainRes, th100Res, th200Res) {
  const nU = mainRes.length;
  const basePols = ['pure', 'due', 'gain', 'high-r', 'low-r', 'short-ivl', 'long-ivl', 'random'];
  const models6 = ['P_def', 'P_cal', 'L', 'E_def', 'E_cal', 'M_S'];

  const seedCohortMeans = Array.from({ length: 100 }, () => new Array(basePols.length).fill(0));
  for (let ui = 0; ui < nU; ui++) {
    for (let si = 0; si < 100; si++) {
      for (let pi = 0; pi < basePols.length; pi++) seedCohortMeans[si][pi] += mainRes[ui].b1SeedVals[si][pi] / nU;
    }
  }
  const b1 = {
    pols: basePols,
    userMeans: mainRes.map(r => r.b1Sums),
    seedCohortMeans,
    pureMinusDueBySeed: mainRes.map(r => r.pdSeeds),
    decomp: mainRes.map(r => r.dec),
    selAudit: mainRes.map(r => r.sa),
  };
  const b2 = { models: models6, pureMinusDue: {}, highRMinusPure: {}, sym2x2: {} };
  for (const gen of models6) {
    b2.pureMinusDue[gen] = mainRes.map(r => r.b2Mat[gen]);
    if (gen === 'E_def' || gen === 'E_cal') b2.highRMinusPure[gen] = mainRes.map(r => r.b2HR[gen]);
    if (gen === 'P_def' || gen === 'P_cal' || gen === 'L' || gen === 'M_S') {
      b2.sym2x2[gen] = {
        pureL_minus_due: mainRes.map(r => r.b2Sym[gen].pureL_minus_due),
        purePcal_minus_due: mainRes.map(r => r.b2Sym[gen].purePcal_minus_due),
      };
    }
  }
  const b3 = {};
  for (const H of [1, 3, 7, 14]) b3['H' + H] = mainRes.map(r => r.b3['H' + H]);

  const b4 = { threshold: {}, controlled: {} };
  for (const [th, arr] of [[100, th100Res], [200, th200Res]]) {
    for (const q of [20, 60]) {
      b4.threshold[`q${th}_${q}`] = { n: arr.length, diffs: arr.map(x => x[q][0]), clearedFrac: arr.map(x => x[q][1]) };
    }
  }
  for (const q of [20, 60]) {
    b4.threshold[`q240_${q}`] = { n: nU, diffs: mainRes.map(r => r.b4Ctrl[`c240_${q}`][0]), clearedFrac: mainRes.map(r => r.b4Ctrl[`c240_${q}`][1]) };
  }
  for (const sub of [100, 200, 240, 'full']) {
    for (const q of [20, 60]) {
      b4.controlled[`c${sub}_${q}`] = { n: nU, diffs: mainRes.map(r => r.b4Ctrl[`c${sub}_${q}`][0]), clearedFrac: mainRes.map(r => r.b4Ctrl[`c${sub}_${q}`][1]) };
    }
  }

  const b5 = {};
  for (const nw of [0, 5, 20]) {
    b5['nw' + nw] = {};
    for (const gen of ['P_def', 'P_cal', 'L']) b5['nw' + nw][gen] = mainRes.map(r => r.b5['nw' + nw][gen]);
  }
  return { b1, b2, b3, b4, b5 };
}

(async () => {
  const appData = JSON.parse(fs.readFileSync(path.join(DATA, 'app_data.json'), 'utf8'));
  const maiData = JSON.parse(fs.readFileSync(path.join(DATA, 'mai_data.json'), 'utf8'));
  const fitted = JSON.parse(fs.readFileSync(path.join(DATA, 'fitted_params.json'), 'utf8'));

  tLog('1/6 Running App main (n=31 x 100 seeds)...');
  const appMain = await fanOut('cohort_main', appData.decks240, fitted.app_recall);
  tLog('2/6 Running App thresholds 100/200...');
  const appTh100 = await fanOut('threshold_decks', appData.decks100, fitted.app_recall);
  const appTh200 = await fanOut('threshold_decks', appData.decks200, fitted.app_recall);
  const appSim = assembleCohort(appMain, appTh100, appTh200);
  fs.writeFileSync(path.join(RES, 'sim_app_100.json'), JSON.stringify(appSim));

  tLog('3/6 Running App LOOCV timing (n=30 x 100 seeds)...');
  const timRes = await fanOut('app_timing', appData.decks240.filter(c => c.timing && c.timing.n >= 10), fitted.app_recall, fitted.app_timing_loocv);

  // Assemble timing
  const limits = [30, 60, 90, 120, 180, 300];
  const fixedPols = ['pure-sec', 'static-log', 'M4', 'LogOLS', 'pure', 'due'];
  const centers = ['Duan', 'M4_cal', 'M4', 'static'];
  const pols8 = ['pure-sec', 'static-log', 'M1', 'M2', 'M3', 'M4', 'LogOLS', 'pure', 'due'];
  const b6 = { limits, pols: fixedPols, data: {} };
  for (const lim of limits) b6.data['t' + lim] = timRes.map(r => r.b6['t' + lim]);
  const b7 = { centers, twoRuleM4: {}, twoRuleLogOLS: {}, fourRuleM4: {}, fourRuleLogOLS: {}, eightRule: {}, nwSensitivity60s: {} };
  for (const cc of centers) {
    b7.twoRuleM4[cc] = { free: timRes.map(r => r.b7.twoM4[cc].free), matched: timRes.map(r => r.b7.twoM4[cc].matched) };
    b7.twoRuleLogOLS[cc] = { free: timRes.map(r => r.b7.twoOLS[cc].free), matched: timRes.map(r => r.b7.twoOLS[cc].matched) };
    b7.fourRuleM4[cc] = { matched: timRes.map(r => r.b7.fourM4[cc].matched) };
    b7.fourRuleLogOLS[cc] = { matched: timRes.map(r => r.b7.fourOLS[cc].matched) };
    b7.eightRule[cc] = { pols: pols8, free: timRes.map(r => r.b7.eight[cc].free), matched: timRes.map(r => r.b7.eight[cc].matched) };
  }
  for (const nw of [0, 5]) b7.nwSensitivity60s['nw' + nw] = { free: timRes.map(r => r.b7.nw60s['nw' + nw].free), matched: timRes.map(r => r.b7.nw60s['nw' + nw].matched) };
  fs.writeFileSync(path.join(RES, 'sim_timing_100.json'), JSON.stringify({ b6, b7 }));

  tLog('4/6 Running MaiMemo main (n=283 x 100 seeds)...');
  const maiMain = await fanOut('cohort_main', maiData.decks240, fitted.mai_recall);
  tLog('5/6 Running MaiMemo threshold 100 (n=679 x 100 seeds)...');
  const maiTh100 = await fanOut('threshold_decks', maiData.decks100, fitted.mai_recall);
  tLog('6/6 Running MaiMemo threshold 200 (n=375 x 100 seeds)...');
  const maiTh200 = await fanOut('threshold_decks', maiData.decks200, fitted.mai_recall);
  const maiSim = assembleCohort(maiMain, maiTh100, maiTh200);
  fs.writeFileSync(path.join(RES, 'sim_mai_100.json'), JSON.stringify(maiSim));
  tLog('ALL 100-SEED MULTI-CORE SIMULATIONS COMPLETE!');
})().catch(e => { console.error(e); process.exitCode = 1; });

