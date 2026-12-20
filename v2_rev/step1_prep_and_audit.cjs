'use strict';
/**
 * Stage 1A: Complete Raw Data Audit & Preparation for BOTH App and MaiMemo
 * Produces exact screening funnels (P1-7, P2-2), full pre-cutoff training & post-cutoff
 * validation events with spacing/interval features (P1-1, P3-1), controlled fixed-cohort
 * decks + threshold-varying decks (P1-5), and latency rows with log-space shrinkage (P1-3).
 */
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const assert = require('node:assert/strict');

const REPO = path.resolve(__dirname, '..');
const OUT_DIR = path.join(REPO, 'v2_rev/data');
fs.mkdirSync(OUT_DIR, { recursive: true });

const APP_DIR = path.join(REPO, 'inputs');
const MAI_FILE = path.join(REPO, 'inputs/maimemo_fsr.tsv');
const { fsrs } = require('ts-fsrs');

const f = fsrs({ enable_fuzz: false, enable_short_term: true, request_retention: 0.90, maximum_interval: 3650 });
const day = 86400000;
const CN = 8 * 3600000;
const envs = { power: (t, s) => f.forgetting_curve(t, s), exp: (t, s) => 0.9 ** (t / s) };

function hash(s) {
  let n = 2166136261;
  for (const c of String(s)) n = Math.imul(n ^ c.charCodeAt(0), 16777619);
  return n >>> 0;
}
function draw(k) {
  k = Math.imul(k ^ (k >>> 16), 0x21f0aaad);
  k = Math.imul(k ^ (k >>> 15), 0x735a2d97);
  return ((k ^ (k >>> 15)) >>> 0) / 4294967296;
}
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);

function nextState(old, at, grade, id) {
  const elapsed = old ? (at - old.at) / day : 0;
  const q = f.next_state(old && { stability: old.S, difficulty: old.D }, Math.floor(elapsed), grade);
  const interval = f.next_interval(q.stability, Math.floor(elapsed));
  return {
    S: q.stability,
    D: q.difficulty,
    at,
    interval,
    prev_ivl: old ? elapsed : 0,
    due: at + day * interval,
    first: old?.first ?? at,
    id,
  };
}
function gain7(S, D, t) {
  const R = envs.power;
  const p = R(t, S);
  const a = f.next_state({ stability: S, difficulty: D }, Math.floor(t), 3);
  const b = f.next_state({ stability: S, difficulty: D }, Math.floor(t), 1);
  return Math.max(0, p * R(7, a.stability) + (1 - p) * R(7, b.stability) - R(t + 7, S));
}
function timed(e) {
  return Number.isFinite(e.decisionMs) && e.decisionMs >= 250 && e.decisionMs <= 120000 && typeof e.hinted === 'boolean';
}
function normalizeApp(row) {
  const g = row.behavior === 2 && [1, 2, 3, 4].includes(row.rating)
    ? (row.reveal || row.hint ? 1 : row.rating)
    : [1, 2, 4].includes(row.grade)
      ? (row.reveal || row.hint || row.grade !== 4 ? 1 : 3)
      : null;
  if (!g || row.mode !== 'recognize' || !/^b:\d+$/.test(row.card || '') || !['self_report', null].includes(row.outcome) || !row.word) return null;
  return {
    id: row.word,
    g,
    behavior: row.behavior === 2 ? '4-grade' : 'legacy-3-grade',
    at: Math.floor((row.at + CN) / day) * day,
    order: row.at,
    seq: row.seq,
    hinted: row.hint === 0 || row.hint === 1 ? Boolean(row.hint || row.reveal) : null,
    decisionMs: row.decisionMs,
    activeMs: row.activeMs,
  };
}

// 1. Parse App snapshot & history
const snap = JSON.parse(fs.readFileSync(path.join(APP_DIR, 'snapshot.json'), 'utf8'));
const local = new Map();
const appTasks = { total: 0, positive: 0, complete: 0, delayed: 0, twice: 0 };
const userTaskStats = new Map(); // user -> [complete, delayed]
const ratingBreakdown = { rawAnswers: 0, validNormalized: 0, fourGrade: 0, legacyThreeGrade: 0, hintedDemoted: 0 };
const accountsWithRawAnswers = new Set();

for (const line of fs.readFileSync(path.join(APP_DIR, 'research-history.ndjson'), 'utf8').split(/\r?\n/)) {
  if (!line) continue;
  const r = JSON.parse(line);
  if (r.kind === 'task') {
    appTasks.total++;
    if (Number.isFinite(r.lim) && r.lim > 0) {
      appTasks.positive++;
      if (Number.isFinite(r.rev) && r.rev >= 0 && Number.isFinite(r.deferred) && r.deferred >= 0) {
        appTasks.complete++;
        appTasks.delayed += Number(r.deferred > 0);
        appTasks.twice += Number(r.rev + r.deferred >= 2 * r.lim);
        const st = userTaskStats.get(r.u) || [0, 0];
        st[0]++;
        st[1] += Number(r.deferred > 0);
        userTaskStats.set(r.u, st);
      }
    }
    continue;
  }
  if (r.kind === 'answer') {
    ratingBreakdown.rawAnswers++;
    accountsWithRawAnswers.add(r.u);
  }
  if (!Number.isFinite(r.at) || r.at < 1e12 || r.at > Date.parse(snap.capturedAt)) continue;
  let ev = null;
  if (r.kind === 'reset') {
    ev = { reset: r.reset ?? [], at: Math.floor((r.at + CN) / day) * day, order: r.at, seq: r.seq };
  } else if (r.kind === 'answer') {
    ev = normalizeApp(r);
    if (!ev) continue;
    ratingBreakdown.validNormalized++;
    if (ev.behavior === '4-grade') ratingBreakdown.fourGrade++;
    else ratingBreakdown.legacyThreeGrade++;
    if (ev.hinted) ratingBreakdown.hintedDemoted++;
  }
  if (!ev) continue;
  if (!local.has(r.u)) local.set(r.u, []);
  local.get(r.u).push(ev);
}

const perUserDeferRates = [...userTaskStats.values()].map(([tot, del]) => del / tot);
const appDeferStats = {
  ...appTasks,
  taskDeferPct: +(100 * appTasks.delayed / appTasks.complete).toFixed(2),
  usersWithCompleteTasks: perUserDeferRates.length,
  userEqualMeanDeferPct: +(100 * mean(perUserDeferRates)).toFixed(2),
  userMedianDeferPct: +(100 * perUserDeferRates.slice().sort((a, b) => a - b)[Math.floor(perUserDeferRates.length / 2)]).toFixed(2),
};

// 2. Parse MaiMemo raw TSV
const publicEvents = new Map();
const maiMap = { '1': 3, '2': 2, '3': 1, '4': 4 };
let latestMai = 0, firstMai = Infinity, maiScanned = 0, maiValid = 0;

async function readMai() {
  const rl = readline.createInterface({ input: fs.createReadStream(MAI_FILE), crlfDelay: Infinity });
  let h = false;
  for await (const line of rl) {
    if (!h) { h = true; continue; }
    maiScanned++;
    const x = line.split('\t');
    const at = Date.parse(x[4] + 'T00:00:00Z');
    const g = maiMap[x[7]];
    if (!x[0] || !x[1] || !Number.isFinite(at) || !g) continue;
    const number = Date.parse(x[8]?.replace(' ', 'T') + 'Z');
    if (!publicEvents.has(x[0])) publicEvents.set(x[0], []);
    publicEvents.get(x[0]).push({ id: x[1], at, g, order: Number.isFinite(number) ? number : at, seq: maiScanned });
    if (at > latestMai) latestMai = at;
    if (at < firstMai) firstMai = at;
    maiValid++;
  }
}

function buildDataset(users, datasetName, lastObserved) {
  const decks = { 100: [], 200: [], 240: [] };
  const cutoffStats = { 100: [], 200: [], 240: [] };
  const trainEvents = []; // pre-cutoff review events for unit in primary 240 cohort
  const valEvents = [];   // post-cutoff first-week validation events for primary 240 cohort
  const latencyUsers = [];
  const coverage = {
    totalUsers: users.size,
    d7: 0,
    d7w100: 0,
    d7w200: 0,
    d7w240: 0,
    valUsers: 0,
    valEvents: 0,
    timedSimUsers: 0,
    timedValUsers: 0,
    timedValEvents: 0,
  };
  const preTime = [];
  let unit = 0;

  for (const [user, history] of users) {
    history.sort((a, b) => a.at - b.at || a.order - b.order || a.seq - b.seq);
    const cards = new Map();
    const byDay = new Map();
    const timeRows = [];
    const costs = new Map(); // id -> [count, sumMs, sumLogSec, sumHint]
    const trainTiming = [];
    const testTiming = [];
    const earlier = [];
    const userPreEvents = [];
    const userValEvents = [];

    for (const e of history) {
      if (!byDay.has(e.at)) byDay.set(e.at, []);
      byDay.get(e.at).push(e);
    }

    const caps = { 100: null, 200: null, 240: null };
    let aDays = 0, gc = 0, preOk = 0, preTot = 0;

    for (const [at, events] of byDay) {
      const seen = new Set();
      for (const e of events) {
        if (e.reset) {
          for (const id of e.reset) cards.delete(id);
          continue;
        }
        if (seen.has(e.id)) continue;
        seen.add(e.id);
        const old = cards.get(e.id);
        const id = hash(e.id);

        if (datasetName === 'app' && old && timed(e)) {
          const observed = clamp(e.decisionMs, 500, 30000) / 1000;
          const [cnt, totMs, totLogSec] = costs.get(e.id) ?? [0, 0, 0];
          const recall = envs.power((at - old.at) / day, old.S);
          if (!caps[240]) {
            if (earlier.length >= 10) {
              const med = earlier[Math.floor(earlier.length / 2)];
              const ebArith = (totMs / 1000 + 3 * med) / (cnt + 3);
              const ebLog = Math.exp((totLogSec + 3 * Math.log(med)) / (cnt + 3));
              trainTiming.push([observed, med, ebArith, recall, old.D, cnt, ebLog]);
            }
            const pos = earlier.findIndex(x => x > observed);
            earlier.splice(pos < 0 ? earlier.length : pos, 0, observed);
          } else if (at >= caps[240].start && at < caps[240].start + 7 * day && caps[240].start + 7 * day <= lastObserved + day && caps[240].timing.n >= 10) {
            const med = caps[240].timing.median / 1000;
            const ebArith = (totMs / 1000 + 3 * med) / (cnt + 3);
            const ebLog = Math.exp((totLogSec + 3 * Math.log(med)) / (cnt + 3));
            testTiming.push([observed, med, ebArith, recall, old.D, cnt, ebLog]);
          }
          timeRows.push({ h: +e.hinted, ms: e.decisionMs });
          if (!caps[240]) {
            const v = costs.get(e.id) || [0, 0, 0, 0];
            v[0]++;
            v[1] += clamp(e.decisionMs, 500, 30000);
            v[2] += Math.log(observed);
            v[3] += Number(e.hinted);
            costs.set(e.id, v);
          }
        }

        if (old && at > old.at) {
          const dt = (at - old.at) / day;
          const y = +(e.g > 1);
          const pDef = envs.power(dt, old.S);
          const eDef = envs.exp(dt, old.S);
          const prevIvl = old.prev_ivl || 0;
          if (!caps[240]) {
            userPreEvents.push([unit, dt, old.ok, old.bad, y, old.S, old.D, prevIvl]);
          } else if (at >= caps[240].start && at < caps[240].start + 7 * day && caps[240].start + 7 * day <= lastObserved + day) {
            const sec = datasetName === 'app' && timed(e) ? clamp(e.decisionMs, 500, 30000) / 1000 : null;
            userValEvents.push([unit, dt, old.ok, old.bad, y, old.S, old.D, prevIvl, pDef, eDef, gain7(old.S, old.D, dt), sec]);
          }
        }

        const q = nextState(old, at, e.g, id);
        q.ok = (old?.ok ?? 0) + Number(e.g > 1);
        q.bad = (old?.bad ?? 0) + Number(e.g === 1);
        q.hinted = e.hinted ?? null;
        cards.set(e.id, q);
        if (!caps[240]) {
          preTot++;
          if (e.g > 1) preOk++;
        }
      }

      if (seen.size) aDays++;
      gc = Math.max(gc, cards.size);

      const captureDeck = (thresh, saveTiming) => {
        const seed = hash(user);
        const ordered = [...cards.entries()].sort(([, a], [, b]) => draw(a.id ^ seed) - draw(b.id ^ seed) || a.id - b.id);
        const choice = ordered.slice(0, thresh);
        assert.equal(choice.length, thresh);
        const start = at + day;
        const mapCard = ([cid, a]) => ({
          S: a.S, D: a.D, at: a.at, interval: a.interval, prev_ivl: a.prev_ivl,
          due: a.due, first: a.first, id: a.id, ok: a.ok, bad: a.bad,
          timing: saveTiming ? (costs.get(cid) || null) : null,
        });
        const c = {
          unit,
          seed,
          start,
          aDaysAtCut: aDays,
          totalPoolAtCut: cards.size,
          preAccAtCut: preTot ? preOk / preTot : null,
          cards: choice.map(mapCard),
        };
        if (thresh === 240) {
          // Also store full uncapped card pool for P1-5 controlled fixed-cohort experiment!
          c.fullCards = ordered.map(mapCard);
        }
        if (saveTiming) {
          c.costDraw = timeRows.map(x => clamp(x.ms, 500, 30000));
          const bases = timeRows.map(v => clamp(v.ms, 500, 30000)).sort((a, b) => a - b);
          c.timing = { n: bases.length, median: bases.length ? bases[Math.floor(bases.length / 2)] : null, h: mean(timeRows.map(v => v.h)) };
          if (thresh === 240) preTime.push(...bases);
        }
        const dueDay1 = c.cards.filter(x => x.due <= start).length;
        const meanS = mean(c.cards.map(x => x.S));
        const meanDueS = mean(c.cards.filter(x => x.due <= start).map(x => x.S));
        const meanOverdue = mean(c.cards.filter(x => x.due <= start).map(x => (start - x.due) / day));
        cutoffStats[thresh].push({
          unit, aDays, totalPool: cards.size, dueDay1, meanS, meanDueS, meanOverdue, preAcc: c.preAccAtCut,
        });
        return c;
      };

      for (const th of [100, 200, 240]) {
        if (!caps[th] && aDays >= 7 && cards.size >= th) {
          caps[th] = captureDeck(th, datasetName === 'app' && th === 240);
        }
      }
    }

    coverage.d7 += +(aDays >= 7);
    coverage.d7w100 += +(caps[100] !== null);
    coverage.d7w200 += +(caps[200] !== null);
    coverage.d7w240 += +(caps[240] !== null);

    for (const th of [100, 200, 240]) {
      if (caps[th]) decks[th].push(caps[th]);
    }
    if (caps[240]) {
      for (const row of userPreEvents) trainEvents.push(row);
      if (userValEvents.length > 0) {
        coverage.valUsers++;
        coverage.valEvents += userValEvents.length;
        for (const row of userValEvents) valEvents.push(row);
      }
      if (datasetName === 'app' && caps[240].timing.n >= 10) {
        coverage.timedSimUsers++;
        latencyUsers.push({
          unit,
          train: trainTiming,
          test: testTiming,
        });
        if (testTiming.length > 0) {
          coverage.timedValUsers++;
          coverage.timedValEvents += testTiming.length;
        }
      }
    }
    unit++;
  }

  // Finalize static costs for App 240 cohort
  if (datasetName === 'app') {
    const cGlobal = preTime.length ? preTime.sort((a, b) => a - b)[Math.floor(preTime.length / 2)] : null;
    for (const c of decks[240]) {
      if (!c.timing) continue;
      c.costDefault = clamp(c.timing.median ?? cGlobal, 500, 30000) / 1000;
      const attachCosts = arr => {
        for (const s of arr) {
          const [n, totMs, totLogSec, used] = s.timing ?? [0, 0, 0, 0];
          s.cost = clamp((totMs + 3 * c.costDefault * 1000) / (n + 3), 500, 30000) / 1000;
          s.costLog = clamp(Math.exp((totLogSec + 3 * Math.log(c.costDefault)) / (n + 3)), 0.5, 30);
          s.hint = (used + 3 * (c.timing.h ?? 0)) / (n + 3);
          s.hasHist = n > 0 ? 1 : 0;
          delete s.timing;
        }
      };
      attachCosts(c.cards);
      attachCosts(c.fullCards);
    }
  }

  return { decks, cutoffStats, trainEvents, valEvents, latencyUsers, coverage };
}

(async () => {
  console.log('Loading MaiMemo raw TSV...');
  await readMai();
  console.log(`MaiMemo scanned=${maiScanned}, valid=${maiValid}, uniqueUsers=${publicEvents.size}`);

  const appLastObs = Math.floor((Date.parse(snap.capturedAt) + CN) / day) * day - day;
  const appRes = buildDataset(local, 'app', appLastObs);
  const maiRes = buildDataset(publicEvents, 'mai', latestMai);

  const funnel = {
    fsrsDefaultWeights: f.parameters.w,
    app: {
      snapshotCapturedAt: snap.capturedAt,
      totalAccountsInSnapshot: snap.users ?? 217,
      accountsWithRawAnswers: accountsWithRawAnswers.size,
      accountsWithValidNormalizedAnswers: local.size,
      ratingBreakdown,
      tasks: appDeferStats,
      coverage: appRes.coverage,
    },
    mai: {
      scannedRows: maiScanned,
      validRows: maiValid,
      firstDateUTC: new Date(firstMai).toISOString().slice(0, 10),
      lastDateUTC: new Date(latestMai).toISOString().slice(0, 10),
      coverage: maiRes.coverage,
    },
  };

  fs.writeFileSync(path.join(OUT_DIR, 'funnel.json'), JSON.stringify(funnel, null, 2));
  fs.writeFileSync(path.join(OUT_DIR, 'app_data.json'), JSON.stringify({
    decks100: appRes.decks[100],
    decks200: appRes.decks[200],
    decks240: appRes.decks[240],
    cutoffStats: appRes.cutoffStats,
    trainEvents: appRes.trainEvents,
    valEvents: appRes.valEvents,
    latencyUsers: appRes.latencyUsers,
  }));
  fs.writeFileSync(path.join(OUT_DIR, 'mai_data.json'), JSON.stringify({
    decks100: maiRes.decks[100],
    decks200: maiRes.decks[200],
    decks240: maiRes.decks[240],
    cutoffStats: maiRes.cutoffStats,
    trainEvents: maiRes.trainEvents,
    valEvents: maiRes.valEvents,
  }));

  console.log('FUNNEL SUMMARY:');
  console.log(JSON.stringify(funnel, null, 2));
  console.log('Stage 1A complete!');
})().catch(e => { console.error(e); process.exitCode = 1; });

