'use strict';
/* Phase 3 brain tests — inference only, no training anywhere.
 * Run: node test_brain.js */
const assert = require('node:assert');
const tf = require('@tensorflow/tfjs');
const S = require('./snake.js');
const Obs = require('./observation.js');
const Brain = require('./brain.js');

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const VALID = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1]; // matches Phase 2 spec example
let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log('PASS - ' + name); }
  catch (e) { failed++; console.log('FAIL - ' + name + ': ' + e.message); }
}

(async function main() {
  const model = await Brain.init(Brain.DEFAULT_SEED);
  assert.strictEqual(tf.getBackend(), 'cpu');

  // T1 Architecture 11 -> 64 -> 32 -> 3
  test('T1 architecture 11/64/32/3 with dense weights', () => {
    assert.strictEqual(model.layers.length, 3);
    assert.deepStrictEqual(model.layers.map(l => l.units), [64, 32, 3]);
    assert.deepStrictEqual(model.layers[0].getWeights()[0].shape, [11, 64]);
    assert.deepStrictEqual(model.layers[1].getWeights()[0].shape, [64, 32]);
    assert.deepStrictEqual(model.layers[2].getWeights()[0].shape, [32, 3]);
    assert.strictEqual(model.layers[0].getWeights()[1].shape[0], 64, 'biases present');
    assert.strictEqual(model.layers[2].getWeights()[1].shape[0], 3, 'biases present');
  });

  // T2 Valid input succeeds
  test('T2 valid 11-value observation infers successfully', () => {
    const r = Brain.predictWith(model, VALID);
    assert.strictEqual(r.scores.length, 3);
    assert.ok([0, 1, 2].includes(r.action));
  });

  // T3 Invalid length rejected clearly
  test('T3 input of length 10 rejected with clear error', () => {
    assert.throws(() => Brain.predictWith(model, VALID.slice(0, 10)), /expected 11 values, got 10/);
    assert.throws(() => Brain.validateVector(VALID.concat([0])), /expected 11 values, got 12/);
    assert.throws(() => Brain.validateVector(null), /expected an array of 11/);
  });

  // T4 NaN / Infinity (and non-binary) rejected
  test('T4 NaN and Infinity inputs rejected', () => {
    const withNaN = VALID.slice(); withNaN[5] = NaN;
    assert.throws(() => Brain.predictWith(model, withNaN), /not a finite number/);
    const withInf = VALID.slice(); withInf[0] = Infinity;
    assert.throws(() => Brain.predictWith(model, withInf), /not a finite number/);
    const withFrac = VALID.slice(); withFrac[3] = 0.5;
    assert.throws(() => Brain.validateVector(withFrac), /must be 0 or 1/);
  });

  // T5 Output dimension exactly 3
  test('T5 output is exactly three scores', () => {
    const r = Brain.predictDetailed(model, VALID);
    assert.strictEqual(r.scores.length, 3);
    assert.strictEqual(r.h1.length, 64);
    assert.strictEqual(r.h2.length, 32);
  });

  // T6 Outputs finite
  test('T6 all outputs finite', () => {
    for (const v of [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], VALID, [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1]]) {
      const r = Brain.predictWith(model, v);
      r.scores.forEach(s => assert.ok(Number.isFinite(s), 'finite score'));
      assert.ok([0, 1, 2].includes(r.action));
    }
  });

  // T7–T10 Action mapping for every heading × every action (spec table)
  const EXPECTED = {
    '0,-1': [{ x: 0, y: -1 }, { x: -1, y: 0 }, { x: 1, y: 0 }],   // up:    S=up    L=left  R=right
    '1,0': [{ x: 1, y: 0 }, { x: 0, y: -1 }, { x: 0, y: 1 }],    // right: S=right L=up    R=down
    '0,1': [{ x: 0, y: 1 }, { x: 1, y: 0 }, { x: -1, y: 0 }],    // down:  S=down  L=right R=left
    '-1,0': [{ x: -1, y: 0 }, { x: 0, y: 1 }, { x: 0, y: -1 }]   // left:  S=left  L=down  R=up
  };
  const HEADING_NAMES = { '0,-1': 'UP', '1,0': 'RIGHT', '0,1': 'DOWN', '-1,0': 'LEFT' };
  for (const key of Object.keys(EXPECTED)) {
    const [hx, hy] = key.split(',').map(Number);
    test(`T${7 + Object.keys(EXPECTED).indexOf(key)} action mapping facing ${HEADING_NAMES[key]}`, () => {
      for (let a = 0; a < 3; a++) {
        assert.deepStrictEqual(
          Brain.applyAction({ x: hx, y: hy }, a),
          EXPECTED[key][a],
          `action ${Brain.ACTION_NAMES[a]} while facing ${HEADING_NAMES[key]}`);
      }
    });
  }

  // T11 Reverse protection: no action yields the opposite heading
  test('T11 no action can cause a 180-degree turn', () => {
    for (const key of Object.keys(EXPECTED)) {
      const [hx, hy] = key.split(',').map(Number);
      for (let a = 0; a < 3; a++) {
        const d = Brain.applyAction({ x: hx, y: hy }, a);
        assert.ok(!(d.x === -hx && d.y === -hy), `heading ${key} action ${a} reversed!`);
        // And the engine queue can never be given the opposite via mapping:
        const g = S.createGame(mulberry32(1));
        g.direction = { x: hx, y: hy };
        if (!(d.x === hx && d.y === hy)) {
          assert.strictEqual(S.queueDirection(g, d.x, d.y), true, 'mapped turn is queueable');
        }
      }
    }
  });

  // T12 Persistence: inference never modifies weights; seeding reproducible
  test('T12 repeated inference leaves weights untouched; same seed = same scores', () => {
    const snapshot = () => model.layers.flatMap(l => l.getWeights().map(w => Array.from(w.dataSync())));
    const before = snapshot();
    const g = S.createGame(mulberry32(9));
    S.start(g);
    for (let i = 0; i < 25; i++) Brain.predictWith(model, VALID);
    for (let i = 0; i < 10; i++) Brain.decide(g, model);
    assert.deepStrictEqual(snapshot(), before, 'weights unchanged after inference');
    const mA = Brain.createModel(42), mB = Brain.createModel(42);
    assert.deepStrictEqual(Brain.predictWith(mA, VALID).scores, Brain.predictWith(mB, VALID).scores,
      'same seed reproduces identical outputs');
    Brain.disposeModel(mA); Brain.disposeModel(mB);
  });

  // T13 Lifecycle: singleton created once; temporary tensors disposed
  test('T13 model created once; no tensor leak over 50 inferences', () => {
    assert.strictEqual(Brain.getModel(), model, 'same singleton instance reused');
    Brain.predictWith(model, VALID); Brain.predictDetailed(model, VALID); // warm-up
    const baseline = tf.memory().numTensors;
    for (let i = 0; i < 50; i++) Brain.predictWith(model, VALID);
    for (let i = 0; i < 10; i++) Brain.predictDetailed(model, VALID);
    assert.strictEqual(tf.memory().numTensors, baseline,
      `tensors ${baseline} -> ${tf.memory().numTensors}`);
  });

  // T14 Keyboard pipeline (logic path the keyboard handler drives)
  test('T14 keyboard pipeline still moves the snake via queue+step', () => {
    const g = S.createGame(mulberry32(14));
    S.start(g);
    assert.strictEqual(S.queueDirection(g, 0, -1), true); // "ArrowUp"
    const ev = S.step(g);
    assert.ok(ev.moved);
    assert.deepStrictEqual(g.snake[0], { x: 10, y: 9 });
    assert.strictEqual(S.queueDirection(g, -1, 0), true); // "ArrowLeft" next tick
    S.step(g);
    assert.deepStrictEqual(g.snake[0], { x: 9, y: 9 });
    assert.strictEqual(g.state, 'playing');
  });

  // T15 AI preview loop: real observations -> decide -> engine move, once per tick
  test('T15 AI preview loop moves snake through engine for many ticks', () => {
    const g = S.createGame(mulberry32(15));
    S.start(g);
    let moves = 0;
    while (g.state === 'playing' && moves < 60) {
      const headBefore = { ...g.snake[0] };
      const headingBefore = { ...g.direction };
      const decision = Brain.decide(g, model); // one decision for this tick
      assert.strictEqual(decision.scores.length, 3);
      decision.scores.forEach(s => assert.ok(Number.isFinite(s)));
      assert.ok(Brain.ACTION_NAMES.includes(decision.actionName));
      assert.ok(!(decision.direction.x === -headingBefore.x && decision.direction.y === -headingBefore.y),
        'decision never reverses');
      S.queueDirection(g, decision.direction.x, decision.direction.y);
      const ev = S.step(g);
      if (ev.moved) {
        moves++;
        const dh = Math.abs(g.snake[0].x - headBefore.x) + Math.abs(g.snake[0].y - headBefore.y);
        assert.strictEqual(dh, 1, 'exactly one cell per tick');
        assert.deepStrictEqual(g.direction, decision.direction, 'applied heading matches decision');
      }
    }
    assert.ok(moves >= 5, `AI preview moved for ${moves} ticks before any death`);
  });

  // T16 Pause / restart in both modes (logic level; browser-verified too)
  test('T16 pause blocks steps and restart resets — keyboard and AI modes', () => {
    // Keyboard mode
    const g = S.createGame(mulberry32(16));
    S.start(g); S.step(g);
    S.togglePause(g);
    assert.strictEqual(S.step(g).moved, false, 'paused: no keyboard-mode movement');
    S.togglePause(g);
    assert.strictEqual(S.step(g).moved, true, 'resumed: movement returns');
    // AI mode
    const g2 = S.createGame(mulberry32(17));
    S.start(g2);
    let d = Brain.decide(g2, model);
    S.queueDirection(g2, d.direction.x, d.direction.y);
    assert.ok(S.step(g2).moved, 'AI tick moves');
    S.togglePause(g2);
    const headPaused = { ...g2.snake[0] };
    assert.strictEqual(S.step(g2).moved, false, 'paused: AI tick blocked by engine state');
    assert.deepStrictEqual(g2.snake[0], headPaused);
    S.togglePause(g2);
    d = Brain.decide(g2, model);
    S.queueDirection(g2, d.direction.x, d.direction.y);
    assert.ok(S.step(g2).moved, 'AI resumes after pause');
    // Restart (both modes share reset = fresh createGame)
    const g3 = S.createGame(mulberry32(18));
    assert.strictEqual(g3.state, 'ready');
    assert.strictEqual(g3.snake.length, 3);
    S.start(g3);
    d = Brain.decide(g3, model);
    S.queueDirection(g3, d.direction.x, d.direction.y);
    assert.ok(S.step(g3).moved, 'AI moves after restart');
  });

  // T17 Observation integration: decide() consumes real Phase 2 observations
  test('T17 decide() uses the actual Phase 2 observation vector', () => {
    const g = S.createGame(mulberry32(19));
    g.snake = [{ x: 10, y: 10 }, { x: 10, y: 11 }, { x: 9, y: 11 }, { x: 9, y: 10 }];
    g.direction = { x: 0, y: -1 };
    g.apple = { x: 15, y: 5 };
    const obs = Obs.getObservation(g);
    const direct = Brain.predictWith(model, obs.vector);
    const viaDecide = Brain.decide(g, model);
    assert.deepStrictEqual(viaDecide.observation, obs, 'decide embeds the Phase 2 observation');
    assert.deepStrictEqual(viaDecide.scores, direct.scores, 'scores identical to direct predict on that vector');
    assert.strictEqual(viaDecide.action, direct.action);
    assert.deepStrictEqual(viaDecide.direction, Brain.applyAction(g.direction, direct.action));
  });

  // T18 Weights export matches the actual model (canvas reads these)
  test('T18 getWeightsData returns all 2848 actual connection weights', () => {
    const wd = Brain.getWeightsData(model);
    assert.strictEqual(wd.w1.length, 704, 'input->h1 = 11*64');
    assert.strictEqual(wd.w2.length, 2048, 'h1->h2 = 64*32');
    assert.strictEqual(wd.w3.length, 96, 'h2->output = 32*3');
    assert.strictEqual(wd.w1.length + wd.w2.length + wd.w3.length, 2848);
    const k1 = model.layers[0].getWeights()[0];
    assert.strictEqual(wd.w1[0], k1.dataSync()[0], 'w1[0] matches layer weight');
    assert.strictEqual(wd.w2[100], model.layers[1].getWeights()[0].dataSync()[100]);
    assert.strictEqual(wd.w3[95], model.layers[2].getWeights()[0].dataSync()[95]);
    [...wd.w1, ...wd.w2, ...wd.w3].forEach(v => assert.ok(Number.isFinite(v)));
  });

  // T19 Episode rates: benchmark >=5 apples, latest-50 window, honest math
  test('T19 computeEpisodeRates: benchmark, window, edge cases', () => {
    assert.strictEqual(Brain.episodeSuccess(5), true);
    assert.strictEqual(Brain.episodeSuccess(4), false);
    const empty = Brain.computeEpisodeRates([]);
    assert.strictEqual(empty.count, 0);
    assert.strictEqual(empty.successRates.length, 0);
    const r = Brain.computeEpisodeRates([5, 0, 10, 2]);
    assert.deepStrictEqual(r.successRates, [100, 50, (2 / 3) * 100, 50]);
    assert.deepStrictEqual(r.failureRates, [0, 50, (1 / 3) * 100, 50]);
    assert.strictEqual(r.successes, 2);
    const many = [...Array(10).fill(9), ...Array(50).fill(0)]; // 60 episodes
    const rw = Brain.computeEpisodeRates(many.map(a => ({ apples: a })));
    assert.strictEqual(rw.count, 60);
    assert.strictEqual(rw.windowCount, 50, 'window capped at latest 50');
    assert.strictEqual(rw.startIndex, 10);
    assert.strictEqual(rw.successRates[49], 0, 'last 50 all failures -> 0% success');
    assert.strictEqual(rw.failureRates[49], 100);
  });

  // T20 getWeightsData does not disturb inference
  test('T20 weights export leaves subsequent inference identical', () => {
    const before = Brain.predictWith(model, VALID).scores;
    Brain.getWeightsData(model);
    assert.deepStrictEqual(Brain.predictWith(model, VALID).scores, before);
  });

  /* ---- Phase 4 DQN tests (async) ---- */
  const asyncTests = [];
  function atest(name, fn) { asyncTests.push([name, fn]); }
  function fillBuffer(dqn, n, seed) {
    const rng = mulberry32(seed);
    const rv = () => Array.from({ length: 11 }, () => (rng() < 0.5 ? 0 : 1));
    for (let i = 0; i < n; i++) {
      dqn.buffer.push({
        state: rv(), action: Math.floor(rng() * 3),
        reward: rng() < 0.1 ? 10 : -0.01, nextState: rv(), done: rng() < 0.05
      });
    }
  }

  atest('T21 DQN target: terminal = reward, non-terminal = r + gamma*maxQ(target)', () => {
    const Training = require('./training.js');
    assert.strictEqual(Training.computeTargetQ(-10, true, [5, 9, 2], 0.95), -10);
    assert.strictEqual(Training.computeTargetQ(30, true, null, 0.95), 30);
    const v = Training.computeTargetQ(10, false, [1, 4, 2], 0.95);
    assert.ok(Math.abs(v - (10 + 0.95 * 4)) < 1e-12, 'got ' + v);
    assert.strictEqual(Training.CONFIG.gamma, 0.95);
    assert.strictEqual(Training.CONFIG.batchSize, 64);
  });

  atest('T22 online weights actually change after gradient updates (spec 15)', async () => {
    const Training = require('./training.js');
    const dqn = Training.createDQN(31337);
    fillBuffer(dqn, 600, 5);
    const before = Brain.getWeightsData(dqn.online).w1.slice(0, 8);
    const r = await Training.trainStep(dqn);
    assert.ok(r.trained);
    assert.ok(Number.isFinite(dqn.lastLoss), 'finite loss recorded');
    await Training.trainStep(dqn);
    const after = Brain.getWeightsData(dqn.online).w1.slice(0, 8);
    assert.ok(before.some((v, i) => v !== after[i]), 'at least one weight changed');
    assert.ok(dqn.gradientUpdates >= 2);
  });

  atest('T23 target frozen between syncs, synced at 500th update (spec 16/17)', async () => {
    const Training = require('./training.js');
    const dqn = Training.createDQN(4242);
    fillBuffer(dqn, 600, 6);
    const targetBefore = Brain.getWeightsData(dqn.target).w1.slice();
    await Training.trainStep(dqn);
    await Training.trainStep(dqn);
    assert.deepStrictEqual(Brain.getWeightsData(dqn.target).w1, targetBefore, 'target unchanged before sync');
    dqn.gradientUpdates = 499;
    const syncsBefore = dqn.syncCount;
    await Training.trainStep(dqn);
    assert.strictEqual(dqn.gradientUpdates, 500);
    assert.strictEqual(dqn.syncCount, syncsBefore + 1);
    assert.deepStrictEqual(Brain.getWeightsData(dqn.target).w1, Brain.getWeightsData(dqn.online).w1,
      'target == online after 500th update');
  });

  atest('T24 no gradient updates before 500-experience warmup (spec 7)', async () => {
    const Training = require('./training.js');
    const dqn = Training.createDQN(5150);
    fillBuffer(dqn, 499, 7);
    const wBefore = Brain.getWeightsData(dqn.online).w1.slice(0, 4);
    const r1 = await Training.trainStep(dqn);
    assert.strictEqual(r1.trained, false);
    assert.strictEqual(dqn.gradientUpdates, 0);
    assert.deepStrictEqual(Brain.getWeightsData(dqn.online).w1.slice(0, 4), wBefore);
    fillBuffer(dqn, 1, 8);
    const r2 = await Training.trainStep(dqn);
    assert.strictEqual(r2.trained, true);
    assert.strictEqual(dqn.gradientUpdates, 1);
  });

  // Force exploration to always pick STRAIGHT (used by controlled tests):
  // pickAction draws rng() for the explore check, then rng() for the action.
  function forceStraight(tr) {
    let i = 0;
    tr.dqn.rng = () => (i++ % 2 === 0 ? 0.5 : 0.0); // explore-check passes, action draw = 0 -> STRAIGHT
    tr.dqn.epsilon = 1.0;
  }

  atest('T25 rewards: apple +10, fifth +30 & success end, death -10 (spec 18/19/20)', () => {
    const Training = require('./training.js');
    const tr = Training.createTrainer(6001);
    forceStraight(tr);
    tr.startEpisode(mulberry32(1));
    Object.assign(tr.game, {
      snake: [{ x: 5, y: 10 }, { x: 4, y: 10 }, { x: 3, y: 10 }],
      direction: { x: 1, y: 0 }, apple: { x: 6, y: 10 }, score: 0, pending: []
    });
    let res = tr.stepOnce(); // eat 1st apple
    assert.strictEqual(tr.dqn.buffer.last().reward, 10);
    assert.strictEqual(res.done, false);
    tr.game.score = 4; tr.game.apple = { x: tr.game.snake[0].x + 1, y: tr.game.snake[0].y };
    res = tr.stepOnce(); // eat 5th apple -> +30, episode success
    assert.strictEqual(tr.dqn.buffer.last().reward, 30);
    assert.strictEqual(res.done, true);
    assert.strictEqual(res.reason, 'success');
    assert.deepStrictEqual(
      tr.dqn.episodes[tr.dqn.episodes.length - 1],
      { apples: 5, steps: res.episode.steps, reward: res.episode.reward, success: true, reason: 'success' });
    // Death episode
    tr.startEpisode(mulberry32(2));
    Object.assign(tr.game, {
      snake: [{ x: 18, y: 10 }, { x: 17, y: 10 }, { x: 16, y: 10 }],
      direction: { x: 1, y: 0 }, apple: { x: 5, y: 5 }, score: 2, pending: []
    });
    res = tr.stepOnce(); // into right wall
    assert.strictEqual(res.done, true);
    assert.strictEqual(res.reason, 'death');
    assert.strictEqual(tr.dqn.buffer.last().reward, -10);
    assert.strictEqual(res.episode.success, false);
    assert.strictEqual(res.episode.apples, 2);
  });

  atest('T26 timeout recorded separately, unsuccessful (spec 21)', () => {
    const Training = require('./training.js');
    const tr = Training.createTrainer(6002);
    forceStraight(tr);
    tr.dqn.config.maxSteps = 3;
    tr.startEpisode(mulberry32(3));
    Object.assign(tr.game, {
      snake: [{ x: 10, y: 10 }, { x: 9, y: 10 }, { x: 8, y: 10 }],
      direction: { x: 1, y: 0 }, apple: { x: 1, y: 1 }, score: 0, pending: []
    });
    let res;
    for (let i = 0; i < 3; i++) res = tr.stepOnce();
    assert.strictEqual(res.done, true);
    assert.strictEqual(res.reason, 'timeout');
    assert.strictEqual(res.episode.success, false);
    assert.strictEqual(res.episode.steps, 3);
    assert.strictEqual(tr.dqn.buffer.last().done, true, 'timeout transition is terminal');
  });

  atest('T27 episode records feed the graph rates (spec 22)', () => {
    const Training = require('./training.js');
    const tr = Training.createTrainer(6003);
    forceStraight(tr);
    // one death
    tr.startEpisode(mulberry32(4));
    Object.assign(tr.game, {
      snake: [{ x: 18, y: 5 }, { x: 17, y: 5 }, { x: 16, y: 5 }],
      direction: { x: 1, y: 0 }, apple: { x: 5, y: 5 }, score: 0, pending: []
    });
    tr.stepOnce();
    // one success at 5 apples
    tr.startEpisode(mulberry32(5));
    Object.assign(tr.game, {
      snake: [{ x: 5, y: 5 }, { x: 4, y: 5 }, { x: 3, y: 5 }],
      direction: { x: 1, y: 0 }, apple: { x: 6, y: 5 }, score: 4, pending: []
    });
    tr.stepOnce();
    assert.strictEqual(tr.dqn.episodes.length, 2);
    const rates = Brain.computeEpisodeRates(tr.dqn.episodes);
    assert.strictEqual(rates.count, 2);
    assert.strictEqual(rates.successRates[rates.successRates.length - 1], 50);
    assert.strictEqual(rates.failureRates[rates.failureRates.length - 1], 50);
  });

  atest('T28 inference-only preview does not change training statistics (spec 23)', () => {
    const Training = require('./training.js');
    const tr = Training.createTrainer(6004);
    const snap = () => ({
      eps: tr.dqn.episodes.length, epsVal: tr.dqn.epsilon,
      updates: tr.dqn.gradientUpdates, buffer: tr.dqn.buffer.size
    });
    const before = snap();
    const g = S.createGame(mulberry32(6));
    S.start(g);
    for (let i = 0; i < 5; i++) Brain.decide(g); // preview path (singleton = online)
    assert.deepStrictEqual(snap(), before);
  });

  atest('T29 checkpoint serialize/apply preserves weights + metadata (spec 24)', () => {
    const Training = require('./training.js');
    const tr = Training.createTrainer(7001);
    tr.dqn.epsilon = 0.42;
    tr.dqn.gradientUpdates = 7;
    tr.dqn.episodes = [{ apples: 6, steps: 120, reward: 59.4, success: true, reason: 'success' }];
    tr.dqn.bestScore = 6;
    const data = JSON.parse(JSON.stringify(Training.serialize(tr.dqn)));
    // Perturb the live model, then restore from the checkpoint payload.
    const perturbed = JSON.parse(JSON.stringify(data));
    perturbed.online.w1[0] += 0.5;
    perturbed.epsilon = 0.99;
    Training.applyCheckpoint(tr.dqn, perturbed);
    assert.ok(Math.abs(Brain.getWeightsData(tr.dqn.online).w1[0] - (data.online.w1[0] + 0.5)) < 1e-6);
    assert.strictEqual(tr.dqn.epsilon, 0.99);
    Training.applyCheckpoint(tr.dqn, data);
    assert.strictEqual(Brain.getWeightsData(tr.dqn.online).w1[0], data.online.w1[0]);
    assert.strictEqual(Brain.getWeightsData(tr.dqn.target).w2[123], data.target.w2[123]);
    assert.strictEqual(tr.dqn.epsilon, 0.42);
    assert.strictEqual(tr.dqn.gradientUpdates, 7);
    assert.deepStrictEqual(tr.dqn.episodes, data.episodes);
    assert.strictEqual(tr.dqn.bestScore, 6);
  });

  atest('T30 no tensor leaks across repeated training batches (spec 25)', async () => {
    const Training = require('./training.js');
    const dqn = Training.createDQN(8001);
    fillBuffer(dqn, 600, 11);
    await Training.trainStep(dqn); // warm-up allocations
    const baseline = tf.memory().numTensors;
    for (let i = 0; i < 15; i++) await Training.trainStep(dqn);
    assert.strictEqual(tf.memory().numTensors, baseline,
      `tensors ${baseline} -> ${tf.memory().numTensors}`);
  });

  atest('T31 epsilon schedule + exploration validity (spec 8/9/10/11)', () => {
    const Training = require('./training.js');
    const dqn = Training.createDQN(9001);
    assert.strictEqual(dqn.epsilon, 1.0, 'starts at 1.0');
    Training.decayEpsilon(dqn);
    assert.ok(Math.abs(dqn.epsilon - 0.995) < 1e-12, 'decay 0.995 after 1 episode');
    let prev = dqn.epsilon;
    for (let i = 0; i < 700; i++) {
      Training.decayEpsilon(dqn);
      assert.ok(dqn.epsilon <= prev, 'non-increasing');
      assert.ok(dqn.epsilon >= 0.05, 'never below minimum');
      prev = dqn.epsilon;
    }
    assert.strictEqual(dqn.epsilon, 0.05, 'floored at 0.05');
    // Exploration always yields a valid action; greedy (exploit) matches argmax.
    const vec = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0];
    const savedEps = dqn.epsilon;
    dqn.epsilon = 1.0;
    for (let i = 0; i < 30; i++) {
      const s = Training.selectAction(dqn, vec, false);
      assert.ok([0, 1, 2].includes(s.action));
    }
    dqn.epsilon = 0.0;
    const greedy = Training.selectAction(dqn, vec, true);
    assert.strictEqual(greedy.action, Brain.predictWith(dqn.online, vec).action);
    dqn.epsilon = savedEps;
  });

  for (const [name, fn] of asyncTests) {
    try { await fn(); passed++; console.log('PASS - ' + name); }
    catch (e) { failed++; console.log('FAIL - ' + name + ': ' + e.message); }
  }

  console.log(`\n${passed} passed, ${failed} failed.`);
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error('FATAL', e); process.exit(1); });
