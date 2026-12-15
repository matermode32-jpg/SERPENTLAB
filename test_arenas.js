'use strict';
/* Phase 5 arena tests — validation, obstacle engine semantics,
 * determinism, open-field parity, training isolation. Run: node test_arenas.js */
const assert = require('node:assert');
const S = require('./snake.js');
const Brain = require('./brain.js');
const Training = require('./training.js');
const Arenas = require('./arenas.js');

let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log('PASS - ' + name); }
  catch (e) { failed++; console.log('FAIL - ' + name + ': ' + e.message); }
}
function mulberry32(seed) { return Arenas.mulberry32(seed); }

(async function main() {
  await Brain.init(Brain.DEFAULT_SEED);
  const model = Brain.createModel(Brain.DEFAULT_SEED);

  test('A1 all 10 arenas pass map validation (connected free space)', () => {
    assert.strictEqual(Arenas.ARENAS.length, 10);
    for (const arena of Arenas.ARENAS) {
      const v = Arenas.validateArena(arena);
      assert.ok(v.valid, `arena ${arena.id} invalid: ${v.errors.join('; ')}`);
      assert.strictEqual(v.reachableCount, v.freeCount, `arena ${arena.id} disconnected free space`);
      assert.strictEqual(v.dimensions.width, 20);
      assert.strictEqual(v.dimensions.height, 20);
    }
  });

  test('A2 obstacle counts (open field empty, others non-empty, interior only)', () => {
    Arenas.ARENAS.forEach((arena, i) => {
      const obs = Arenas.buildObstacles(arena);
      if (i === 0) assert.strictEqual(obs.size, 0, 'arena 01 open field');
      else assert.ok(obs.size > 0, `arena ${arena.id} has obstacles`);
      obs.forEach(k => {
        const [x, y] = k.split(',').map(Number);
        assert.ok(S.isInterior(x, y), `obstacle ${k} outside interior`);
      });
      console.log(`     arena ${arena.id} ${arena.name}: ${obs.size} obstacle cells`);
    });
  });

  test('A3 obstacle collision death reason + wall/self preserved', () => {
    // Obstacle: arena 02 vertical barrier at x=12; head (11,10) facing right.
    let g = Arenas.createArenaGame(1, mulberry32(1));
    Object.assign(g, {
      snake: [{ x: 11, y: 10 }, { x: 10, y: 10 }, { x: 9, y: 10 }],
      direction: { x: 1, y: 0 }, apple: { x: 3, y: 3 }, pending: [], state: 'playing'
    });
    let ev = S.step(g);
    assert.ok(ev.died && ev.reason === 'obstacle', `expected obstacle death, got ${JSON.stringify(ev)}`);
    // Wall (arena 01): head (18,10) facing right.
    g = Arenas.createArenaGame(0, mulberry32(2));
    Object.assign(g, {
      snake: [{ x: 18, y: 10 }, { x: 17, y: 10 }, { x: 16, y: 10 }],
      direction: { x: 1, y: 0 }, apple: { x: 3, y: 3 }, pending: [], state: 'playing'
    });
    ev = S.step(g);
    assert.ok(ev.died && ev.reason === 'wall', `expected wall death, got ${JSON.stringify(ev)}`);
    // Self (arena 01 square loop into non-tail body).
    g = Arenas.createArenaGame(0, mulberry32(3));
    Object.assign(g, {
      snake: [{ x: 5, y: 5 }, { x: 5, y: 6 }, { x: 6, y: 6 }, { x: 6, y: 5 }, { x: 6, y: 4 }],
      direction: { x: 1, y: 0 }, apple: { x: 15, y: 15 }, pending: [], state: 'playing'
    });
    ev = S.step(g);
    assert.ok(ev.died && ev.reason === 'self', `expected self death, got ${JSON.stringify(ev)}`);
  });

  test('A4 apples never spawn on obstacles/snake/border', () => {
    for (let ai = 0; ai < 10; ai++) {
      for (let s = 0; s < 20; s++) {
        const g = Arenas.createArenaGame(ai, mulberry32(6000 + ai * 100 + s));
        assert.ok(g.apple && S.isInterior(g.apple.x, g.apple.y), `arena ${ai} apple interior`);
        assert.ok(!S.isObstacle(g, g.apple.x, g.apple.y), `arena ${ai} apple on obstacle`);
        assert.ok(!g.snake.some(p => p.x === g.apple.x && p.y === g.apple.y), `arena ${ai} apple on snake`);
      }
    }
  });

  test('A5 arena evaluation is deterministic per seed list', () => {
    const r1 = Arenas.evaluateArena(model, 3, 8);
    const r2 = Arenas.evaluateArena(model, 3, 8);
    assert.deepStrictEqual(r1, r2);
    assert.deepStrictEqual(Arenas.arenaSeeds(0)[0], 41000);
    assert.deepStrictEqual(Arenas.arenaSeeds(9)[99], 41000 + 9000 + 99);
  });

  test('A6 open-field parity with Phase 4.1 evaluateModel (same seeds)', () => {
    const arenaRes = Arenas.evaluateArena(model, 0, 25);
    const evalRes = Training.evaluateModel(model, Arenas.arenaSeeds(0)[0], 25);
    assert.strictEqual(arenaRes.successes, evalRes.successes);
    assert.strictEqual(arenaRes.avgApples, evalRes.avgApples);
    assert.strictEqual(arenaRes.avgSteps, evalRes.avgSteps);
    assert.strictEqual(arenaRes.terminations.wall, evalRes.terminations.wall);
    assert.strictEqual(arenaRes.terminations.self, evalRes.terminations.self);
    assert.strictEqual(arenaRes.terminations.success, evalRes.terminations.success);
    assert.strictEqual(arenaRes.terminations.timeout, evalRes.terminations.timeout);
    assert.strictEqual(arenaRes.terminations.obstacle, 0);
  });

  test('A7 arena evaluation never touches training state or weights', () => {
    const tr = Training.createTrainer(Brain.DEFAULT_SEED);
    const snap = () => ({
      eps: tr.dqn.episodes.length, epsilon: tr.dqn.epsilon,
      updates: tr.dqn.gradientUpdates, buffer: tr.dqn.buffer.size,
      wsum: Brain.getWeightsData(tr.dqn.online).w1.reduce((s, v) => s + v, 0)
    });
    const before = snap();
    Arenas.evaluateArena(model, 4, 5);
    Arenas.evaluateArena(model, 9, 5);
    assert.deepStrictEqual(snap(), before);
  });

  test('A8 arena constants match the centralized training config', () => {
    assert.strictEqual(Arenas.SUCCESS_APPLES, Training.CONFIG.successApples);
    assert.strictEqual(Arenas.MAX_STEPS, Training.CONFIG.maxSteps);
    assert.deepStrictEqual(Arenas.REWARDS, Training.CONFIG.rewards);
  });

  test('A9 metrics shape: terminations sum to episodes, rates consistent', () => {
    const r = Arenas.evaluateArena(model, 7, 20);
    const tsum = Object.values(r.terminations).reduce((s, v) => s + v, 0);
    assert.strictEqual(tsum, 20);
    assert.strictEqual(r.successRate, (r.successes / 20) * 100);
    assert.strictEqual(r.failureRate, ((20 - r.successes) / 20) * 100);
    assert.ok(Number.isFinite(r.avgApples) && Number.isFinite(r.medianSteps));
    assert.strictEqual(r.terminations.success, r.successes);
  });

  console.log(`\n${passed} passed, ${failed} failed.`);
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error('FATAL', e); process.exit(1); });
