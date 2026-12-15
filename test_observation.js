'use strict';
/* Phase 2 observation tests with controlled game states.
 * Run: node test_observation.js (also re-runs Phase 1 rules via test_snake.js) */
const assert = require('node:assert');
const S = require('./snake.js');
const Obs = require('./observation.js');

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log('ok -', name);
}

// Controlled-state factory: fresh engine game with fields overridden.
function controlled(snake, dir, apple) {
  const g = S.createGame(mulberry32(42));
  g.snake = snake.map(p => ({ x: p[0], y: p[1] }));
  g.direction = { x: dir[0], y: dir[1] };
  g.apple = apple ? { x: apple[0], y: apple[1] } : null;
  g.pending = [];
  g.state = 'playing';
  return g;
}
const UP = [0, -1], DOWN = [0, 1], LEFT = [-1, 0], RIGHT = [1, 0];

// TEST 1: facing up, cell above empty -> danger_straight = 0
test('T1: facing up, empty above -> danger_straight = 0', () => {
  const g = controlled([[10, 10], [10, 11], [10, 12]], UP, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.danger_straight, 0);
});

// TEST 2: facing up, cell above is wall -> danger_straight = 1
test('T2: facing up, wall above -> danger_straight = 1', () => {
  const g = controlled([[10, 1], [10, 2], [10, 3]], UP, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.danger_straight, 1);
});

// TEST 3: facing up, left neighbor is body -> danger_left = 1
test('T3: facing up, body on left -> danger_left = 1', () => {
  // Left of up is west (9,10); body segment there (not the tail (9,9)).
  const g = controlled([[10, 10], [10, 11], [9, 11], [9, 10], [9, 9]], UP, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.danger_left, 1);
  assert.strictEqual(o.danger_straight, 0);
});

// TEST 4: facing up, right neighbor is body -> danger_right = 1
test('T4: facing up, body on right -> danger_right = 1', () => {
  // Right of up is east (11,10); body segment there (tail is (11,9)).
  const g = controlled([[10, 10], [10, 11], [11, 11], [11, 10], [11, 9]], UP, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.danger_right, 1);
  assert.strictEqual(o.danger_straight, 0);
});

// TEST 5: facing right -> direction_right one-hot
test('T5: facing right -> direction_right = 1, others 0', () => {
  const g = controlled([[10, 10], [9, 10], [8, 10]], RIGHT, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.direction_right, 1);
  assert.strictEqual(o.direction_up, 0);
  assert.strictEqual(o.direction_down, 0);
  assert.strictEqual(o.direction_left, 0);
});

// TEST 6: facing down -> direction_down one-hot
test('T6: facing down -> direction_down = 1, others 0', () => {
  const g = controlled([[10, 10], [10, 9], [10, 8]], DOWN, [5, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.direction_down, 1);
  assert.strictEqual(o.direction_up, 0);
  assert.strictEqual(o.direction_left, 0);
  assert.strictEqual(o.direction_right, 0);
});

// TEST 7: apple diagonally above-right -> food_up = food_right = 1
test('T7: apple up-right diagonal -> food_up = food_right = 1 only', () => {
  const g = controlled([[10, 10], [9, 10], [8, 10]], RIGHT, [15, 5]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.food_up, 1);
  assert.strictEqual(o.food_right, 1);
  assert.strictEqual(o.food_left, 0);
  assert.strictEqual(o.food_down, 0);
});

// TEST 8: apple directly below -> food_down only
test('T8: apple directly below -> food_down = 1 only', () => {
  const g = controlled([[10, 10], [9, 10], [8, 10]], RIGHT, [10, 15]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.food_down, 1);
  assert.strictEqual(o.food_up, 0);
  assert.strictEqual(o.food_left, 0);
  assert.strictEqual(o.food_right, 0);
});

// TEST 9: approaching a body segment -> danger identified
test('T9: body segment straight ahead -> danger_straight = 1', () => {
  // Facing right; (11,10) is a body segment (tail is (11,9)).
  const g = controlled(
    [[10, 10], [9, 10], [9, 11], [10, 11], [11, 11], [11, 10], [11, 9]], RIGHT, [3, 3]);
  const o = Obs.getObservation(g);
  assert.strictEqual(o.danger_straight, 1);
});

// TEST 10: vacating tail cell is safe (and lethal only when growing)
test('T10: vacating tail -> danger = 0; growing into tail -> danger = 1', () => {
  const loop = [[5, 5], [5, 6], [6, 6], [6, 5]]; // tail (6,5), head facing right
  const g1 = controlled(loop, RIGHT, [15, 15]); // not growing: tail vacates
  assert.strictEqual(Obs.getObservation(g1).danger_straight, 0);
  const g2 = controlled(loop, RIGHT, [6, 5]); // apple on tail cell: growing, tail stays
  assert.strictEqual(Obs.getObservation(g2).danger_straight, 1);
});

// TEST 11: repeated generation is identical and non-mutating
test('T11: multiple observations identical, game state untouched', () => {
  const g = controlled([[10, 10], [10, 11], [9, 11], [9, 10]], UP, [14, 6]);
  const before = JSON.stringify({ snake: g.snake, dir: g.direction, apple: g.apple, pending: g.pending, score: g.score, tick: g.tick, state: g.state });
  const first = Obs.getObservation(g);
  for (let i = 0; i < 5; i++) {
    assert.deepStrictEqual(Obs.getObservation(g), first);
  }
  assert.strictEqual(
    JSON.stringify({ snake: g.snake, dir: g.direction, apple: g.apple, pending: g.pending, score: g.score, tick: g.tick, state: g.state }),
    before, 'getObservation must not mutate the game');
});

// TEST 12: changing the state changes the observation accordingly
test('T12: regenerated observation reflects the new state', () => {
  const g = controlled([[10, 10], [9, 10], [8, 10]], RIGHT, [15, 15]);
  const o1 = Obs.getObservation(g);
  assert.strictEqual(o1.food_right, 1);
  assert.strictEqual(o1.food_down, 1);
  assert.strictEqual(o1.direction_right, 1);
  // Move apple to up-left and turn the snake up:
  g.apple = { x: 4, y: 4 };
  g.direction = { x: 0, y: -1 };
  const o2 = Obs.getObservation(g);
  assert.strictEqual(o2.food_left, 1);
  assert.strictEqual(o2.food_up, 1);
  assert.strictEqual(o2.food_right, 0);
  assert.strictEqual(o2.food_down, 0);
  assert.strictEqual(o2.direction_up, 1);
  assert.strictEqual(o2.direction_right, 0);
  // And through the real engine: start + step applies a queued turn.
  const g2 = S.createGame(mulberry32(7));
  S.start(g2);
  const before = Obs.getObservation(g2);
  assert.strictEqual(before.direction_right, 1);
  S.queueDirection(g2, 0, -1);
  S.step(g2);
  const after = Obs.getObservation(g2);
  assert.strictEqual(after.direction_up, 1);
  assert.strictEqual(after.direction_right, 0);
});

// TEST 13: vector validation across many states
test('T13: vector is exactly 11 finite 0/1s in order, matching named fields', () => {
  const states = [
    controlled([[10, 10], [9, 10], [8, 10]], RIGHT, [15, 5]),
    controlled([[10, 1], [10, 2], [10, 3]], UP, [1, 18]),
    controlled([[5, 5], [5, 6], [6, 6], [6, 5]], RIGHT, [6, 5]),
    controlled([[18, 18], [18, 17], [17, 17]], DOWN, [1, 1]),
    controlled([[1, 1], [1, 2], [2, 2]], LEFT, null) // no apple (won-like)
  ];
  // plus a batch of random real games from the engine
  for (let seed = 100; seed < 130; seed++) {
    const g = S.createGame(mulberry32(seed));
    for (let i = 0; i < 15; i++) S.step(g);
    states.push(g);
  }
  for (const g of states) {
    const o = Obs.getObservation(g);
    assert.strictEqual(o.vector.length, 11, 'exactly 11 values');
    o.vector.forEach((v, i) => {
      assert.ok(Number.isFinite(v), `index ${i} finite`);
      assert.ok(v === 0 || v === 1, `index ${i} is 0 or 1, got ${v}`);
      assert.strictEqual(o.vector[i], o[Obs.NAMES[i]], `index ${i} matches ${Obs.NAMES[i]}`);
    });
    const dirSum = o.direction_up + o.direction_down + o.direction_left + o.direction_right;
    assert.strictEqual(dirSum, 1, 'exactly one direction bit set');
  }
});

// BONUS: relative danger mapping is correct for every heading
test('T14 (bonus): danger_left/right map correctly for all four headings', () => {
  // Facing down: snake's right is west. Body at west -> danger_right.
  let g = controlled([[10, 10], [10, 9], [9, 9], [9, 10], [9, 11]], DOWN, [5, 5]);
  let o = Obs.getObservation(g);
  assert.strictEqual(o.danger_right, 1, 'down: west body is on the right');
  assert.strictEqual(o.danger_left, 0);
  assert.strictEqual(o.danger_straight, 0);
  // Facing left: snake's left is south... body at south -> danger_left.
  // (Interval check: left of left-heading (-1,0) is (0,1) south.)
  g = controlled([[10, 10], [11, 10], [11, 11], [10, 11], [10, 12]], LEFT, [5, 5]);
  o = Obs.getObservation(g);
  assert.strictEqual(o.danger_left, 1, 'left: south body is on the left');
  assert.strictEqual(o.danger_right, 0);
  // Facing right: snake's right is south. Body at south -> danger_right.
  g = controlled([[10, 10], [9, 10], [9, 11], [10, 11], [10, 12]], RIGHT, [5, 5]);
  o = Obs.getObservation(g);
  assert.strictEqual(o.danger_right, 1, 'right: south body is on the right');
  assert.strictEqual(o.danger_left, 0);
  // Wall straight ahead for each heading (head one cell from each wall):
  const wallCases = [
    [[[10, 1], [10, 2], [10, 3]], UP],
    [[[10, 18], [10, 17], [10, 16]], DOWN],
    [[[1, 10], [2, 10], [3, 10]], LEFT],
    [[[18, 10], [17, 10], [16, 10]], RIGHT]
  ];
  for (const [snake, dir] of wallCases) {
    const gg = controlled(snake, dir, [9, 9]);
    assert.strictEqual(Obs.getObservation(gg).danger_straight, 1, `wall straight for dir ${dir}`);
  }
});

console.log(`\nAll ${passed} observation tests passed.`);
