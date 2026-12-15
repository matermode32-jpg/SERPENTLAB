'use strict';
/* Headless rule tests for snake.js — run: node test_snake.js */
const assert = require('node:assert');
const S = require('./snake.js');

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

const onSnake = (g, p) => g.snake.some(s => s.x === p.x && s.y === p.y);

// 1. Initial world
test('initial state: 20x20, length 3, interior apple off snake', () => {
  const g = S.createGame(mulberry32(1));
  assert.strictEqual(g.width, 20); assert.strictEqual(g.height, 20);
  assert.strictEqual(g.snake.length, 3);
  assert.deepStrictEqual(g.snake[0], { x: 10, y: 10 });
  assert.deepStrictEqual(g.direction, { x: 1, y: 0 });
  assert.strictEqual(g.state, 'ready'); assert.strictEqual(g.score, 0);
  assert.ok(S.isInterior(g.apple.x, g.apple.y), 'apple inside walls');
  assert.ok(!onSnake(g, g.apple), 'apple not on snake');
});

// 2. One cell per step, tail follows
test('step moves head one cell and pops tail (length unchanged)', () => {
  const g = S.createGame(mulberry32(2));
  S.start(g);
  const ev = S.step(g);
  assert.ok(ev.moved && !ev.ate);
  assert.deepStrictEqual(g.snake[0], { x: 11, y: 10 });
  assert.strictEqual(g.snake.length, 3);
  assert.deepStrictEqual(g.snake[2], { x: 9, y: 10 });
  assert.strictEqual(g.tick, 1);
});

// 3. No movement before start
test('step() is a no-op while ready', () => {
  const g = S.createGame(mulberry32(3));
  const before = JSON.stringify(g.snake);
  assert.strictEqual(S.step(g).moved, false);
  assert.strictEqual(JSON.stringify(g.snake), before);
});

// 4. Eating grows by 1 and respawns apple legally
test('eating apple: +1 length, +1 score, new apple off snake/inside', () => {
  const g = S.createGame(mulberry32(4));
  S.start(g);
  g.apple = { x: 11, y: 10 }; // directly ahead
  const ev = S.step(g);
  assert.ok(ev.ate);
  assert.strictEqual(g.snake.length, 4);
  assert.strictEqual(g.score, 1);
  assert.ok(S.isInterior(g.apple.x, g.apple.y));
  assert.ok(!onSnake(g, g.apple));
});

// 5. Walls on all four sides
test('wall collision ends attempt on all 4 sides', () => {
  const cases = [
    { snake: [{ x: 1, y: 10 }, { x: 2, y: 10 }, { x: 3, y: 10 }], dir: { x: -1, y: 0 } },
    { snake: [{ x: 18, y: 10 }, { x: 17, y: 10 }, { x: 16, y: 10 }], dir: { x: 1, y: 0 } },
    { snake: [{ x: 10, y: 1 }, { x: 10, y: 2 }, { x: 10, y: 3 }], dir: { x: 0, y: -1 } },
    { snake: [{ x: 10, y: 18 }, { x: 10, y: 17 }, { x: 10, y: 16 }], dir: { x: 0, y: 1 } }
  ];
  for (const c of cases) {
    const g = S.createGame(mulberry32(5));
    g.snake = c.snake; g.direction = c.dir; g.pending = []; g.apple = { x: 10, y: 10 };
    if (onSnake(g, g.apple)) g.apple = { x: 5, y: 5 };
    g.state = 'playing';
    const ev = S.step(g);
    assert.ok(ev.died && ev.reason === 'wall', `expected wall death, got ${JSON.stringify(ev)}`);
    assert.strictEqual(g.state, 'gameover');
    assert.deepStrictEqual(g.snake[0], c.snake[0], 'head does not enter wall');
  }
});

// 6. Self-collision (into a non-tail body cell)
test('self-collision ends attempt', () => {
  const g = S.createGame(mulberry32(6));
  // Head (5,5) moving right into body segment at (6,5); tail is (6,6) area path below.
  g.snake = [
    { x: 5, y: 5 }, { x: 5, y: 6 }, { x: 6, y: 6 }, { x: 6, y: 5 }, { x: 6, y: 4 }
  ];
  g.direction = { x: 1, y: 0 }; g.pending = []; g.apple = { x: 15, y: 15 }; g.state = 'playing';
  const ev = S.step(g);
  assert.ok(ev.died && ev.reason === 'self');
  assert.strictEqual(g.state, 'gameover');
});

// 7. Moving into the vacating tail cell is legal
test('moving into vacating tail cell survives', () => {
  const g = S.createGame(mulberry32(7));
  // Square loop: head (5,5) -> right into tail (6,5); tail pops this step.
  g.snake = [
    { x: 5, y: 5 }, { x: 5, y: 6 }, { x: 6, y: 6 }, { x: 6, y: 5 }
  ];
  g.direction = { x: 1, y: 0 }; g.pending = []; g.apple = { x: 15, y: 15 }; g.state = 'playing';
  const ev = S.step(g);
  assert.ok(ev.moved && !ev.died, JSON.stringify(ev));
  assert.deepStrictEqual(g.snake[0], { x: 6, y: 5 });
  assert.strictEqual(g.snake.length, 4);
});

// 8. Reverse direction is rejected
test('180-degree reversal input is rejected', () => {
  const g = S.createGame(mulberry32(8));
  S.start(g);
  assert.strictEqual(S.queueDirection(g, -1, 0), false);
  assert.strictEqual(g.pending.length, 0);
});

// 9. Fast double-turn within one tick cannot reverse into the neck
test('up-then-left within one tick is queued safely (no instant reverse)', () => {
  const g = S.createGame(mulberry32(9));
  S.start(g); // moving right
  assert.strictEqual(S.queueDirection(g, 0, -1), true);  // up
  assert.strictEqual(S.queueDirection(g, -1, 0), true);  // left relative to queued up: legal, applies next tick
  S.step(g); // moves up
  assert.deepStrictEqual(g.direction, { x: 0, y: -1 });
  assert.strictEqual(g.state, 'playing');
  S.step(g); // now left
  assert.deepStrictEqual(g.direction, { x: -1, y: 0 });
  assert.strictEqual(g.state, 'playing', 'snake must survive the double turn');
});

// 10. Apple spawning stress: never on wall, never on snake
test('apple spawn stress (200 seeds, grown snake): always legal', () => {
  for (let seed = 1; seed <= 200; seed++) {
    const g = S.createGame(mulberry32(seed));
    // Grow snake to 40 cells along rows so most spawns are constrained.
    const body = [];
    outer: for (let y = 1; y <= 18; y++)
      for (let x = 1; x <= 18; x++) { if (body.length < 40) body.push({ x, y }); else break outer; }
    g.snake = body;
    for (let i = 0; i < 20; i++) {
      S.spawnApple(g);
      assert.ok(S.isInterior(g.apple.x, g.apple.y), `seed ${seed}: apple in wall`);
      assert.ok(!onSnake(g, g.apple), `seed ${seed}: apple on snake`);
    }
  }
});

// 11. Steering with arrow queue + auto-start from ready
test('queueDirection from ready starts the game', () => {
  const g = S.createGame(mulberry32(11));
  assert.strictEqual(S.queueDirection(g, 0, -1), true);
  assert.strictEqual(g.state, 'playing');
  S.step(g);
  assert.deepStrictEqual(g.snake[0], { x: 10, y: 9 });
});

// 12. Pause blocks stepping; single-step path documented via resume semantics
test('pause blocks step(); togglePause resumes', () => {
  const g = S.createGame(mulberry32(12));
  S.start(g); S.step(g);
  assert.strictEqual(S.togglePause(g), true);
  assert.strictEqual(g.state, 'paused');
  const head = { ...g.snake[0] };
  assert.strictEqual(S.step(g).moved, false);
  assert.deepStrictEqual(g.snake[0], head);
  assert.strictEqual(S.togglePause(g), true);
  assert.strictEqual(S.step(g).moved, true);
});

// 13. Game-over is terminal: no steering, no movement
test('after gameover, input and steps are no-ops', () => {
  const g = S.createGame(mulberry32(13));
  g.snake = [{ x: 18, y: 10 }, { x: 17, y: 10 }, { x: 16, y: 10 }];
  g.direction = { x: 1, y: 0 }; g.apple = { x: 5, y: 5 }; g.state = 'playing';
  S.step(g);
  assert.strictEqual(g.state, 'gameover');
  assert.strictEqual(S.queueDirection(g, 0, -1), false);
  assert.strictEqual(S.step(g).moved, false);
});

// 14. Win: eating the last empty cell wins instead of crashing
test('filling the board wins (no empty spawn cell)', () => {
  const g = S.createGame(mulberry32(14));
  const body = [];
  for (let y = 1; y <= 18; y++)
    for (let x = 1; x <= 18; x++)
      if (!(x === 18 && y === 18)) body.push({ x, y });
  // Head must be adjacent to the last cell: rebuild so (17,18) is head, (18,18) empty.
  const headIdx = body.findIndex(p => p.x === 17 && p.y === 18);
  const rest = body.filter((_, i) => i !== headIdx);
  g.snake = [{ x: 17, y: 18 }, ...rest];
  g.direction = { x: 1, y: 0 }; g.pending = []; g.apple = { x: 18, y: 18 }; g.state = 'playing';
  const ev = S.step(g);
  assert.ok(ev.ate);
  assert.strictEqual(g.snake.length, 18 * 18);
  assert.strictEqual(g.state, 'won');
  assert.strictEqual(g.apple, null);
  // Terminal: no further movement or steering after winning.
  assert.strictEqual(S.step(g).moved, false);
  assert.strictEqual(S.queueDirection(g, 0, -1), false);
  assert.strictEqual(g.pending.length, 0);
});

// 15. Multiple consecutive apple collections (straight run + turns)
test('multiple consecutive apples: score/length invariant holds every eat', () => {
  const g = S.createGame(mulberry32(15));
  g.snake = [{ x: 5, y: 10 }, { x: 4, y: 10 }, { x: 3, y: 10 }];
  g.direction = { x: 1, y: 0 }; g.pending = []; g.state = 'playing';
  const assertAppleLegal = () => {
    assert.ok(g.apple && S.isInterior(g.apple.x, g.apple.y), 'respawned apple inside walls');
    assert.ok(!onSnake(g, g.apple), 'respawned apple not on snake');
  };
  // 6 eats straight ahead
  for (let i = 1; i <= 6; i++) {
    g.apple = { x: g.snake[0].x + 1, y: g.snake[0].y };
    const ev = S.step(g);
    assert.ok(ev.ate, `eat #${i}`);
    assert.strictEqual(g.score, i);
    assert.strictEqual(g.snake.length, 3 + i, 'length == score + 3');
    assertAppleLegal();
  }
  // Turn up, eat; turn left, eat.
  assert.strictEqual(S.queueDirection(g, 0, -1), true);
  g.apple = { x: g.snake[0].x, y: g.snake[0].y - 1 };
  assert.ok(S.step(g).ate); assert.strictEqual(g.score, 7);
  assert.strictEqual(g.snake.length, 10); assertAppleLegal();
  assert.strictEqual(S.queueDirection(g, -1, 0), true);
  g.apple = { x: g.snake[0].x - 1, y: g.snake[0].y };
  assert.ok(S.step(g).ate); assert.strictEqual(g.score, 8);
  assert.strictEqual(g.snake.length, 11); assertAppleLegal();
  assert.strictEqual(g.state, 'playing', 'still alive after 8 consecutive eats');
});

// 16. Restart after death: fresh game has zeroed temporary state
test('restart after death: new game fully reset, stale queue dropped at death', () => {
  const g = S.createGame(mulberry32(16));
  // Head one cell from top wall, heading up, with a leftover queued turn.
  g.snake = [{ x: 10, y: 1 }, { x: 10, y: 2 }, { x: 10, y: 3 }];
  g.direction = { x: 0, y: -1 };
  g.pending = [{ x: 0, y: -1 }, { x: -1, y: 0 }]; // first consumed by fatal step
  g.apple = { x: 5, y: 5 }; g.state = 'playing'; g.score = 4; // pretend mid-run
  const ev = S.step(g);
  assert.ok(ev.died && ev.reason === 'wall');
  assert.deepStrictEqual(g.pending, [], 'death clears queued inputs');

  // Renderer restart == createGame() again (best score lives outside, in renderer).
  const fresh = S.createGame(mulberry32(16));
  assert.strictEqual(fresh.state, 'ready');
  assert.strictEqual(fresh.score, 0); assert.strictEqual(fresh.tick, 0);
  assert.strictEqual(fresh.snake.length, 3);
  assert.deepStrictEqual(fresh.snake[0], { x: 10, y: 10 });
  assert.deepStrictEqual(fresh.direction, { x: 1, y: 0 });
  assert.deepStrictEqual(fresh.pending, []);
  assert.strictEqual(fresh.reason, null);
  assert.ok(S.isInterior(fresh.apple.x, fresh.apple.y) && !onSnake(fresh, fresh.apple));
  assert.strictEqual(S.step(fresh).moved, false, 'fresh game does not move until started');
});

// 17. Queued input while paused must not advance the world
test('input queued while paused applies only after resume + step', () => {
  const g = S.createGame(mulberry32(17));
  S.start(g); S.step(g); // head (11,10), moving right
  S.togglePause(g);
  assert.strictEqual(S.queueDirection(g, 0, -1), true, 'queue accepted while paused');
  assert.strictEqual(S.step(g).moved, false, 'paused step is a no-op');
  assert.deepStrictEqual(g.snake[0], { x: 11, y: 10 }, 'head unchanged while paused');
  S.togglePause(g); // resume
  assert.strictEqual(S.step(g).moved, true);
  assert.deepStrictEqual(g.snake[0], { x: 11, y: 9 }, 'queued turn applied on first step after resume');
});

// 18. Score/length never diverge across a long eat-and-turn sequence
test('score and length stay consistent through mixed play', () => {
  const g = S.createGame(mulberry32(18));
  S.start(g);
  const turns = [{ x: 0, y: -1 }, { x: -1, y: 0 }, { x: 0, y: 1 }, { x: 1, y: 0 }];
  let expectedScore = 0;
  for (let round = 0; round < 4; round++) {
    for (let i = 0; i < 2; i++) {
      const h = g.snake[0];
      g.apple = { x: h.x + g.direction.x, y: h.y + g.direction.y };
      if (!S.isInterior(g.apple.x, g.apple.y)) break; // would hit wall; skip
      assert.ok(S.step(g).ate);
      expectedScore++;
      assert.strictEqual(g.score, expectedScore);
      assert.strictEqual(g.snake.length, expectedScore + 3);
      assert.ok(!onSnake(g, g.apple));
    }
    const t = turns[round];
    assert.strictEqual(S.queueDirection(g, t.x, t.y), true, 'turn queued');
    S.step(g); // apply turn (plain move)
    assert.strictEqual(g.snake.length, g.score + 3);
    assert.strictEqual(g.state, 'playing');
  }
});

console.log(`\nAll ${passed} tests passed.`);
