/*
 * Snake core logic — Phase 1
 * Pure logic, no DOM. Usable in the browser (window.SnakeLogic) and in
 * Node (module.exports) so the rules can be unit-tested headlessly.
 *
 * World rules:
 *  - 20 x 20 grid. The border ring (x=0, x=19, y=0, y=19) is wall,
 *    so the playable interior is 18 x 18 (x,y in 1..18).
 *  - Snake starts at length 3, head at (10,10), moving right.
 *  - One apple at a time, always on a random empty interior cell.
 *  - Eating grows the snake by 1 (tail is kept that step).
 *  - Hitting a wall or the snake's own body ends the attempt.
 *    The tail cell vacates on a non-eating step, so moving into the
 *    current tail cell is legal (classic snake rule).
 */
(function (global) {
  'use strict';

  var WIDTH = 20;
  var HEIGHT = 20;
  var WALL = WIDTH - 1; // 19
  var START_TICK_MS = 150;
  var MIN_TICK_MS = 90;

  function key(x, y) { return x + ',' + y; }

  function isWall(x, y) {
    return x <= 0 || x >= WIDTH - 1 || y <= 0 || y >= HEIGHT - 1;
  }

  function isInterior(x, y) {
    return x >= 1 && x <= WIDTH - 2 && y >= 1 && y <= HEIGHT - 2;
  }

  // Internal obstacles (Phase 5 arenas only). A game without an
  // `obstacles` field (all Phase 1-4 games) behaves exactly as before.
  // Stored as a Set of "x,y" keys (array also accepted).
  function isObstacle(game, x, y) {
    if (!game || !game.obstacles) return false;
    var k = key(x, y);
    return (typeof game.obstacles.has === 'function')
      ? game.obstacles.has(k)
      : game.obstacles.indexOf(k) >= 0;
  }

  function isOpposite(a, b) {
    return a.x === -b.x && a.y === -b.y;
  }

  function sameDir(a, b) {
    return a.x === b.x && a.y === b.y;
  }

  function spawnApple(game) {
    var occupied = {};
    game.snake.forEach(function (s) { occupied[key(s.x, s.y)] = true; });
    if (game.obstacles) {
      var obsList = (typeof game.obstacles.forEach === 'function')
        ? Array.from(game.obstacles) : game.obstacles;
      obsList.forEach(function (k) { occupied[k] = true; });
    }

    var empty = [];
    for (var y = 1; y <= HEIGHT - 2; y++) {
      for (var x = 1; x <= WIDTH - 2; x++) {
        if (!occupied[key(x, y)]) empty.push({ x: x, y: y });
      }
    }

    if (empty.length === 0) {
      game.apple = null;
      game.state = 'won';
      game.pending.length = 0; // terminal state: drop stale inputs
      return null;
    }

    var idx = Math.floor(game._rng() * empty.length);
    if (idx >= empty.length) idx = empty.length - 1; // rng() === 1 guard
    if (idx < 0) idx = 0;
    game.apple = empty[idx];
    return game.apple;
  }

  /*
   * Body-collision test for a hypothetical next head cell, using the
   * engine's tail rule: the current tail cell is safe unless this step
   * eats (apple on that cell), in which case the tail does not vacate.
   * Shared by step() and the Phase 2 observation module so danger
   * detection can never drift from the real collision rules.
   */
  function cellHitsBody(game, next) {
    var willEat = game.apple && next.x === game.apple.x && next.y === game.apple.y;
    var body = willEat ? game.snake : game.snake.slice(0, -1);
    for (var i = 0; i < body.length; i++) {
      if (body[i].x === next.x && body[i].y === next.y) return true;
    }
    return false;
  }

  function createGame(random) {
    var game = {
      width: WIDTH,
      height: HEIGHT,
      snake: [
        { x: 10, y: 10 }, // head
        { x: 9, y: 10 },
        { x: 8, y: 10 }   // tail
      ],
      direction: { x: 1, y: 0 },
      pending: [],
      apple: null,
      score: 0,
      tick: 0,
      state: 'ready', // ready | playing | paused | gameover | won
      reason: null,   // 'wall' | 'self' | null
      _rng: random || Math.random
    };
    spawnApple(game);
    return game;
  }

  function start(game) {
    if (game.state === 'ready' || game.state === 'paused') {
      game.state = 'playing';
      return true;
    }
    return false;
  }

  function togglePause(game) {
    if (game.state === 'playing') { game.state = 'paused'; return true; }
    if (game.state === 'paused') { game.state = 'playing'; return true; }
    return false;
  }

  /*
   * Queue a direction change. Validated against the last queued
   * direction (or the current one), so a fast "up then left" while
   * moving right cannot smuggle in a 180-degree reversal within a
   * single tick. Returns true if queued.
   * Pressing a valid direction while in 'ready' starts the game.
   */
  function queueDirection(game, dx, dy) {
    if (game.state === 'gameover' || game.state === 'won') return false;
    if (dx === 0 && dy === 0) return false;

    var dir = { x: dx, y: dy };
    var last = game.pending.length
      ? game.pending[game.pending.length - 1]
      : game.direction;

    if (sameDir(dir, last) || isOpposite(dir, last)) return false;
    if (game.pending.length >= 3) return false;

    game.pending.push(dir);
    if (game.state === 'ready') game.state = 'playing';
    return true;
  }

  function die(game, reason) {
    game.state = 'gameover';
    game.reason = reason;
    game.pending.length = 0; // terminal state: drop stale inputs
    return { moved: false, ate: false, died: true, reason: reason, won: false };
  }

  /*
   * Advance the world by exactly one cell.
   * Event: { moved, ate, died, reason, won }
   */
  function step(game) {
    if (game.state !== 'playing') {
      return { moved: false, ate: false, died: false, reason: null, won: game.state === 'won' };
    }

    if (game.pending.length) {
      game.direction = game.pending.shift();
    }

    var head = game.snake[0];
    var next = { x: head.x + game.direction.x, y: head.y + game.direction.y };

    // 1) Wall collision (border ring), then internal obstacle (arenas).
    if (isWall(next.x, next.y)) return die(game, 'wall');
    if (isObstacle(game, next.x, next.y)) return die(game, 'obstacle');

    var willEat = game.apple && next.x === game.apple.x && next.y === game.apple.y;

    // 2) Self collision (same tail-vacation rule as cellHitsBody).
    if (cellHitsBody(game, next)) return die(game, 'self');

    // 3) Move.
    game.snake.unshift(next);
    game.tick++;

    if (willEat) {
      game.score++;
      spawnApple(game);
      return {
        moved: true,
        ate: true,
        died: false,
        reason: null,
        won: game.state === 'won'
      };
    }

    game.snake.pop();
    return { moved: true, ate: false, died: false, reason: null, won: false };
  }

  var api = {
    WIDTH: WIDTH,
    HEIGHT: HEIGHT,
    WALL: WALL,
    START_TICK_MS: START_TICK_MS,
    MIN_TICK_MS: MIN_TICK_MS,
    createGame: createGame,
    spawnApple: spawnApple,
    queueDirection: queueDirection,
    step: step,
    start: start,
    togglePause: togglePause,
    isWall: isWall,
    isInterior: isInterior,
    isObstacle: isObstacle,
    cellHitsBody: cellHitsBody
  };

  global.SnakeLogic = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
