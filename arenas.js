/*
 * Phase 5 — AI Intelligence Testing: 10 evaluation arenas.
 *
 * Evaluation ONLY: this module never trains, never touches model
 * weights, and adds no sensory inputs. Arenas are obstacle layouts on
 * the existing 20x20 board (border walls from the engine, interior
 * 1..18). Snake start is the engine's standard start: head (10,10),
 * body (9,10),(8,10), facing right. Apples spawn via the engine's own
 * spawnApple (which now also excludes obstacle cells).
 *
 * validateArena() uses BFS pathfinding for MAP VALIDATION ONLY (free-
 * space connectivity from the start head). Pathfinding never controls
 * the snake — movement is always the greedy policy's decision.
 *
 * Conditions per arena (identical to Phase 4.1 evaluation): greedy
 * (epsilon = 0), success = 5 apples, max 2,000 steps, reward constants
 * mirrored from training.js CONFIG (asserted equal in tests).
 * Seeds: arena i (0-based) uses seeds 41000 + i*1000 .. +99.
 */
(function (global) {
  'use strict';

  var S = (typeof module !== 'undefined' && module.exports)
    ? require('./snake.js')
    : global.SnakeLogic;
  var Obs = (typeof module !== 'undefined' && module.exports)
    ? require('./observation.js')
    : global.SnakeObservation;
  var Brain = (typeof module !== 'undefined' && module.exports)
    ? require('./brain.js')
    : global.SnakeBrain;

  var SUCCESS_APPLES = 5;
  var MAX_STEPS = 2000;
  var REWARDS = { apple: 10, fifthApple: 30, death: -10, step: -0.01 };
  var SEED_BASE = 41000;
  var START_HEAD = { x: 10, y: 10 };
  var START_BODY = [{ x: 10, y: 10 }, { x: 9, y: 10 }, { x: 8, y: 10 }];

  // Obstacles defined as inclusive rectangles [x1, y1, x2, y2].
  var ARENAS = [
    { id: '01', name: 'OPEN FIELD', difficulty: 'BASELINE', rects: [] },
    { id: '02', name: 'SINGLE BARRIER', difficulty: 'EASY', rects: [[12, 1, 12, 13]] },
    { id: '03', name: 'U-SHAPED TRAP', difficulty: 'MEDIUM', rects: [[2, 8, 2, 14], [6, 8, 6, 14], [2, 8, 6, 8]] },
    { id: '04', name: 'CENTRAL ISLAND', difficulty: 'EASY', rects: [[7, 4, 11, 8]] },
    { id: '05', name: 'MULTIPLE PATHS', difficulty: 'MEDIUM', rects: [[1, 6, 12, 6], [6, 12, 18, 12]] },
    { id: '06', name: 'DEAD-END MAZE', difficulty: 'HARD', rects: [[6, 1, 6, 12], [6, 6, 14, 6], [14, 6, 14, 15], [9, 12, 14, 12]] },
    { id: '07', name: 'WINDING LABYRINTH', difficulty: 'HARD', rects: [[1, 4, 14, 4], [5, 8, 18, 8], [1, 12, 14, 12], [5, 15, 18, 15]] },
    { id: '08', name: 'NARROW BOTTLENECKS', difficulty: 'HARD', rects: [[6, 1, 6, 9], [6, 11, 6, 18], [12, 1, 12, 3], [12, 5, 12, 18]] },
    { id: '09', name: 'COMPLEX LABYRINTH', difficulty: 'VERY HARD', rects: [[8, 3, 11, 6], [4, 8, 4, 16], [4, 13, 15, 13], [15, 5, 15, 13], [11, 6, 15, 6]] },
    { id: '10', name: 'FINAL UNSEEN MAZE', difficulty: 'EXPERT', rects: [[7, 3, 7, 18], [7, 9, 16, 9], [12, 12, 15, 15], [1, 14, 5, 14], [3, 1, 3, 7]] }
  ];

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function buildObstacles(arena) {
    var set = new Set();
    arena.rects.forEach(function (r) {
      for (var x = r[0]; x <= r[2]; x++) {
        for (var y = r[1]; y <= r[3]; y++) set.add(x + ',' + y);
      }
    });
    return set;
  }

  function arenaSeeds(idx) {
    var base = SEED_BASE + idx * 1000;
    var out = [];
    for (var i = 0; i < 100; i++) out.push(base + i);
    return out;
  }

  function validateArena(arena) {
    var errors = [];
    var obstacles = buildObstacles(arena);
    // 7. Within actual board boundaries (interior ring only).
    obstacles.forEach(function (k) {
      var p = k.split(',').map(Number);
      if (!S.isInterior(p[0], p[1])) errors.push('obstacle outside interior at ' + k);
    });
    // 1-2. Start position/body valid and free of obstacles.
    START_BODY.forEach(function (c) {
      if (!S.isInterior(c.x, c.y)) errors.push('start cell outside interior ' + c.x + ',' + c.y);
      if (obstacles.has(c.x + ',' + c.y)) errors.push('obstacle on start body at ' + c.x + ',' + c.y);
    });
    // 3. Starting direction (right) has a legal next movement.
    if (obstacles.has('11,10') || S.isWall(11, 10)) errors.push('no legal first move from start');
    // 5+6. BFS: every free interior cell reachable from the start head
    // (single connected free space => every spawnable apple reachable).
    var freeCount = 0, seen = {}, queue = [START_HEAD];
    seen[START_HEAD.x + ',' + START_HEAD.y] = true;
    while (queue.length) {
      var cur = queue.shift();
      freeCount++;
      [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(function (d) {
        var nx = cur.x + d[0], ny = cur.y + d[1];
        var k = nx + ',' + ny;
        if (S.isInterior(nx, ny) && !obstacles.has(k) && !seen[k]) {
          seen[k] = true;
          queue.push({ x: nx, y: ny });
        }
      });
    }
    var totalFree = 18 * 18 - obstacles.size;
    var reachable = Object.keys(seen).length;
    if (reachable !== totalFree) {
      errors.push('free space disconnected: reachable ' + reachable + ' of ' + totalFree + ' free cells');
    }
    // 10 is structural: spawnApple enumerates a finite empty list (no loop).
    return {
      valid: errors.length === 0,
      errors: errors,
      obstacleCount: obstacles.size,
      freeCount: totalFree,
      reachableCount: reachable,
      dimensions: { width: S.WIDTH, height: S.HEIGHT, interior: [1, 18] }
    };
  }

  function createArenaGame(arenaIdx, rng) {
    var arena = ARENAS[arenaIdx];
    var g = S.createGame(rng);
    g.obstacles = buildObstacles(arena);
    g.arenaId = arena.id;
    // Re-roll only if the engine's first spawn landed on an obstacle.
    // (Arena 01 keeps the original spawn — identical RNG stream and
    // apple sequence to the open-field Phase 4.1 evaluation.)
    if (g.obstacles.size && g.apple && S.isObstacle(g, g.apple.x, g.apple.y)) S.spawnApple(g);
    S.start(g);
    return g;
  }

  function median(arr) {
    var s = arr.slice().sort(function (a, b) { return a - b; });
    var m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  // One greedy episode on an arena. onStep(i) optional hook (recording).
  function runArenaEpisode(model, arenaIdx, seed, onStep) {
    var g = createArenaGame(arenaIdx, mulberry32(seed));
    var steps = 0, rewardSum = 0, reason = null;
    while (steps < MAX_STEPS) {
      var obs = Obs.getObservation(g);
      var action = Brain.predictWith(model, obs.vector).action; // greedy
      var dir = Brain.applyAction(g.direction, action);
      S.queueDirection(g, dir.x, dir.y);
      var ev = S.step(g);
      steps++;
      var r = REWARDS.step;
      if (ev.died) {
        r = REWARDS.death;
        reason = ev.reason; // 'wall' | 'obstacle' | 'self'
        rewardSum += r;
        if (onStep) onStep(g, steps);
        break;
      } else if (ev.ate) {
        r = (g.score === SUCCESS_APPLES) ? REWARDS.fifthApple : REWARDS.apple;
        if (g.score >= SUCCESS_APPLES) reason = 'success';
      }
      if (ev.won && !reason) reason = 'success';
      rewardSum += r;
      if (onStep) onStep(g, steps);
      if (reason) break;
    }
    if (!reason) reason = 'timeout';
    return { apples: g.score, steps: steps, reward: rewardSum, reason: reason, success: reason === 'success' };
  }

  function evaluateArena(model, arenaIdx, episodes, onEpisode) {
    var seeds = arenaSeeds(arenaIdx).slice(0, episodes);
    var terminations = { wall: 0, obstacle: 0, self: 0, success: 0, timeout: 0 };
    var applesList = [], stepsList = [];
    var successes = 0, totalApples = 0, totalSteps = 0, totalReward = 0, best = 0;
    for (var e = 0; e < seeds.length; e++) {
      var res = runArenaEpisode(model, arenaIdx, seeds[e]);
      terminations[res.reason]++;
      applesList.push(res.apples);
      stepsList.push(res.steps);
      if (res.success) successes++;
      if (res.apples > best) best = res.apples;
      totalApples += res.apples;
      totalSteps += res.steps;
      totalReward += res.reward;
      if (onEpisode) onEpisode(e, res);
    }
    var n = seeds.length;
    return {
      arenaId: ARENAS[arenaIdx].id,
      name: ARENAS[arenaIdx].name,
      difficulty: ARENAS[arenaIdx].difficulty,
      episodes: n,
      successes: successes,
      successRate: (successes / n) * 100,
      failureRate: ((n - successes) / n) * 100,
      avgApples: totalApples / n,
      medianApples: median(applesList),
      avgSteps: totalSteps / n,
      medianSteps: median(stepsList),
      avgReward: totalReward / n,
      bestApples: best,
      terminations: terminations,
      applesList: applesList
    };
  }

  function evaluateAllArenas(model, episodesPerArena, onArenaDone) {
    var results = [];
    for (var i = 0; i < ARENAS.length; i++) {
      var r = evaluateArena(model, i, episodesPerArena || 100);
      results.push(r);
      if (onArenaDone) onArenaDone(i, r);
    }
    var totalSuccess = 0, totalApples = 0, totalSteps = 0, totalReward = 0;
    var term = { wall: 0, obstacle: 0, self: 0, success: 0, timeout: 0 };
    results.forEach(function (r) {
      totalSuccess += r.successes;
      totalApples += r.avgApples * r.episodes;
      totalSteps += r.avgSteps * r.episodes;
      totalReward += r.avgReward * r.episodes;
      Object.keys(term).forEach(function (k) { term[k] += r.terminations[k]; });
    });
    var total = results.reduce(function (s, r) { return s + r.episodes; }, 0);
    return {
      perArena: results,
      aggregate: {
        episodes: total,
        successes: totalSuccess,
        successRate: (totalSuccess / total) * 100,
        failureRate: ((total - totalSuccess) / total) * 100,
        avgApples: totalApples / total,
        avgSteps: totalSteps / total,
        avgReward: totalReward / total,
        terminations: term
      }
    };
  }

  var api = {
    ARENAS: ARENAS,
    SUCCESS_APPLES: SUCCESS_APPLES,
    MAX_STEPS: MAX_STEPS,
    REWARDS: REWARDS,
    SEED_BASE: SEED_BASE,
    START_HEAD: START_HEAD,
    START_BODY: START_BODY,
    mulberry32: mulberry32,
    buildObstacles: buildObstacles,
    arenaSeeds: arenaSeeds,
    validateArena: validateArena,
    createArenaGame: createArenaGame,
    runArenaEpisode: runArenaEpisode,
    evaluateArena: evaluateArena,
    evaluateAllArenas: evaluateAllArenas
  };

  global.SnakeArenas = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
