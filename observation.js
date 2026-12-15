/*
 * Phase 2 — Snake observation / sensory system.
 *
 * Pure function over the Phase 1 game state (snake.js): reads a game
 * object and returns the named 11-value observation plus its ordered
 * vector. Never mutates the game, never steers the snake, contains no
 * randomness and no pathfinding — it only reports what the engine
 * state already knows. Danger detection reuses the engine's own rules
 * (SnakeLogic.isWall + SnakeLogic.cellHitsBody, tail-vacation aware),
 * so observations can never disagree with real collisions.
 *
 * Schema (stable order — future NN input must use exactly this):
 *   0 danger_straight   4 direction_down    8  food_right
 *   1 danger_right      5 direction_left    9  food_up
 *   2 danger_left       6 direction_right   10 food_down
 *   3 direction_up      7 food_left
 * Danger values are heading-relative (next cell in that relative
 * direction). Direction group is absolute one-hot. Food group compares
 * apple vs head coordinates (Y grows downward) as independent binaries.
 * Usable in browser (window.SnakeObservation, load after snake.js)
 * and in Node (require).
 */
(function (global) {
  'use strict';

  var S = (typeof module !== 'undefined' && module.exports)
    ? require('./snake.js')
    : global.SnakeLogic;

  var NAMES = [
    'danger_straight',
    'danger_right',
    'danger_left',
    'direction_up',
    'direction_down',
    'direction_left',
    'direction_right',
    'food_left',
    'food_right',
    'food_up',
    'food_down'
  ];

  // Screen coords (y grows downward): facing up (0,-1), the snake's
  // right hand points east (1,0). Right turn: (x,y) -> (-y, x).
  // Left turn is the inverse: (x,y) -> (y, -x). (+0 normalizes -0 to 0.)
  function rotateRight(d) { return { x: -d.y + 0, y: d.x + 0 }; }
  function rotateLeft(d) { return { x: d.y + 0, y: -d.x + 0 }; }

  function stepCell(head, d) { return { x: head.x + d.x, y: head.y + d.y }; }

  // The three next-cells the danger inputs refer to.
  function getDangerCells(game) {
    var head = game.snake[0];
    var h = game.direction;
    return {
      straight: stepCell(head, h),
      right: stepCell(head, rotateRight(h)),
      left: stepCell(head, rotateLeft(h))
    };
  }

  function dangerAt(game, cell) {
    // Same 11-bit semantics as Phase 2; arena obstacles (when a game
    // carries them) count as collisions, exactly like walls. Games
    // without obstacles are unaffected.
    return (S.isWall(cell.x, cell.y) || S.isObstacle(game, cell.x, cell.y) ||
            S.cellHitsBody(game, cell)) ? 1 : 0;
  }

  function getObservation(game) {
    var head = game.snake[0];
    var d = game.direction;
    var cells = getDangerCells(game);
    var apple = game.apple; // null only in the won state -> all food bits 0

    var obs = {
      danger_straight: dangerAt(game, cells.straight),
      danger_right: dangerAt(game, cells.right),
      danger_left: dangerAt(game, cells.left),
      direction_up: d.y === -1 ? 1 : 0,
      direction_down: d.y === 1 ? 1 : 0,
      direction_left: d.x === -1 ? 1 : 0,
      direction_right: d.x === 1 ? 1 : 0,
      food_left: apple && apple.x < head.x ? 1 : 0,
      food_right: apple && apple.x > head.x ? 1 : 0,
      food_up: apple && apple.y < head.y ? 1 : 0,
      food_down: apple && apple.y > head.y ? 1 : 0
    };
    obs.vector = NAMES.map(function (n) { return obs[n]; });
    return obs;
  }

  var api = {
    NAMES: NAMES,
    getObservation: getObservation,
    getDangerCells: getDangerCells,
    rotateRight: rotateRight,
    rotateLeft: rotateLeft
  };

  global.SnakeObservation = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
