/*
 * Phase 3 — Snake neural network (inference only).
 *
 * One fully-connected feed-forward network built with TensorFlow.js:
 *   11 (Phase 2 observation) -> 64 (ReLU) -> 32 (ReLU) -> 3 (linear)
 * Output scores are untrained action scores:
 *   0 = STRAIGHT, 1 = TURN LEFT, 2 = TURN RIGHT (heading-relative).
 *
 * Rules of this phase: weights are initialized once (seeded, so tests
 * are reproducible — He normal for ReLU layers, Xavier/Glorot uniform
 * for the output layer, zero biases) and NEVER trained or updated.
 * Inference disposes every temporary tensor (tf.tidy). The singleton
 * model used by the game is created once via init()/getModel() and
 * reused for every decision; createModel(seed) builds standalone
 * instances for tests. No pathfinding, no apple-seeking logic, no
 * exploration — this module only maps observation -> scores -> action.
 *
 * Browser: window.SnakeBrain (load tf.min.js + observation.js first).
 * Node: require('./brain.js') (uses @tensorflow/tfjs, CPU backend).
 */
(function (global) {
  'use strict';

  var tf = (typeof module !== 'undefined' && module.exports)
    ? require('@tensorflow/tfjs')
    : global.tf;
  var Obs = (typeof module !== 'undefined' && module.exports)
    ? require('./observation.js')
    : global.SnakeObservation;

  var ARCHITECTURE = { input: 11, hidden1: 64, hidden2: 32, output: 3 };
  var ACTION_NAMES = ['STRAIGHT', 'LEFT', 'RIGHT'];
  var ACTIONS = { STRAIGHT: 0, LEFT: 1, RIGHT: 2 };
  var DEFAULT_SEED = 1234;

  /* ---------------- seeded RNG (mulberry32) ---------------- */
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) { // Box–Muller
    var u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Dense-layer weights: 'he' -> N(0, sqrt(2/fanIn));
  // 'xavier' -> Uniform(-limit, limit), limit = sqrt(6/(fanIn+fanOut)).
  function denseWeights(rng, fanIn, fanOut, kind) {
    var w = [];
    var limit = Math.sqrt(6 / (fanIn + fanOut));
    for (var i = 0; i < fanIn; i++) {
      var row = [];
      for (var j = 0; j < fanOut; j++) {
        row.push(kind === 'he' ? randNormal(rng) * Math.sqrt(2 / fanIn) : (rng() * 2 - 1) * limit);
      }
      w.push(row);
    }
    var b = [];
    for (var k = 0; k < fanOut; k++) b.push(0);
    return [w, b];
  }

  function createModel(seed) {
    if (!tf) throw new Error('TensorFlow.js not loaded (window.tf missing)');
    var rng = mulberry32(seed == null ? DEFAULT_SEED : seed);
    var model = tf.sequential();
    model.add(tf.layers.dense({
      units: ARCHITECTURE.hidden1, inputShape: [ARCHITECTURE.input],
      activation: 'relu', kernelInitializer: 'zeros', biasInitializer: 'zeros'
    }));
    model.add(tf.layers.dense({
      units: ARCHITECTURE.hidden2, activation: 'relu',
      kernelInitializer: 'zeros', biasInitializer: 'zeros'
    }));
    model.add(tf.layers.dense({
      units: ARCHITECTURE.output, activation: 'linear',
      kernelInitializer: 'zeros', biasInitializer: 'zeros'
    }));
    var shapes = [
      [ARCHITECTURE.input, ARCHITECTURE.hidden1, 'he'],
      [ARCHITECTURE.hidden1, ARCHITECTURE.hidden2, 'he'],
      [ARCHITECTURE.hidden2, ARCHITECTURE.output, 'xavier']
    ];
    model.layers.forEach(function (layer, i) {
      var wb = denseWeights(rng, shapes[i][0], shapes[i][1], shapes[i][2]);
      layer.setWeights([tf.tensor2d(wb[0]), tf.tensor1d(wb[1])]);
    });
    return model;
  }

  /* ---------------- singleton lifecycle ---------------- */
  var singleton = null;

  async function init(seed) {
    if (!tf) throw new Error('TensorFlow.js not loaded (window.tf missing)');
    await tf.setBackend('cpu'); // tiny network: CPU backend is plenty
    await tf.ready();
    if (!singleton) singleton = createModel(seed);
    return singleton;
  }

  function getModel(seed) {
    if (!tf) throw new Error('TensorFlow.js not loaded (window.tf missing)');
    if (!singleton) singleton = createModel(seed);
    return singleton;
  }

  function getModelIfReady() { return singleton; }

  function resetModel(seed) {
    if (singleton) { singleton.dispose(); singleton = null; }
    return getModel(seed);
  }

  function disposeModel(model) { if (model) model.dispose(); }

  /* ---------------- input validation ---------------- */
  function validateVector(vector) {
    if (!vector || typeof vector.length !== 'number') {
      throw new Error('Invalid observation: expected an array of 11 values');
    }
    if (vector.length !== ARCHITECTURE.input) {
      throw new Error('Invalid observation: expected 11 values, got ' + vector.length);
    }
    for (var i = 0; i < vector.length; i++) {
      var v = vector[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new Error('Invalid observation: value at index ' + i + ' is not a finite number (' + v + ')');
      }
      if (v !== 0 && v !== 1) {
        throw new Error('Invalid observation: value at index ' + i + ' must be 0 or 1, got ' + v);
      }
    }
    return true;
  }

  /* ---------------- inference ---------------- */
  function argmax(scores) { // deterministic: lowest index wins ties
    var best = 0;
    for (var i = 1; i < scores.length; i++) {
      if (scores[i] > scores[best]) best = i;
    }
    return best;
  }

  function checkScores(scores) {
    if (!scores || scores.length !== ARCHITECTURE.output) {
      throw new Error('Invalid model output: expected 3 scores');
    }
    for (var i = 0; i < scores.length; i++) {
      if (!Number.isFinite(scores[i])) {
        throw new Error('Invalid model output: score at index ' + i + ' is not finite');
      }
    }
    return scores;
  }

  function predictWith(model, vector) {
    validateVector(vector);
    var scores = tf.tidy(function () {
      var input = tf.tensor2d([Array.prototype.slice.call(vector)]);
      return Array.prototype.slice.call(model.predict(input).dataSync());
    });
    checkScores(scores);
    return { scores: scores, action: argmax(scores) };
  }

  // Full forward pass exposing hidden activations (for the brain visualizer).
  // Runs the same layer applies in one tidy block; returned arrays are plain
  // copies and every temporary tensor is disposed on exit.
  function predictDetailed(model, vector) {
    validateVector(vector);
    var out = tf.tidy(function () {
      var x = tf.tensor2d([Array.prototype.slice.call(vector)]);
      var h1 = model.layers[0].apply(x, { training: false });
      var h2 = model.layers[1].apply(h1, { training: false });
      var s = model.layers[2].apply(h2, { training: false });
      return {
        h1: Array.prototype.slice.call(h1.dataSync()),
        h2: Array.prototype.slice.call(h2.dataSync()),
        scores: Array.prototype.slice.call(s.dataSync())
      };
    });
    checkScores(out.scores);
    out.action = argmax(out.scores);
    return out;
  }

  /* ---------------- action -> absolute heading ---------------- */
  // Relative actions only: STRAIGHT keeps heading, LEFT/RIGHT rotate it.
  // No action can produce the opposite heading (no 180-degree turns).
  function applyAction(heading, actionIdx) {
    if (actionIdx === ACTIONS.STRAIGHT) return { x: heading.x, y: heading.y };
    if (actionIdx === ACTIONS.LEFT) return Obs.rotateLeft(heading);
    if (actionIdx === ACTIONS.RIGHT) return Obs.rotateRight(heading);
    throw new Error('Invalid action index: ' + actionIdx + ' (expected 0, 1 or 2)');
  }

  // The clean AI interface: game state -> Phase 2 observation -> scores
  // -> chosen action + resulting absolute direction. Does not move the
  // snake; the caller applies `direction` via the normal engine queue.
  function decide(game, model) {
    var m = model || getModel();
    var observation = Obs.getObservation(game);
    var detailed = predictDetailed(m, observation.vector);
    var action = detailed.action;
    return {
      observation: observation,
      scores: detailed.scores,
      action: action,
      actionName: ACTION_NAMES[action],
      direction: applyAction(game.direction, action),
      activations: { h1: detailed.h1, h2: detailed.h2 }
    };
  }

  /* ---------------- weights export (visualization) ---------------- */
  // Plain-array copy of the model's ACTUAL weights, row-major in
  // [input][output] layout: w1[i*64+j] connects input i -> hidden1 j.
  function getWeightsData(model) {
    var m = model || getModel();
    var layers = m.layers.map(function (l) {
      var w = l.getWeights();
      return {
        kernel: Array.prototype.slice.call(w[0].dataSync()),
        bias: Array.prototype.slice.call(w[1].dataSync()),
        shape: w[0].shape.slice()
      };
    });
    return {
      w1: layers[0].kernel, b1: layers[0].bias,
      w2: layers[1].kernel, b2: layers[1].bias,
      w3: layers[2].kernel, b3: layers[2].bias,
      shapes: layers.map(function (l) { return l.shape; })
    };
  }

  /* ---------------- episode performance rates (graph) ---------------- */
  // Initial benchmark: success = >= 5 apples before death. Rates are
  // computed over the latest 50 completed episodes (all if fewer).
  // Pure function over recorded apple counts — invents nothing.
  var EPISODE_WINDOW = 50;
  var EPISODE_SUCCESS_APPLES = 5;
  function episodeSuccess(apples) { return apples >= EPISODE_SUCCESS_APPLES; }
  function computeEpisodeRates(episodes) {
    var list = (episodes || []).map(function (e) {
      return typeof e === 'number' ? e : e.apples;
    });
    var start = Math.max(0, list.length - EPISODE_WINDOW);
    var win = list.slice(start);
    var succ = 0, successRates = [], failureRates = [];
    win.forEach(function (a, i) {
      if (episodeSuccess(a)) succ++;
      var total = i + 1;
      successRates.push((succ / total) * 100);
      failureRates.push(((total - succ) / total) * 100);
    });
    return {
      startIndex: start, count: list.length, windowCount: win.length,
      successes: succ, successRates: successRates, failureRates: failureRates
    };
  }

  var api = {
    ARCHITECTURE: ARCHITECTURE,
    ACTION_NAMES: ACTION_NAMES,
    ACTIONS: ACTIONS,
    DEFAULT_SEED: DEFAULT_SEED,
    init: init,
    createModel: createModel,
    getModel: getModel,
    getModelIfReady: getModelIfReady,
    resetModel: resetModel,
    disposeModel: disposeModel,
    validateVector: validateVector,
    argmax: argmax,
    predictWith: predictWith,
    predictDetailed: predictDetailed,
    applyAction: applyAction,
    decide: decide,
    getWeightsData: getWeightsData,
    EPISODE_WINDOW: EPISODE_WINDOW,
    EPISODE_SUCCESS_APPLES: EPISODE_SUCCESS_APPLES,
    episodeSuccess: episodeSuccess,
    computeEpisodeRates: computeEpisodeRates
  };

  global.SnakeBrain = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
