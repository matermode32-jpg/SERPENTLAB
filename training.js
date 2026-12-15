/*
 * Phase 4 — Deep Q-Network training for the Snake agent.
 *
 * Two networks, identical 11->64->32->3 architecture (brain.js):
 *   ONLINE  selects actions, receives gradient updates (Adam, Huber).
 *   TARGET  estimates future Q-values, never trained directly; it is
 *           overwritten with the online weights every 500 gradient
 *           updates (initially copied at creation).
 * The online network IS the Phase 3 singleton model (Brain.getModel()),
 * recompiled here with an optimizer — there is no third network, and
 * AI preview therefore uses the trained online policy after training.
 *
 * Environment = the unmodified Phase 1 engine (snake.js), senses =
 * the unmodified Phase 2 observation (observation.js), actions =
 * heading-relative STRAIGHT/LEFT/RIGHT mapped via Brain.applyAction
 * and applied through the normal SnakeLogic queue — identical in
 * keyboard, preview, and training modes. This module owns learning
 * only: replay buffer, epsilon schedule, rewards, gradient steps,
 * target sync, episode records, checkpoints, evaluation.
 *
 * Browser: window.SnakeTraining (load after brain.js).
 * Node: require('./training.js').
 */
(function (global) {
  'use strict';

  var tf = (typeof module !== 'undefined' && module.exports)
    ? require('@tensorflow/tfjs')
    : global.tf;
  var Brain = (typeof module !== 'undefined' && module.exports)
    ? require('./brain.js')
    : global.SnakeBrain;
  var S = (typeof module !== 'undefined' && module.exports)
    ? require('./snake.js')
    : global.SnakeLogic;
  var Obs = (typeof module !== 'undefined' && module.exports)
    ? require('./observation.js')
    : global.SnakeObservation;

  var CONFIG = {
    gamma: 0.95,
    learningRate: 0.001,
    batchSize: 64,
    bufferCapacity: 10000,
    warmup: 500,
    epsilonStart: 1.0,
    epsilonMin: 0.05,
    epsilonDecay: 0.995,
    targetSyncEvery: 500,
    maxSteps: 2000,
    successApples: 5,
    rewards: { apple: 10, fifthApple: 30, death: -10, step: -0.01 }
  };

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------------- experience replay ---------------- */
  function createReplayBuffer(capacity, rng) {
    var data = [];
    return {
      capacity: capacity,
      get size() { return data.length; },
      push: function (exp) {
        data.push({
          state: exp.state.slice(),           // copies — never references
          action: exp.action,
          reward: exp.reward,
          nextState: exp.nextState.slice(),
          done: !!exp.done
        });
        if (data.length > capacity) data.shift();
      },
      last: function () { return data.length ? data[data.length - 1] : null; },
      sample: function (n) {
        var out = [];
        var m = Math.min(n, data.length);
        // Partial Fisher–Yates: uniform sample without replacement.
        var idx = data.map(function (_, i) { return i; });
        for (var i = 0; i < m; i++) {
          var j = i + Math.floor(rng() * (idx.length - i));
          var tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
          var e = data[idx[i]];
          out.push({
            state: e.state.slice(), action: e.action, reward: e.reward,
            nextState: e.nextState.slice(), done: e.done
          });
        }
        return out;
      },
      _data: data // exposed for tests/inspection
    };
  }

  /* ---------------- DQN core ---------------- */
  function computeTargetQ(reward, done, nextQValues, gamma) {
    if (done) return reward;
    var maxQ = -Infinity;
    for (var i = 0; i < nextQValues.length; i++) {
      if (nextQValues[i] > maxQ) maxQ = nextQValues[i];
    }
    return reward + gamma * maxQ;
  }

  function copyWeights(from, to) {
    var wd = Brain.getWeightsData(from);
    var kernels = [wd.w1, wd.w2, wd.w3];
    var biases = [wd.b1, wd.b2, wd.b3];
    to.layers.forEach(function (layer, i) {
      layer.setWeights([tf.tensor(kernels[i], wd.shapes[i]), tf.tensor1d(biases[i])]);
    });
  }

  function syncTarget(dqn) {
    copyWeights(dqn.online, dqn.target);
    dqn.syncCount++;
    dqn.lastSyncAtUpdate = dqn.gradientUpdates;
  }

  function createDQN(seed) {
    var online = Brain.getModel(seed); // Phase 3 singleton, reused
    online.compile({ optimizer: tf.train.adam(CONFIG.learningRate), loss: tf.losses.huberLoss });
    var target = Brain.createModel((seed == null ? Brain.DEFAULT_SEED : seed) + 999);
    copyWeights(online, target); // initial synchronization
    return {
      online: online,
      target: target,
      config: Object.assign({}, CONFIG, { rewards: Object.assign({}, CONFIG.rewards) }),
      buffer: createReplayBuffer(CONFIG.bufferCapacity, mulberry32((seed == null ? 7 : seed) + 4242)),
      rng: mulberry32((seed == null ? 7 : seed) + 777),
      epsilon: CONFIG.epsilonStart,
      gradientUpdates: 0,
      syncCount: 1, // the initial copy above counts as the first sync
      lastSyncAtUpdate: 0,
      lastLoss: null,
      episodes: [], // {apples, steps, reward, success, reason}
      bestScore: 0
    };
  }

  function decayEpsilon(dqn) {
    dqn.epsilon = Math.max(dqn.config.epsilonMin, dqn.epsilon * dqn.config.epsilonDecay);
    return dqn.epsilon;
  }

  // Greedy choice for a given score row (deterministic argmax via Brain).
  function pickAction(dqn, scores, exploitOnly) {
    if (!exploitOnly && dqn.rng() < dqn.epsilon) {
      return { action: Math.floor(dqn.rng() * 3), explored: true };
    }
    return { action: Brain.argmax(scores), explored: false };
  }

  function selectAction(dqn, vector, exploitOnly) {
    var scores = Brain.predictWith(dqn.online, vector).scores;
    var pick = pickAction(dqn, scores, exploitOnly);
    return { action: pick.action, explored: pick.explored, scores: scores };
  }

  async function trainStep(dqn) {
    if (dqn.buffer.size < dqn.config.warmup) return { trained: false, reason: 'warmup' };
    var batch = dqn.buffer.sample(dqn.config.batchSize);
    var states = batch.map(function (e) { return e.state; });
    var nextStates = batch.map(function (e) { return e.nextState; });

    var nextQAll = tf.tidy(function () {
      return Array.prototype.slice.call(dqn.target.predict(tf.tensor2d(nextStates)).dataSync());
    });
    var currentQAll = tf.tidy(function () {
      return Array.prototype.slice.call(dqn.online.predict(tf.tensor2d(states)).dataSync());
    });

    var targets = batch.map(function (e, i) {
      var row = [
        currentQAll[i * 3], currentQAll[i * 3 + 1], currentQAll[i * 3 + 2]
      ];
      var nextRow = [
        nextQAll[i * 3], nextQAll[i * 3 + 1], nextQAll[i * 3 + 2]
      ];
      row[e.action] = computeTargetQ(e.reward, e.done, nextRow, dqn.config.gamma);
      return row;
    });

    var xs = tf.tensor2d(states);
    var ys = tf.tensor2d(targets);
    var loss = null;
    try {
      var hist = await dqn.online.fit(xs, ys, {
        batchSize: dqn.config.batchSize, epochs: 1, shuffle: false, verbose: 0
      });
      loss = hist.history.loss[0];
    } finally {
      xs.dispose();
      ys.dispose();
    }
    if (!Number.isFinite(loss)) throw new Error('Non-finite training loss: ' + loss);
    dqn.gradientUpdates++;
    dqn.lastLoss = loss;
    if (dqn.gradientUpdates % dqn.config.targetSyncEvery === 0) syncTarget(dqn);
    return { trained: true, loss: loss };
  }

  /* ---------------- trainer (episode driver) ---------------- */
  function createTrainer(seed) {
    var dqn = createDQN(seed);
    var trainer = {
      dqn: dqn,
      game: null,
      ep: null,
      lastDecision: null,
      startEpisode: function (gameRng) {
        trainer.game = S.createGame(gameRng);
        S.start(trainer.game); // engine only steps while playing
        trainer.ep = { apples: 0, steps: 0, totalReward: 0, done: false, reason: null };
        trainer.lastDecision = null;
      },
      stepOnce: function () {
        var game = trainer.game, ep = trainer.ep, cfg = dqn.config;
        var obs = Obs.getObservation(game);
        var det = Brain.predictDetailed(dqn.online, obs.vector);
        var pick = pickAction(dqn, det.scores, false);
        var dir = Brain.applyAction(game.direction, pick.action);
        var decision = {
          observation: obs,
          scores: det.scores,
          action: pick.action,
          actionName: Brain.ACTION_NAMES[pick.action],
          direction: dir,
          activations: { h1: det.h1, h2: det.h2 },
          explored: pick.explored
        };
        trainer.lastDecision = decision;
        S.queueDirection(game, dir.x, dir.y);
        var ev = S.step(game);
        ep.steps++;

        var reward = cfg.rewards.step, done = false, reason = null;
        if (ev.died) {
          reward = cfg.rewards.death; done = true; reason = 'death';
        } else if (ev.ate) {
          reward = (game.score === cfg.successApples) ? cfg.rewards.fifthApple : cfg.rewards.apple;
        }
        if (!done && game.score >= cfg.successApples) { done = true; reason = 'success'; }
        if (!done && ep.steps >= cfg.maxSteps) { done = true; reason = 'timeout'; }
        if (ev.won && !done) { done = true; reason = 'success'; }

        var nextObs = Obs.getObservation(game);
        dqn.buffer.push({
          state: obs.vector, action: pick.action, reward: reward,
          nextState: nextObs.vector, done: done
        });
        ep.totalReward += reward;
        ep.apples = game.score;

        if (done) {
          ep.done = true;
          ep.reason = reason;
          var rec = {
            apples: ep.apples, steps: ep.steps, reward: ep.totalReward,
            success: reason === 'success', reason: reason
          };
          dqn.episodes.push(rec);
          if (ep.apples > dqn.bestScore) dqn.bestScore = ep.apples;
          decayEpsilon(dqn);
          return { done: true, reason: reason, reward: reward, episode: rec, decision: decision, ev: ev };
        }
        return { done: false, reason: null, reward: reward, episode: null, decision: decision, ev: ev };
      },
      trainOnce: function () { return trainStep(dqn); }
    };
    return trainer;
  }

  /* ---------------- checkpointing ---------------- */
  function serialize(dqn) {
    return {
      version: 1,
      config: dqn.config,
      epsilon: dqn.epsilon,
      gradientUpdates: dqn.gradientUpdates,
      syncCount: dqn.syncCount,
      lastSyncAtUpdate: dqn.lastSyncAtUpdate,
      lastLoss: dqn.lastLoss,
      episodes: dqn.episodes,
      bestScore: dqn.bestScore,
      online: Brain.getWeightsData(dqn.online),
      target: Brain.getWeightsData(dqn.target)
    };
  }

  function applyWeights(model, wd) {
    var kernels = [wd.w1, wd.w2, wd.w3];
    var biases = [wd.b1, wd.b2, wd.b3];
    model.layers.forEach(function (layer, i) {
      layer.setWeights([tf.tensor(kernels[i], wd.shapes[i]), tf.tensor1d(biases[i])]);
    });
  }

  function applyCheckpoint(dqn, data) {
    if (!data || !data.online || !data.target) {
      throw new Error('Invalid checkpoint: missing online/target weights');
    }
    applyWeights(dqn.online, data.online);
    applyWeights(dqn.target, data.target);
    if (data.config) dqn.config = Object.assign({}, CONFIG, data.config, { rewards: Object.assign({}, CONFIG.rewards, data.config.rewards || {}) });
    dqn.epsilon = data.epsilon;
    dqn.gradientUpdates = data.gradientUpdates;
    dqn.syncCount = data.syncCount;
    dqn.lastSyncAtUpdate = data.lastSyncAtUpdate || 0;
    dqn.lastLoss = data.lastLoss != null ? data.lastLoss : null;
    dqn.episodes = Array.isArray(data.episodes) ? data.episodes : [];
    dqn.bestScore = data.bestScore || 0;
    return dqn;
  }

  /* ---------------- greedy evaluation (no learning, no recording) ---------------- */
  function evaluateModel(model, seedStart, episodes, config) {
    var cfg = Object.assign({}, CONFIG, { rewards: Object.assign({}, CONFIG.rewards) }, config || {});
    var successes = 0, totalApples = 0, totalSteps = 0, totalReward = 0;
    var terminations = { wall: 0, self: 0, success: 0, timeout: 0 };
    var applesList = [], stepsList = [];
    for (var e = 0; e < episodes; e++) {
      var g = S.createGame(mulberry32(seedStart + e));
      S.start(g); // a STRAIGHT first action queues nothing; start explicitly
      var steps = 0, done = false, rewardSum = 0, reason = null;
      while (!done && steps < cfg.maxSteps) {
        var obs = Obs.getObservation(g);
        var action = Brain.predictWith(model, obs.vector).action; // greedy, epsilon = 0
        var dir = Brain.applyAction(g.direction, action);
        S.queueDirection(g, dir.x, dir.y);
        var ev = S.step(g);
        steps++;
        var r = cfg.rewards.step;
        if (ev.died) {
          r = cfg.rewards.death; done = true;
          reason = (ev.reason === 'wall') ? 'wall' : 'self';
        } else if (ev.ate) {
          r = (g.score === cfg.successApples) ? cfg.rewards.fifthApple : cfg.rewards.apple;
          if (g.score >= cfg.successApples) { done = true; reason = 'success'; }
        }
        if (ev.won && !done) { done = true; reason = 'success'; }
        rewardSum += r;
      }
      if (!done) reason = 'timeout';
      if (g.score >= cfg.successApples) successes++;
      terminations[reason]++;
      applesList.push(g.score);
      stepsList.push(steps);
      totalApples += g.score;
      totalSteps += steps;
      totalReward += rewardSum;
    }
    return {
      episodes: episodes,
      successes: successes,
      successRate: (successes / episodes) * 100,
      avgApples: totalApples / episodes,
      avgSteps: totalSteps / episodes,
      avgScore: totalApples / episodes,
      avgReward: totalReward / episodes,
      terminations: terminations,
      applesList: applesList,
      stepsList: stepsList
    };
  }

  // Reset learning statistics/state (weights kept; caller syncs target).
  function resetDqnState(dqn) {
    dqn.buffer = createReplayBuffer(dqn.config.bufferCapacity, dqn.rng);
    dqn.epsilon = dqn.config.epsilonStart;
    dqn.gradientUpdates = 0;
    dqn.lastLoss = null;
    dqn.episodes = [];
    dqn.bestScore = 0;
    syncTarget(dqn);
    dqn.syncCount = 1;
    dqn.lastSyncAtUpdate = 0;
    return dqn;
  }

  var api = {
    CONFIG: CONFIG,
    createReplayBuffer: createReplayBuffer,
    computeTargetQ: computeTargetQ,
    copyWeights: copyWeights,
    syncTarget: syncTarget,
    createDQN: createDQN,
    decayEpsilon: decayEpsilon,
    pickAction: pickAction,
    selectAction: selectAction,
    trainStep: trainStep,
    createTrainer: createTrainer,
    resetDqnState: resetDqnState,
    serialize: serialize,
    applyCheckpoint: applyCheckpoint,
    applyWeights: applyWeights,
    evaluateModel: evaluateModel
  };

  global.SnakeTraining = api;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
