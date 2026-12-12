import assert from "node:assert/strict";
import { test } from "node:test";
import { describe, frameCount, greyHex, inRange, meanNearest, modes, shade, spread, toScreen, validate } from "../src/logic.js";
import type { ViewerData } from "../src/types.js";

function image(value: number): number[] {
  return Array.from({ length: 64 }, () => value);
}

function data(): ViewerData {
  return {
    digits: { labels: [3, 7], frames: [[image(1.8), image(-1.6)], [image(0.5), image(-1.2)], [image(1), image(-1)]] },
    points: { rings: { trajectory: [[[2, 2], [-2, 0]], [[1, 0], [0, 1]]], true: [[1, 0], [0, 1], [-1, 0]] } },
  };
}

test("modes list digits first and frame counts follow the data", () => {
  assert.deepEqual(modes(data()), ["digits", "rings"]);
  assert.equal(frameCount(data(), "digits"), 3);
  assert.equal(frameCount(data(), "rings"), 2);
  assert.throws(() => frameCount(data(), "spiral"), /unknown mode/);
});

test("shade maps +1 to black ink, -1 to white, and clamps", () => {
  assert.equal(shade(1), 0);
  assert.equal(shade(-1), 255);
  assert.equal(shade(0), 128);
  assert.equal(shade(5), 0);
  assert.equal(shade(-5), 255);
  assert.equal(greyHex(0), "#000000");
  assert.equal(greyHex(255), "#ffffff");
  assert.equal(greyHex(10), "#0a0a0a");
});

test("toScreen centres the origin and flips y", () => {
  assert.deepEqual(toScreen([0, 0], 100), [50, 50]);
  assert.deepEqual(toScreen([-2, 2], 100), [0, 0]);
  assert.deepEqual(toScreen([2, -2], 100), [100, 100]);
  assert.deepEqual(toScreen([1, 0], 100, 1), [100, 50]);
});

test("spread and inRange", () => {
  assert.equal(spread([]), 0);
  assert.equal(spread([2, 2, 2]), 0);
  assert.ok(Math.abs(spread([-1, 1]) - 1) < 1e-12);
  assert.equal(inRange([]), 0);
  assert.equal(inRange([0, 1, 1.04, 1.2, -3]), 0.6);
});

test("meanNearest is zero on the data and positive away from it", () => {
  const d = data().points.rings;
  assert.equal(meanNearest(d.trajectory[1], d.true), 0);
  assert.ok(Math.abs(meanNearest([[2, 0]], d.true) - 1) < 1e-12);
  assert.ok(meanNearest(d.trajectory[0], d.true) > 0.9);
  assert.equal(meanNearest([], d.true), 0);
});

test("describe names the ends and reports progress", () => {
  assert.match(describe(data(), "digits", 0), /^Frame 0 of 2 \(pure noise\)\. 0% of pixels/);
  assert.match(describe(data(), "digits", 1), /50% of the way\)\. 50% of pixels/);
  assert.match(describe(data(), "digits", 2), /finished sample\)\. 100% of pixels/);
  assert.match(describe(data(), "rings", 1), /nearest true sample: 0\.000\.$/);
});

test("validate accepts good data and names each problem", () => {
  assert.deepEqual(validate(data()), []);
  const bad = data();
  bad.digits.frames[1] = [image(0)];
  bad.digits.frames[2][0] = [0, 0, 0];
  bad.points.rings.trajectory[1] = [[1, 0, 0]];
  bad.points.rings.true = [];
  bad.points.moons = { trajectory: [[[0, 0]]], true: [[0, 0]] };
  const problems = validate(bad).join("\n");
  for (const expected of ["frame 1 has 1 digits, expected 2", "not 8x8", "different numbers of points", "not 2-D", "rings: no true samples", "moons: need at least two frames"]) {
    assert.ok(problems.includes(expected), `missing: ${expected}\n${problems}`);
  }
});
