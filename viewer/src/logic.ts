/** Pure functions behind the viewer. No DOM, so they run under Node for testing. */
import type { ViewerData } from "./types.js";

export const SIDE = 8;

/** Names offered in the picker: digits first, then each point set. */
export function modes(data: ViewerData): string[] {
  return ["digits", ...Object.keys(data.points)];
}

export function frameCount(data: ViewerData, mode: string): number {
  if (mode === "digits") return data.digits.frames.length;
  const set = data.points[mode];
  if (!set) throw new Error(`unknown mode ${mode}`);
  return set.trajectory.length;
}

/** Pixel value in [-1, 1] (values outside are clamped) to a grey level 0..255, with +1 as black ink on white. */
export function shade(value: number): number {
  const clamped = Math.max(-1, Math.min(1, value));
  return Math.round(((1 - clamped) / 2) * 255);
}

export function greyHex(level: number): string {
  const h = level.toString(16).padStart(2, "0");
  return `#${h}${h}${h}`;
}

/** Map a data coordinate in [-range, range] to pixels in [0, size]; y is flipped so up is up. */
export function toScreen(point: number[], size: number, range = 2): [number, number] {
  return [((point[0] + range) / (2 * range)) * size, ((range - point[1]) / (2 * range)) * size];
}

/** Standard deviation of all values: about 1 for pure noise, lower once structure has formed. */
export function spread(values: number[]): number {
  if (values.length === 0) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length);
}

/** Share of pixel values already within the valid range [-1, 1] (with a little slack). */
export function inRange(values: number[], slack = 0.05): number {
  if (values.length === 0) return 0;
  return values.filter((v) => Math.abs(v) <= 1 + slack).length / values.length;
}

/** Mean distance from each point to its nearest true sample: how far the cloud still is from the data. */
export function meanNearest(points: number[][], truth: number[][]): number {
  if (points.length === 0 || truth.length === 0) return 0;
  let total = 0;
  for (const p of points) {
    let best = Infinity;
    for (const q of truth) best = Math.min(best, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2);
    total += Math.sqrt(best);
  }
  return total / points.length;
}

export function describe(data: ViewerData, mode: string, frame: number): string {
  const last = frameCount(data, mode) - 1;
  const where = frame === 0 ? "pure noise" : frame === last ? "finished sample" : `${Math.round((100 * frame) / last)}% of the way`;
  if (mode === "digits") {
    const values = data.digits.frames[frame].flat();
    return `Frame ${frame} of ${last} (${where}). ${Math.round(100 * inRange(values))}% of pixels are inside the valid range.`;
  }
  const set = data.points[mode];
  return `Frame ${frame} of ${last} (${where}). Mean distance to the nearest true sample: ${meanNearest(set.trajectory[frame], set.true).toFixed(3)}.`;
}

/** Check a data file before drawing, so a stale export fails loudly. */
export function validate(data: ViewerData): string[] {
  const problems: string[] = [];
  const d = data.digits;
  if (d.frames.length < 2) problems.push("digits: need at least two frames");
  d.frames.forEach((frame, i) => {
    if (frame.length !== d.labels.length) problems.push(`digits: frame ${i} has ${frame.length} digits, expected ${d.labels.length}`);
    if (frame.some((img) => img.length !== SIDE * SIDE)) problems.push(`digits: frame ${i} has an image that is not ${SIDE}x${SIDE}`);
  });
  for (const [name, set] of Object.entries(data.points)) {
    if (set.trajectory.length < 2) problems.push(`${name}: need at least two frames`);
    const n = set.trajectory[0]?.length ?? 0;
    if (set.trajectory.some((frame) => frame.length !== n)) problems.push(`${name}: frames have different numbers of points`);
    if (set.trajectory.some((frame) => frame.some((p) => p.length !== 2))) problems.push(`${name}: a point is not 2-D`);
    if (set.true.length === 0) problems.push(`${name}: no true samples`);
  }
  return problems;
}
