/** Draws the viewer: one slider from pure noise to the finished sample. */
import { describe, frameCount, greyHex, modes, shade, SIDE, toScreen, validate } from "./logic.js";
import type { ViewerData } from "./types.js";

const SVG = "http://www.w3.org/2000/svg";
const NAMES: Record<string, string> = {
  digits: "Handwritten digits (one per class)", moons: "Two moons", rings: "Two rings", gaussians: "Eight Gaussians", checkerboard: "Checkerboard",
};

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text?: string): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}

function byId<T extends Element>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing #${id}`);
  return node as unknown as T;
}

function drawDigits(svg: SVGSVGElement, data: ViewerData, frame: number): void {
  const cell = 9, gap = 10, tile = SIDE * cell;
  const digits = data.digits.frames[frame];
  svg.setAttribute("viewBox", `0 0 ${digits.length * (tile + gap) + gap} ${tile + 2 * gap + 16}`);
  svg.replaceChildren();
  digits.forEach((img, d) => {
    const x0 = gap + d * (tile + gap);
    img.forEach((value, i) => {
      svg.append(el("rect", { x: x0 + (i % SIDE) * cell, y: gap + Math.floor(i / SIDE) * cell, width: cell + 0.5, height: cell + 0.5, fill: greyHex(shade(value)) }));
    });
    svg.append(el("rect", { x: x0, y: gap, width: tile, height: tile, class: "frame" }));
    svg.append(el("text", { x: x0 + tile / 2, y: gap + tile + 14, class: "label", "text-anchor": "middle" }, `asked for ${data.digits.labels[d]}`));
  });
}

function drawPoints(svg: SVGSVGElement, data: ViewerData, mode: string, frame: number): void {
  const size = 360, gap = 20;
  const set = data.points[mode];
  svg.setAttribute("viewBox", `0 0 ${2 * size + 3 * gap} ${size + 2 * gap + 16}`);
  svg.replaceChildren();
  const panels: [number[][], string, string][] = [[set.trajectory[frame], "generated", "dot"], [set.true, "true samples", "dot truth"]];
  panels.forEach(([points, label, cls], i) => {
    const x0 = gap + i * (size + gap);
    svg.append(el("rect", { x: x0, y: gap, width: size, height: size, class: "frame" }));
    for (const p of points) {
      const [x, y] = toScreen(p, size, 2.2);
      if (x < 0 || x > size || y < 0 || y > size) continue;
      svg.append(el("circle", { cx: x0 + x, cy: gap + y, r: 1.8, class: cls }));
    }
    svg.append(el("text", { x: x0 + size / 2, y: gap + size + 14, class: "label", "text-anchor": "middle" }, label));
  });
}

async function start(): Promise<void> {
  const data = (await (await fetch("data.json")).json()) as ViewerData;
  const problems = validate(data);
  if (problems.length) throw new Error(`data.json is not usable: ${problems.join("; ")}`);
  const picker = byId<HTMLSelectElement>("mode");
  const slider = byId<HTMLInputElement>("slider");
  const svg = byId<SVGSVGElement>("stage");
  for (const mode of modes(data)) picker.append(new Option(NAMES[mode] ?? mode, mode));
  const show = (): void => {
    const mode = picker.value;
    slider.max = String(frameCount(data, mode) - 1);
    const frame = Math.min(Number(slider.value), frameCount(data, mode) - 1);
    if (mode === "digits") drawDigits(svg, data, frame);
    else drawPoints(svg, data, mode, frame);
    byId<HTMLElement>("status").textContent = describe(data, mode, frame);
  };
  picker.addEventListener("change", () => { slider.value = "0"; show(); });
  slider.addEventListener("input", show);
  show();
}

start().catch((error: unknown) => {
  byId<HTMLElement>("status").textContent = `Could not load the viewer: ${error instanceof Error ? error.message : String(error)}`;
});
