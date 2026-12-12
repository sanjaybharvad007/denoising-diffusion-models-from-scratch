/** Shape of results/viewer_data.json, written by diffusion/report/__init__.py. */
export interface DigitTrajectory {
  /** Requested class of each digit. */
  labels: number[];
  /** [frames][digits][64]: pixel values, roughly in [-2, 2] early on and [-1, 1] at the end. Frame 0 is pure noise. */
  frames: number[][][];
}

export interface PointTrajectory {
  /** [frames][points][2]. Frame 0 is pure noise. */
  trajectory: number[][][];
  /** True samples from the target distribution, for comparison. */
  true: number[][];
}

export interface ViewerData {
  digits: DigitTrajectory;
  points: Record<string, PointTrajectory>;
}
