import type { ProjectedPoint } from '../types';

export type ProjectionMethod = 'pca';

export interface ProjectionResult {
  points: Array<{ x: number; y: number }>;
  explainedVariance: [number, number];
}

export interface CentroidProjector {
  method: ProjectionMethod;
  project(matrix: number[][]): ProjectionResult;
}

function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

function norm(v: number[]): number {
  return Math.sqrt(dot(v, v));
}

function normalize(v: number[]): number[] {
  const n = norm(v);
  if (n <= 1e-12) return new Array(v.length).fill(0);
  return v.map((value) => value / n);
}

function orthogonalize(v: number[], basis: number[][]): number[] {
  const out = [...v];
  for (const base of basis) {
    const projection = dot(out, base);
    for (let i = 0; i < out.length; i += 1) {
      out[i] -= projection * base[i];
    }
  }
  return out;
}

function centerMatrix(matrix: number[][]): { centered: number[][]; means: number[] } {
  const rowCount = matrix.length;
  const colCount = matrix[0]?.length ?? 0;
  const means = new Array<number>(colCount).fill(0);

  for (const row of matrix) {
    for (let c = 0; c < colCount; c += 1) {
      means[c] += row[c] ?? 0;
    }
  }
  for (let c = 0; c < colCount; c += 1) {
    means[c] /= Math.max(1, rowCount);
  }

  const centered = matrix.map((row) => row.map((value, idx) => value - means[idx]));
  return { centered, means };
}

function covarianceMultiply(centered: number[][], v: number[]): number[] {
  const rows = centered.length;
  const cols = centered[0]?.length ?? 0;
  const temp = new Array<number>(rows).fill(0);

  for (let r = 0; r < rows; r += 1) {
    temp[r] = dot(centered[r], v);
  }

  const out = new Array<number>(cols).fill(0);
  for (let c = 0; c < cols; c += 1) {
    let sum = 0;
    for (let r = 0; r < rows; r += 1) {
      sum += centered[r][c] * temp[r];
    }
    out[c] = sum / Math.max(1, rows - 1);
  }

  return out;
}

function deterministicSeedVector(size: number, seed: number): number[] {
  const vector = new Array<number>(size).fill(0);
  for (let i = 0; i < size; i += 1) {
    vector[i] = Math.sin((i + 1) * (seed + 1.31)) + Math.cos((i + 3) * (seed + 0.73));
  }
  return normalize(vector);
}

function variance(values: number[]): number {
  if (values.length <= 1) return 0;
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  let sumSq = 0;
  for (const value of values) {
    const delta = value - mean;
    sumSq += delta * delta;
  }
  return sumSq / (values.length - 1);
}

export const pcaProjector: CentroidProjector = {
  method: 'pca',
  project(matrix: number[][]): ProjectionResult {
    if (matrix.length === 0 || (matrix[0]?.length ?? 0) === 0) {
      return { points: [], explainedVariance: [0, 0] };
    }

    const { centered } = centerMatrix(matrix);
    const dims = centered[0].length;
    const components: number[][] = [];

    for (let componentIndex = 0; componentIndex < 2; componentIndex += 1) {
      let vector = deterministicSeedVector(dims, componentIndex + 1);

      for (let iter = 0; iter < 80; iter += 1) {
        let next = covarianceMultiply(centered, vector);
        next = orthogonalize(next, components);
        next = normalize(next);

        const drift = norm(next.map((value, i) => value - vector[i]));
        vector = next;
        if (drift < 1e-7) break;
      }

      if (norm(vector) > 1e-8) {
        components.push(vector);
      }
    }

    while (components.length < 2) {
      components.push(new Array<number>(dims).fill(0));
    }

    const axis1 = components[0];
    const axis2 = components[1];

    const xs = centered.map((row) => dot(row, axis1));
    const ys = centered.map((row) => dot(row, axis2));

    const varianceX = variance(xs);
    const varianceY = variance(ys);
    const totalVariance = Math.max(1e-12, varianceX + varianceY);

    const points = xs.map((x, idx) => ({ x, y: ys[idx] }));
    return {
      points,
      explainedVariance: [varianceX / totalVariance, varianceY / totalVariance],
    };
  },
};

// Keep this thin wrapper so a future UMAP projector can slot in without changing callers.
export function projectCentroids(
  centroidNodeIds: string[],
  centroidMatrix: number[][],
  projector: CentroidProjector = pcaProjector,
): ProjectedPoint[] {
  const result = projector.project(centroidMatrix);
  return centroidNodeIds.map((nodeId, idx) => {
    const point = result.points[idx] ?? { x: 0, y: 0 };
    return {
      nodeId,
      x: point.x,
      y: point.y,
    };
  });
}
