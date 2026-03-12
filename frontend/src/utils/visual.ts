import type { KBNode } from '../types';

const LEVEL_COLORS = ['#0B6E4F', '#2E8B57', '#5A9367', '#7CA982', '#A4C3A2', '#CFE1B9'];

export function getLevelColor(level: number): string {
  // Primary color encoding hook: swap palette or add interpolation here.
  return LEVEL_COLORS[Math.max(0, Math.min(LEVEL_COLORS.length - 1, level))] ?? LEVEL_COLORS[0];
}

export function nodeSizeFromChunkCount(node: KBNode, minChunk: number, maxChunk: number): number {
  // Chunk count -> visual prominence. Tune the returned range for denser/sparser trees.
  const safeMin = Math.min(minChunk, maxChunk);
  const safeMax = Math.max(minChunk, maxChunk);
  if (safeMax === safeMin) return 42;

  const ratio = (node.chunkCount - safeMin) / (safeMax - safeMin);
  return Math.round(28 + Math.max(0, Math.min(1, ratio)) * 30);
}

export function cohesionStrokeWidth(cohesion: number): number {
  return 1.2 + Math.max(0, Math.min(1, cohesion)) * 3;
}

export function docCountTone(docCount: number, minDoc: number, maxDoc: number): string {
  if (maxDoc <= minDoc) return '#1E2A22';
  const ratio = (docCount - minDoc) / (maxDoc - minDoc);
  const alpha = 0.35 + Math.max(0, Math.min(1, ratio)) * 0.55;
  return `rgba(30, 42, 34, ${alpha.toFixed(3)})`;
}
