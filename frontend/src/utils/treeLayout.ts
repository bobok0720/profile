import { hierarchy, tree } from 'd3-hierarchy';
import type { KBNode } from '../types';

interface TreeDatum {
  id: string;
  hiddenChildCount: number;
  children?: TreeDatum[];
}

export interface TreeLayoutNode {
  id: string;
  x: number;
  y: number;
  hiddenChildCount: number;
}

export interface TreeLayoutLink {
  sourceId: string;
  targetId: string;
}

export interface TreeLayoutResult {
  nodes: TreeLayoutNode[];
  links: TreeLayoutLink[];
}

function buildVisibleTree(
  nodeId: string,
  childrenById: Record<string, string[]>,
  treeVisibleIds: Set<string>,
  expandedIds: Set<string>,
): TreeDatum | null {
  if (!treeVisibleIds.has(nodeId)) return null;

  const visibleChildren = (childrenById[nodeId] ?? []).filter((id) => treeVisibleIds.has(id));
  const canExpand = visibleChildren.length > 0;
  const shouldExpand = canExpand && expandedIds.has(nodeId);

  const nextChildren = shouldExpand
    ? visibleChildren
        .map((childId) => buildVisibleTree(childId, childrenById, treeVisibleIds, expandedIds))
        .filter((child): child is TreeDatum => child !== null)
    : undefined;

  return {
    id: nodeId,
    hiddenChildCount: shouldExpand ? 0 : visibleChildren.length,
    children: nextChildren,
  };
}

export function computeTreeLayout(
  rootId: string,
  childrenById: Record<string, string[]>,
  treeVisibleIds: Set<string>,
  expandedIds: Set<string>,
  options?: { siblingGap?: number; levelGap?: number },
): TreeLayoutResult {
  const rootDatum = buildVisibleTree(rootId, childrenById, treeVisibleIds, expandedIds);
  if (!rootDatum) return { nodes: [], links: [] };

  const siblingGap = options?.siblingGap ?? 74;
  const levelGap = options?.levelGap ?? 185;

  const root = hierarchy<TreeDatum>(rootDatum);
  tree<TreeDatum>().nodeSize([siblingGap, levelGap])(root);

  const minX = Math.min(...root.descendants().map((node) => node.x ?? 0));
  const minY = Math.min(...root.descendants().map((node) => node.y ?? 0));

  const nodes: TreeLayoutNode[] = root.descendants().map((node) => ({
    id: node.data.id,
    x: (node.y ?? 0) - minY,
    y: (node.x ?? 0) - minX,
    hiddenChildCount: node.data.hiddenChildCount,
  }));

  const links: TreeLayoutLink[] = root.links().map((link) => ({
    sourceId: link.source.data.id,
    targetId: link.target.data.id,
  }));

  return { nodes, links };
}

export function gatherMetrics(nodes: KBNode[]): {
  minChunk: number;
  maxChunk: number;
  minDoc: number;
  maxDoc: number;
} {
  let minChunk = Number.POSITIVE_INFINITY;
  let maxChunk = Number.NEGATIVE_INFINITY;
  let minDoc = Number.POSITIVE_INFINITY;
  let maxDoc = Number.NEGATIVE_INFINITY;

  for (const node of nodes) {
    minChunk = Math.min(minChunk, node.chunkCount);
    maxChunk = Math.max(maxChunk, node.chunkCount);
    minDoc = Math.min(minDoc, node.docCount);
    maxDoc = Math.max(maxDoc, node.docCount);
  }

  if (!Number.isFinite(minChunk)) {
    minChunk = 0;
    maxChunk = 0;
    minDoc = 0;
    maxDoc = 0;
  }

  return { minChunk, maxChunk, minDoc, maxDoc };
}
