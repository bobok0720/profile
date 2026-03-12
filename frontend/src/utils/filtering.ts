import type { FilterState, KBNode } from '../types';

export interface FilterSets {
  passFilterIds: Set<string>;
  treeVisibleIds: Set<string>;
}

export function nodePassesFilters(node: KBNode, filterState: FilterState): boolean {
  if (node.level < filterState.levelMin || node.level > filterState.levelMax) return false;
  if (node.cohesionScore < filterState.cohesionMin) return false;
  if (node.chunkCount < filterState.minChunkCount) return false;

  if (filterState.nodeType === 'leaf' && !node.isLeaf) return false;
  if (filterState.nodeType === 'internal' && node.isLeaf) return false;
  return true;
}

export function computeFilterSets(
  nodes: KBNode[],
  filterState: FilterState,
  parentById: Record<string, string | null>,
  rootId: string,
  selectedId: string | null,
): FilterSets {
  const passFilterIds = new Set<string>();

  for (const node of nodes) {
    if (nodePassesFilters(node, filterState)) {
      passFilterIds.add(node.nodeId);
    }
  }

  const treeVisibleIds = new Set<string>();
  treeVisibleIds.add(rootId);

  const includeAncestors = (nodeId: string): void => {
    let current: string | null = nodeId;
    const seen = new Set<string>();

    while (current && !seen.has(current)) {
      treeVisibleIds.add(current);
      seen.add(current);
      current = parentById[current] ?? null;
    }
  };

  for (const nodeId of passFilterIds) {
    includeAncestors(nodeId);
  }

  if (selectedId) {
    includeAncestors(selectedId);
    treeVisibleIds.add(selectedId);
  }

  return { passFilterIds, treeVisibleIds };
}
