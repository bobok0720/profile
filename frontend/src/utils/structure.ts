import type { ChildClusterBreakdown, KBNode, NodeStructureStats } from '../types';

const EMPTY_STATS: NodeStructureStats = {
  directChildNodeCount: 0,
  directChildChunkCount: 0,
  descendantNodeCount: 0,
  descendantChunkCount: 0,
  directChildNodeIds: [],
  directChildChunkIds: [],
  descendantNodeIds: [],
  descendantChunkIds: [],
};

export function computeNodeStructureStats(
  nodeId: string | null,
  nodeIndex: Record<string, KBNode>,
  childrenById: Record<string, string[]>,
): NodeStructureStats {
  if (!nodeId || !nodeIndex[nodeId]) {
    return EMPTY_STATS;
  }

  const node = nodeIndex[nodeId];
  const directChildNodeIds = [...(childrenById[nodeId] ?? [])];
  const directChildChunkIds = [...node.directChildChunkIds];

  const descendantNodeSet = new Set<string>();
  const descendantChunkSet = new Set<string>(directChildChunkIds);
  const stack = [...directChildNodeIds];

  while (stack.length > 0) {
    const currentId = stack.pop();
    if (!currentId || descendantNodeSet.has(currentId)) continue;

    descendantNodeSet.add(currentId);
    const currentNode = nodeIndex[currentId];
    if (!currentNode) continue;

    for (const chunkId of currentNode.directChildChunkIds) {
      descendantChunkSet.add(chunkId);
    }

    for (const childNodeId of childrenById[currentId] ?? []) {
      if (!descendantNodeSet.has(childNodeId)) {
        stack.push(childNodeId);
      }
    }
  }

  return {
    directChildNodeCount: directChildNodeIds.length,
    directChildChunkCount: directChildChunkIds.length,
    descendantNodeCount: descendantNodeSet.size,
    descendantChunkCount: descendantChunkSet.size,
    directChildNodeIds,
    directChildChunkIds,
    descendantNodeIds: [...descendantNodeSet],
    descendantChunkIds: [...descendantChunkSet],
  };
}

function collectSubtreeChunkIds(
  nodeId: string,
  nodeIndex: Record<string, KBNode>,
  childrenById: Record<string, string[]>,
): string[] {
  const chunkSet = new Set<string>();
  const visitedNodes = new Set<string>();
  const stack = [nodeId];

  while (stack.length > 0) {
    const currentId = stack.pop();
    if (!currentId || visitedNodes.has(currentId)) continue;
    visitedNodes.add(currentId);

    const currentNode = nodeIndex[currentId];
    if (!currentNode) continue;

    for (const chunkId of currentNode.directChildChunkIds) {
      chunkSet.add(chunkId);
    }

    for (const childId of childrenById[currentId] ?? []) {
      if (!visitedNodes.has(childId)) stack.push(childId);
    }
  }

  return [...chunkSet];
}

function countDescendantNodes(nodeId: string, childrenById: Record<string, string[]>): number {
  const visited = new Set<string>();
  const stack = [...(childrenById[nodeId] ?? [])];

  while (stack.length > 0) {
    const current = stack.pop();
    if (!current || visited.has(current)) continue;
    visited.add(current);
    for (const child of childrenById[current] ?? []) {
      if (!visited.has(child)) stack.push(child);
    }
  }

  return visited.size;
}

export function computeChildClusterBreakdown(
  nodeId: string | null,
  nodeIndex: Record<string, KBNode>,
  childrenById: Record<string, string[]>,
): ChildClusterBreakdown[] {
  if (!nodeId || !nodeIndex[nodeId]) return [];

  const directChildren = childrenById[nodeId] ?? [];
  const output: ChildClusterBreakdown[] = [];

  for (const childNodeId of directChildren) {
    const childNode = nodeIndex[childNodeId];
    if (!childNode) continue;

    const chunkIds = collectSubtreeChunkIds(childNodeId, nodeIndex, childrenById);
    output.push({
      childNodeId,
      keywordLabel: childNode.keywords[0] ?? childNodeId.replace(/^node_/, ''),
      descendantNodeCount: countDescendantNodes(childNodeId, childrenById),
      descendantChunkCount: chunkIds.length,
      chunkIds,
    });
  }

  return output.sort((a, b) => b.descendantChunkCount - a.descendantChunkCount);
}
