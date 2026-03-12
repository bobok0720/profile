import type { KBNode, RawKBNode, RawKBTreeData, TransformedTreeData } from '../types';

const SYNTHETIC_ROOT_ID = '__synthetic_root__';

function toSafeStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const set = new Set<string>();
  for (const item of value) {
    if (typeof item === 'string' && item.trim().length > 0) {
      set.add(item.trim());
    }
  }
  return [...set];
}

function toSafeNumberArray(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  const output: number[] = [];
  for (const item of value) {
    if (typeof item === 'number' && Number.isFinite(item)) {
      output.push(item);
    }
  }
  return output;
}

function normalizeRawNode(raw: RawKBNode): KBNode {
  const summary = typeof raw.summary === 'string' ? raw.summary.trim() : '';
  const level = Number.isFinite(raw.level) ? raw.level : 0;
  const parentId = typeof raw.parent_id === 'string' && raw.parent_id.trim().length > 0 ? raw.parent_id : null;

  return {
    nodeId: raw.node_id,
    level,
    parentId,
    childrenIds: toSafeStringArray(raw.children_ids),
    directChildChunkIds: [],
    summary,
    keywords: toSafeStringArray(raw.keywords),
    centroidVector: toSafeNumberArray(raw.centroid_vector),
    representativeChunkIds: toSafeStringArray(raw.representative_chunk_ids),
    chunkCount: Number.isFinite(raw.chunk_count) ? Math.max(0, raw.chunk_count ?? 0) : 0,
    docCount: Number.isFinite(raw.doc_count) ? Math.max(0, raw.doc_count ?? 0) : 0,
    cohesionScore: Number.isFinite(raw.cohesion_score) ? Math.max(0, Math.min(1, raw.cohesion_score ?? 0)) : 0,
    isLeaf: false,
  };
}

function rebuildChildrenFromParents(parentById: Record<string, string | null>): Record<string, string[]> {
  const childSets = new Map<string, Set<string>>();
  for (const id of Object.keys(parentById)) {
    childSets.set(id, new Set());
  }

  for (const [childId, parentId] of Object.entries(parentById)) {
    if (parentId && childSets.has(parentId)) {
      childSets.get(parentId)?.add(childId);
    }
  }

  const childrenById: Record<string, string[]> = {};
  for (const [nodeId, set] of childSets.entries()) {
    childrenById[nodeId] = [...set];
  }

  return childrenById;
}

function breakCycles(parentById: Record<string, string | null>): void {
  for (const nodeId of Object.keys(parentById)) {
    const seen = new Set<string>([nodeId]);
    let current = nodeId;

    while (true) {
      const parentId = parentById[current];
      if (!parentId) break;
      if (seen.has(parentId)) {
        parentById[current] = null;
        break;
      }
      seen.add(parentId);
      current = parentId;
    }
  }
}

function buildCentroidMatrix(nodes: KBNode[]): { centroidNodeIds: string[]; centroidMatrix: number[][] } {
  const centroidNodeIds: string[] = [];
  const vectorsById = new Map<string, number[]>();
  let maxDimension = 0;

  for (const node of nodes) {
    vectorsById.set(node.nodeId, node.centroidVector);
    if (node.centroidVector.length > 0) {
      centroidNodeIds.push(node.nodeId);
      maxDimension = Math.max(maxDimension, node.centroidVector.length);
    }
  }

  if (centroidNodeIds.length === 0) {
    return { centroidNodeIds: [], centroidMatrix: [] };
  }

  const centroidMatrix = centroidNodeIds.map((nodeId) => {
    const vector = vectorsById.get(nodeId) ?? [];
    if (vector.length === maxDimension) return [...vector];

    const padded = new Array<number>(maxDimension).fill(0);
    for (let i = 0; i < vector.length; i += 1) padded[i] = vector[i];
    return padded;
  });

  return { centroidNodeIds, centroidMatrix };
}

export function transformRawTreeData(raw: RawKBTreeData): TransformedTreeData {
  const validRawNodes = Array.isArray(raw.nodes)
    ? raw.nodes.filter((node): node is RawKBNode => Boolean(node) && typeof node.node_id === 'string')
    : [];

  if (validRawNodes.length === 0) {
    throw new Error('No valid nodes found in dataset');
  }

  const normalizedNodes = validRawNodes.map(normalizeRawNode);
  const nodeIndex: Record<string, KBNode> = {};
  for (const node of normalizedNodes) nodeIndex[node.nodeId] = node;

  const nodeIds = new Set(Object.keys(nodeIndex));
  const directChunkIdsByNode: Record<string, string[]> = {};
  for (const node of normalizedNodes) {
    directChunkIdsByNode[node.nodeId] = node.childrenIds.filter(
      (childId) => !nodeIds.has(childId) && childId !== node.nodeId,
    );
  }

  const parentById: Record<string, string | null> = {};

  for (const node of normalizedNodes) {
    if (node.parentId && node.parentId !== node.nodeId && nodeIds.has(node.parentId)) {
      parentById[node.nodeId] = node.parentId;
    } else {
      parentById[node.nodeId] = null;
    }
  }

  // Parent links are trusted first; malformed child lists only fill missing parents.
  for (const node of normalizedNodes) {
    for (const childId of node.childrenIds) {
      if (!nodeIds.has(childId) || childId === node.nodeId) continue;
      if (!parentById[childId]) parentById[childId] = node.nodeId;
    }
  }

  breakCycles(parentById);

  let roots = Object.entries(parentById)
    .filter(([, parentId]) => !parentId)
    .map(([nodeId]) => nodeId);

  if (roots.length === 0) {
    const fallbackRoot = normalizedNodes
      .slice()
      .sort((a, b) => b.level - a.level || b.chunkCount - a.chunkCount)[0]?.nodeId;
    if (fallbackRoot) {
      parentById[fallbackRoot] = null;
      roots = [fallbackRoot];
    }
  }

  let rootId = roots[0] ?? normalizedNodes[0].nodeId;

  if (typeof raw.root_node_id === 'string' && nodeIds.has(raw.root_node_id) && !parentById[raw.root_node_id]) {
    rootId = raw.root_node_id;
  }

  if (roots.length > 1) {
    const maxLevel = normalizedNodes.reduce((acc, node) => Math.max(acc, node.level), 0);
    const syntheticRoot: KBNode = {
      nodeId: SYNTHETIC_ROOT_ID,
      level: maxLevel + 1,
      parentId: null,
      childrenIds: [...roots],
      directChildChunkIds: [],
      summary: 'Synthetic root created because multiple root nodes were detected in source data.',
      keywords: ['synthetic-root'],
      centroidVector: [],
      representativeChunkIds: [],
      chunkCount: roots.reduce((sum, id) => sum + (nodeIndex[id]?.chunkCount ?? 0), 0),
      docCount: roots.reduce((sum, id) => sum + (nodeIndex[id]?.docCount ?? 0), 0),
      cohesionScore: 0,
      isLeaf: false,
    };

    for (const id of roots) {
      parentById[id] = SYNTHETIC_ROOT_ID;
    }

    nodeIndex[SYNTHETIC_ROOT_ID] = syntheticRoot;
    parentById[SYNTHETIC_ROOT_ID] = null;
    normalizedNodes.push(syntheticRoot);
    rootId = SYNTHETIC_ROOT_ID;
  }

  const childrenById = rebuildChildrenFromParents(parentById);
  for (const node of normalizedNodes) {
    const children = childrenById[node.nodeId] ?? [];
    node.childrenIds = children;
    node.directChildChunkIds = directChunkIdsByNode[node.nodeId] ?? [];
    node.parentId = parentById[node.nodeId] ?? null;
    node.isLeaf = children.length === 0;
  }

  const maxLevel = normalizedNodes.reduce((acc, node) => Math.max(acc, node.level), 0);
  const { centroidNodeIds, centroidMatrix } = buildCentroidMatrix(normalizedNodes);

  return {
    rootId,
    maxLevel,
    nodes: normalizedNodes,
    nodeIndex,
    childrenById,
    parentById,
    centroidNodeIds,
    centroidMatrix,
  };
}

export function buildPathToRoot(nodeId: string | null, parentById: Record<string, string | null>): string[] {
  if (!nodeId) return [];

  const path: string[] = [];
  let current: string | null = nodeId;
  const seen = new Set<string>();

  while (current && !seen.has(current)) {
    path.unshift(current);
    seen.add(current);
    current = parentById[current] ?? null;
  }

  return path;
}

export async function loadRawTreeData(url: string): Promise<RawKBTreeData> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to load tree data from ${url}`);
  }

  const payload = (await response.json()) as RawKBTreeData;
  if (!payload || !Array.isArray(payload.nodes)) {
    throw new Error('Malformed tree payload: expected a nodes array');
  }

  return payload;
}
