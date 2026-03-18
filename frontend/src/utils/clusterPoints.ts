import type { ClusterPoint } from '../types';

interface RawClusterPoint {
  chunk_id?: unknown;
  leaf_node_id?: unknown;
  cluster_index?: unknown;
  x?: unknown;
  y?: unknown;
  doc_id?: unknown;
  doc_title?: unknown;
  doc_source_path?: unknown;
  chunk_type?: unknown;
}

function normalizeClusterPoint(raw: RawClusterPoint): ClusterPoint | null {
  if (typeof raw.chunk_id !== 'string' || raw.chunk_id.trim().length === 0) return null;
  if (typeof raw.leaf_node_id !== 'string' || raw.leaf_node_id.trim().length === 0) return null;
  if (typeof raw.x !== 'number' || !Number.isFinite(raw.x)) return null;
  if (typeof raw.y !== 'number' || !Number.isFinite(raw.y)) return null;

  return {
    chunkId: raw.chunk_id,
    leafNodeId: raw.leaf_node_id,
    clusterIndex: Number.isFinite(raw.cluster_index as number) ? Number(raw.cluster_index) : -1,
    x: raw.x,
    y: raw.y,
    docId: typeof raw.doc_id === 'string' ? raw.doc_id : '',
    docTitle: typeof raw.doc_title === 'string' ? raw.doc_title : '',
    docSourcePath: typeof raw.doc_source_path === 'string' ? raw.doc_source_path : '',
    chunkType: typeof raw.chunk_type === 'string' ? raw.chunk_type : '',
  };
}

export async function loadClusterPoints(basePath?: string): Promise<ClusterPoint[]> {
  const normalizedBase = (basePath || '').replace(/\/+$/, '');
  const dynamicCandidates = normalizedBase.length > 0 ? [`${normalizedBase}/cluster_points.json`] : [];
  const candidates = [...dynamicCandidates, '/data/cluster_points.json'];

  for (const url of candidates) {
    try {
      const response = await fetch(url);
      if (!response.ok) continue;
      const payload = (await response.json()) as unknown;
      if (!Array.isArray(payload)) continue;

      const points: ClusterPoint[] = [];
      for (const item of payload) {
        const normalized = normalizeClusterPoint(item as RawClusterPoint);
        if (normalized) points.push(normalized);
      }
      return points;
    } catch {
      // Try next candidate.
    }
  }

  return [];
}
