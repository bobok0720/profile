import type { VectorClusterPoint } from '../types';

interface RawVectorClusterPoint {
  vector_id?: unknown;
  topic_id?: unknown;
  x?: unknown;
  y?: unknown;
  embedding_index?: unknown;
  source_chunk_id?: unknown;
  leaf_node_id?: unknown;
  doc_id?: unknown;
  doc_title?: unknown;
  doc_source_path?: unknown;
}

function normalizeVectorClusterPoint(raw: RawVectorClusterPoint): VectorClusterPoint | null {
  if (typeof raw.vector_id !== 'string' || raw.vector_id.trim().length === 0) return null;
  if (typeof raw.topic_id !== 'number' || !Number.isFinite(raw.topic_id)) return null;
  if (typeof raw.x !== 'number' || !Number.isFinite(raw.x)) return null;
  if (typeof raw.y !== 'number' || !Number.isFinite(raw.y)) return null;
  if (typeof raw.embedding_index !== 'number' || !Number.isFinite(raw.embedding_index)) return null;

  return {
    vectorId: raw.vector_id,
    topicId: Math.trunc(raw.topic_id),
    x: raw.x,
    y: raw.y,
    embeddingIndex: Math.trunc(raw.embedding_index),
    sourceChunkId: typeof raw.source_chunk_id === 'string' ? raw.source_chunk_id : undefined,
    leafNodeId: typeof raw.leaf_node_id === 'string' ? raw.leaf_node_id : undefined,
    docId: typeof raw.doc_id === 'string' ? raw.doc_id : undefined,
    docTitle: typeof raw.doc_title === 'string' ? raw.doc_title : undefined,
    docSourcePath: typeof raw.doc_source_path === 'string' ? raw.doc_source_path : undefined,
  };
}

export async function loadVectorClusters(basePath?: string): Promise<VectorClusterPoint[]> {
  const normalizedBase = (basePath || '').replace(/\/+$/, '');
  const dynamicCandidates = normalizedBase.length > 0 ? [`${normalizedBase}/vector_clusters.json`] : [];
  const candidates = [...dynamicCandidates, '/data/vector_clusters.json'];

  for (const url of candidates) {
    try {
      const response = await fetch(url);
      if (!response.ok) continue;
      const payload = (await response.json()) as unknown;
      if (!Array.isArray(payload)) continue;

      const points: VectorClusterPoint[] = [];
      for (const item of payload) {
        const normalized = normalizeVectorClusterPoint(item as RawVectorClusterPoint);
        if (normalized) points.push(normalized);
      }
      return points;
    } catch {
      // Try next candidate.
    }
  }

  return [];
}
