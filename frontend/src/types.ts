export interface RawKBNode {
  node_id: string;
  level: number;
  parent_id: string | null;
  children_ids?: unknown;
  summary?: string;
  keywords?: unknown;
  centroid_vector?: unknown;
  representative_chunk_ids?: unknown;
  chunk_count?: number;
  doc_count?: number;
  cohesion_score?: number;
}

export interface RawKBTreeData {
  root_node_id?: string;
  levels?: number;
  nodes: RawKBNode[];
}

export interface RunManifestRecord {
  run_id: string;
  paper_slug: string;
  source_path: string;
  output_dir: string;
  created_at: string;
  run_type?: 'document' | 'corpus';
  document_count?: number;
  embedding_model?: string;
  status: 'success' | 'failed';
  chunk_count?: number;
  node_count?: number;
  leaf_count?: number;
  tree_levels?: number;
  error?: string;
}

export interface KBNode {
  nodeId: string;
  level: number;
  parentId: string | null;
  childrenIds: string[];
  directChildChunkIds: string[];
  summary: string;
  keywords: string[];
  centroidVector: number[];
  representativeChunkIds: string[];
  chunkCount: number;
  docCount: number;
  cohesionScore: number;
  isLeaf: boolean;
}

export interface TransformedTreeData {
  rootId: string;
  maxLevel: number;
  nodes: KBNode[];
  nodeIndex: Record<string, KBNode>;
  childrenById: Record<string, string[]>;
  parentById: Record<string, string | null>;
  centroidNodeIds: string[];
  centroidMatrix: number[][];
}

export interface ProjectedPoint {
  nodeId: string;
  x: number;
  y: number;
}

export interface FilterState {
  levelMin: number;
  levelMax: number;
  cohesionMin: number;
  minChunkCount: number;
  nodeType: 'all' | 'leaf' | 'internal';
}

export interface HoverCardData {
  nodeId: string;
  x: number;
  y: number;
}

export type PcaScope = 'global' | 'filtered';

export interface ChunkRecord {
  chunkId: string;
  docId: string;
  docSourcePath: string;
  text: string;
  docTitle: string;
  chunkIndex: number;
  tokenCount: number;
  prevChunkId: string | null;
  nextChunkId: string | null;
  sectionPath: string[];
  majorSection: string;
  subsection: string;
  chunkType: string;
  isAppendix: boolean;
  isReference: boolean;
  isHeading: boolean;
  retrievalPriority: string;
  indexTier: string;
}

export interface ClusterPoint {
  chunkId: string;
  leafNodeId: string;
  clusterIndex: number;
  x: number;
  y: number;
  docId: string;
  docTitle: string;
  docSourcePath: string;
  chunkType: string;
}

export interface VectorClusterPoint {
  vectorId: string;
  topicId: number;
  x: number;
  y: number;
  embeddingIndex: number;
  sourceChunkId?: string;
  leafNodeId?: string;
  docId?: string;
  docTitle?: string;
  docSourcePath?: string;
}

export type GraphMode = 'centroids' | 'clusters';

export interface NodeStructureStats {
  directChildNodeCount: number;
  directChildChunkCount: number;
  descendantNodeCount: number;
  descendantChunkCount: number;
  directChildNodeIds: string[];
  directChildChunkIds: string[];
  descendantNodeIds: string[];
  descendantChunkIds: string[];
}

export interface ChildClusterBreakdown {
  childNodeId: string;
  keywordLabel: string;
  descendantNodeCount: number;
  descendantChunkCount: number;
  chunkIds: string[];
}

export type QueryRouteIntent = 'node_id' | 'chunk_id' | 'document' | 'run' | 'none';
export type QueryRouteReason = 'exact' | 'partial' | 'no_match';

export interface QueryRouteResult {
  intent: QueryRouteIntent;
  query: string;
  matchedNodeId?: string;
  matchedChunkId?: string;
  matchedDocId?: string;
  matchedDocTitle?: string;
  matchedSourcePath?: string;
  matchedRunId?: string;
  reason: QueryRouteReason;
}
