import type { ChunkRecord, KBNode, QueryRouteResult, RunManifestRecord } from '../types';

export interface QueryRouteParams {
  query: string;
  nodeIndex: Record<string, KBNode>;
  chunkIndex: Record<string, ChunkRecord>;
  nodeIdSet: Set<string>;
  chunkIdSet: Set<string>;
  availableRuns: RunManifestRecord[];
}

interface DocumentMatch {
  docId: string;
  docTitle: string;
  firstChunkId: string;
}

export function normalizeQuery(query: string): string {
  return query.trim().toLowerCase();
}

function normalizePath(value: string): string {
  return value.replace(/\\/g, '/');
}

function basename(value: string): string {
  const normalized = normalizePath(value);
  const parts = normalized.split('/');
  return (parts[parts.length - 1] || '').trim();
}

function makeCanonicalMap(values: Iterable<string>): Map<string, string> {
  const map = new Map<string, string>();
  for (const value of values) {
    const canonical = normalizeQuery(value);
    if (canonical && !map.has(canonical)) {
      map.set(canonical, value);
    }
  }
  return map;
}

function findPrefixedQuery(normalizedQuery: string): { kind: 'node' | 'chunk' | 'doc'; value: string } | null {
  const candidates: Array<{ prefix: string; kind: 'node' | 'chunk' | 'doc' }> = [
    { prefix: 'node:', kind: 'node' },
    { prefix: 'cluster:', kind: 'node' },
    { prefix: 'chunk:', kind: 'chunk' },
    { prefix: 'doc:', kind: 'doc' },
    { prefix: 'pdf:', kind: 'doc' },
    { prefix: 'file:', kind: 'doc' },
  ];
  for (const candidate of candidates) {
    if (!normalizedQuery.startsWith(candidate.prefix)) continue;
    const value = normalizedQuery.slice(candidate.prefix.length).trim();
    if (!value) return null;
    return { kind: candidate.kind, value };
  }
  return null;
}

function resolveRunExact(normalizedQuery: string, runs: RunManifestRecord[]): QueryRouteResult | null {
  for (const run of runs) {
    const keys = [run.run_id, run.paper_slug, run.source_path, basename(run.source_path)].map((item) => normalizeQuery(item));
    if (!keys.includes(normalizedQuery)) continue;
    return {
      intent: 'run',
      query: normalizedQuery,
      matchedRunId: run.run_id,
      matchedSourcePath: run.source_path,
      reason: 'exact',
    };
  }
  return null;
}

function resolveRunPartial(normalizedQuery: string, runs: RunManifestRecord[]): QueryRouteResult | null {
  const matches = runs
    .filter((run) => {
      const keys = [run.run_id, run.paper_slug, run.source_path, basename(run.source_path)].map((item) => normalizeQuery(item));
      return keys.some((key) => key.includes(normalizedQuery));
    })
    .sort((a, b) => a.run_id.localeCompare(b.run_id));

  if (matches.length !== 1) return null;
  const match = matches[0];
  return {
    intent: 'run',
    query: normalizedQuery,
    matchedRunId: match.run_id,
    matchedSourcePath: match.source_path,
    reason: 'partial',
  };
}

function buildDocumentMatches(chunkIndex: Record<string, ChunkRecord>): { byCanonical: Map<string, DocumentMatch>; all: DocumentMatch[] } {
  const map = new Map<string, { docId: string; docTitle: string; firstChunkId: string; firstChunkIndex: number }>();
  for (const chunk of Object.values(chunkIndex)) {
    const current = map.get(chunk.docId);
    if (!current || chunk.chunkIndex < current.firstChunkIndex) {
      map.set(chunk.docId, {
        docId: chunk.docId,
        docTitle: chunk.docTitle || chunk.docId,
        firstChunkId: chunk.chunkId,
        firstChunkIndex: chunk.chunkIndex,
      });
    }
  }

  const all = Array.from(map.values())
    .map((item) => ({
      docId: item.docId,
      docTitle: item.docTitle,
      firstChunkId: item.firstChunkId,
    }))
    .sort((a, b) => a.docId.localeCompare(b.docId));

  const byCanonical = new Map<string, DocumentMatch>();
  for (const doc of all) {
    const keys = [doc.docId, doc.docTitle, basename(doc.docTitle)];
    for (const key of keys) {
      const canonical = normalizeQuery(key);
      if (canonical && !byCanonical.has(canonical)) {
        byCanonical.set(canonical, doc);
      }
    }
  }
  return { byCanonical, all };
}

function resolveDocumentExact(normalizedQuery: string, chunkIndex: Record<string, ChunkRecord>): QueryRouteResult | null {
  const { byCanonical } = buildDocumentMatches(chunkIndex);
  const matched = byCanonical.get(normalizedQuery);
  if (!matched) return null;
  return {
    intent: 'document',
    query: normalizedQuery,
    matchedDocId: matched.docId,
    matchedDocTitle: matched.docTitle,
    matchedChunkId: matched.firstChunkId,
    reason: 'exact',
  };
}

function resolveDocumentPartial(normalizedQuery: string, chunkIndex: Record<string, ChunkRecord>): QueryRouteResult | null {
  const { all } = buildDocumentMatches(chunkIndex);
  const matches = all.filter((doc) => {
    const keys = [doc.docId, doc.docTitle, basename(doc.docTitle)].map((value) => normalizeQuery(value));
    return keys.some((key) => key.includes(normalizedQuery));
  });
  if (matches.length !== 1) return null;
  const match = matches[0];
  return {
    intent: 'document',
    query: normalizedQuery,
    matchedDocId: match.docId,
    matchedDocTitle: match.docTitle,
    matchedChunkId: match.firstChunkId,
    reason: 'partial',
  };
}

function resolveNodeExact(normalizedQuery: string, nodeIdSet: Set<string>): QueryRouteResult | null {
  const canonicalMap = makeCanonicalMap(nodeIdSet);
  const exact = canonicalMap.get(normalizedQuery);
  if (!exact) return null;
  return {
    intent: 'node_id',
    query: normalizedQuery,
    matchedNodeId: exact,
    reason: 'exact',
  };
}

function resolveChunkExact(normalizedQuery: string, chunkIdSet: Set<string>): QueryRouteResult | null {
  const canonicalMap = makeCanonicalMap(chunkIdSet);
  const exact = canonicalMap.get(normalizedQuery);
  if (!exact) return null;
  return {
    intent: 'chunk_id',
    query: normalizedQuery,
    matchedChunkId: exact,
    reason: 'exact',
  };
}

function resolvePrefixedPartial(
  prefixed: { kind: 'node' | 'chunk' | 'doc'; value: string },
  params: QueryRouteParams,
): QueryRouteResult | null {
  if (prefixed.kind === 'node') {
    const matches = [...params.nodeIdSet]
      .filter((nodeId) => normalizeQuery(nodeId).includes(prefixed.value))
      .sort((a, b) => a.localeCompare(b));
    if (matches.length !== 1) return null;
    return {
      intent: 'node_id',
      query: prefixed.value,
      matchedNodeId: matches[0],
      reason: 'partial',
    };
  }

  if (prefixed.kind === 'chunk') {
    const matches = [...params.chunkIdSet]
      .filter((chunkId) => normalizeQuery(chunkId).includes(prefixed.value))
      .sort((a, b) => a.localeCompare(b));
    if (matches.length !== 1) return null;
    return {
      intent: 'chunk_id',
      query: prefixed.value,
      matchedChunkId: matches[0],
      reason: 'partial',
    };
  }

  return resolveDocumentPartial(prefixed.value, params.chunkIndex) ?? resolveRunPartial(prefixed.value, params.availableRuns);
}

export function resolveQueryRoute(params: QueryRouteParams): QueryRouteResult {
  const normalized = normalizeQuery(params.query);
  if (!normalized) {
    return { intent: 'none', query: normalized, reason: 'no_match' };
  }

  const prefixed = findPrefixedQuery(normalized);
  if (prefixed) {
    const prefixedMatch = resolvePrefixedPartial(prefixed, params);
    if (prefixedMatch) return prefixedMatch;
    return { intent: 'none', query: normalized, reason: 'no_match' };
  }

  // Exact-first routing for deterministic navigation.
  const exactRun = resolveRunExact(normalized, params.availableRuns);
  if (exactRun) return exactRun;

  const exactChunk = resolveChunkExact(normalized, params.chunkIdSet);
  if (exactChunk) return exactChunk;

  const exactNode = resolveNodeExact(normalized, params.nodeIdSet);
  if (exactNode) return exactNode;

  const exactDocument = resolveDocumentExact(normalized, params.chunkIndex);
  if (exactDocument) return exactDocument;

  // For PDF-like query without a prefix, allow unique partial run/doc resolution.
  if (normalized.endsWith('.pdf')) {
    const runPartial = resolveRunPartial(normalized, params.availableRuns);
    if (runPartial) return runPartial;
    const docPartial = resolveDocumentPartial(normalized, params.chunkIndex);
    if (docPartial) return docPartial;
  }

  return { intent: 'none', query: normalized, reason: 'no_match' };
}
