import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ClusterDrilldownView } from './components/ClusterDrilldownView';
import { ControlBar } from './components/ControlBar';
import { DetailPanel } from './components/DetailPanel';
import { EmbeddingClusterGraph } from './components/EmbeddingClusterGraph';
import { NodeTooltip } from './components/NodeTooltip';
import { ProjectionView } from './components/ProjectionView';
import type {
  ClusterPoint,
  ChunkRecord,
  FilterState,
  GraphMode,
  HoverCardData,
  KBNode,
  PcaScope,
  RawKBTreeData,
  RunManifestRecord,
  TransformedTreeData,
} from './types';
import { loadClusterPoints } from './utils/clusterPoints';
import { loadChunkIndex } from './utils/chunks';
import { computeFilterSets } from './utils/filtering';
import { projectCentroids } from './utils/projection';
import { normalizeQuery, resolveQueryRoute } from './utils/queryRouter';
import { searchNodes } from './utils/search';
import { computeChildClusterBreakdown, computeNodeStructureStats } from './utils/structure';
import { buildPathToRoot, loadRawTreeData, transformRawTreeData } from './utils/treeData';

const RUN_INDEX_CANDIDATES = ['/data/runs/index.json', '/out/runs/index.json', '../out/runs/index.json'];
const LEGACY_BASE_CANDIDATES = ['/out', '/data', '../out'];

function contextPathForNode(
  nodeId: string,
  parentById: Record<string, string | null>,
  rootId: string,
): string[] {
  const fullPath = buildPathToRoot(nodeId, parentById);
  if (fullPath.length <= 1) return [rootId];
  return fullPath.slice(0, -1);
}

function normalizeBasePath(path: string): string {
  return path.replace(/\/+$/, '');
}

function baseCandidatesForRun(run: RunManifestRecord): string[] {
  const candidates: string[] = [];
  const outputDir = run.output_dir || '';

  if (outputDir.includes('/out/')) {
    candidates.push(normalizeBasePath(outputDir.slice(outputDir.indexOf('/out/'))));
  } else if (outputDir.startsWith('./out/')) {
    candidates.push(`/${normalizeBasePath(outputDir.slice(2))}`);
  } else if (outputDir.startsWith('out/')) {
    candidates.push(`/${normalizeBasePath(outputDir)}`);
  } else if (outputDir.startsWith('/')) {
    candidates.push(normalizeBasePath(outputDir));
  }

  candidates.push(`/data/runs/${run.run_id}`);
  candidates.push(`../out/runs/${run.run_id}`);

  return [...new Set(candidates)];
}

function formatRunLabel(run: RunManifestRecord): string {
  const scope = run.run_type === 'corpus' ? `Corpus (${run.document_count ?? 0} docs)` : 'Document';
  return `${scope}: ${run.paper_slug} · ${new Date(run.created_at).toLocaleString()}`;
}

async function loadRunManifest(): Promise<RunManifestRecord[]> {
  for (const url of RUN_INDEX_CANDIDATES) {
    try {
      const response = await fetch(url);
      if (!response.ok) continue;
      const payload = (await response.json()) as unknown;
      if (!Array.isArray(payload)) continue;
      const runs = payload
        .filter(
          (item): item is RunManifestRecord =>
            Boolean(item) &&
            typeof item === 'object' &&
            typeof (item as RunManifestRecord).run_id === 'string' &&
            (item as RunManifestRecord).status === 'success',
        )
        .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());
      if (runs.length > 0) return runs;
    } catch {
      // Try next candidate source.
    }
  }
  return [];
}

async function loadRunData(
  run: RunManifestRecord,
): Promise<{ raw: RawKBTreeData; chunks: Record<string, ChunkRecord>; clusterPoints: ClusterPoint[]; basePath: string }> {
  for (const base of baseCandidatesForRun(run)) {
    try {
      const normalized = normalizeBasePath(base);
      const [raw, chunks, clusterPoints] = await Promise.all([
        loadRawTreeData(`${normalized}/tree_profile.json`),
        loadChunkIndex(normalized),
        loadClusterPoints(normalized),
      ]);
      return { raw, chunks, clusterPoints, basePath: normalized };
    } catch {
      // Try next candidate.
    }
  }
  throw new Error(`Failed to load run data for ${run.run_id}`);
}

async function loadRunChunksOnly(run: RunManifestRecord): Promise<Record<string, ChunkRecord>> {
  for (const base of baseCandidatesForRun(run)) {
    try {
      const normalized = normalizeBasePath(base);
      const chunks = await loadChunkIndex(normalized);
      if (Object.keys(chunks).length > 0) return chunks;
    } catch {
      // Try next candidate.
    }
  }
  return {};
}

async function loadLegacyData(): Promise<{
  raw: RawKBTreeData;
  chunks: Record<string, ChunkRecord>;
  clusterPoints: ClusterPoint[];
  basePath: string;
}> {
  for (const base of LEGACY_BASE_CANDIDATES) {
    try {
      const normalized = normalizeBasePath(base);
      const [raw, chunks, clusterPoints] = await Promise.all([
        loadRawTreeData(`${normalized}/tree_profile.json`),
        loadChunkIndex(normalized),
        loadClusterPoints(normalized),
      ]);
      return { raw, chunks, clusterPoints, basePath: normalized };
    } catch {
      // Try next candidate.
    }
  }
  throw new Error('Failed to load tree data from run index and legacy locations.');
}

async function loadLegacyChunksOnly(): Promise<Record<string, ChunkRecord>> {
  for (const base of LEGACY_BASE_CANDIDATES) {
    try {
      const normalized = normalizeBasePath(base);
      const chunks = await loadChunkIndex(normalized);
      if (Object.keys(chunks).length > 0) return chunks;
    } catch {
      // Try next candidate.
    }
  }
  return {};
}

function queryTokens(query: string): string[] {
  return query
    .split(/[^a-z0-9]+/g)
    .map((token) => token.trim())
    .filter((token) => token.length >= 3);
}

function chunkRouteScore(normalizedQuery: string, tokens: string[], chunk: ChunkRecord): number {
  const chunkId = chunk.chunkId.toLowerCase();
  const docTitle = chunk.docTitle.toLowerCase();
  const docId = chunk.docId.toLowerCase();
  const section = `${chunk.majorSection} ${chunk.subsection} ${chunk.sectionPath.join(' ')}`.toLowerCase();
  const text = chunk.text.toLowerCase();

  let score = 0;

  if (chunkId === normalizedQuery) score += 1200;
  if (docId === normalizedQuery || docTitle === normalizedQuery) score += 900;
  if (docTitle.includes(normalizedQuery)) score += 360;
  if (docId.includes(normalizedQuery)) score += 320;
  if (section.includes(normalizedQuery)) score += 260;
  if (text.includes(normalizedQuery)) score += 160;

  for (const token of tokens) {
    if (chunkId.includes(token)) score += 180;
    if (docTitle.includes(token) || docId.includes(token)) score += 90;
    if (section.includes(token)) score += 40;
    if (text.includes(token)) score += 20;
  }

  if (chunk.indexTier === 'primary') score += 8;
  if (chunk.retrievalPriority === 'high') score += 8;

  return score;
}

export default function App() {
  const [data, setData] = useState<TransformedTreeData | null>(null);
  const [chunkIndex, setChunkIndex] = useState<Record<string, ChunkRecord>>({});
  const [clusterPoints, setClusterPoints] = useState<ClusterPoint[]>([]);
  const [loadingError, setLoadingError] = useState<string | null>(null);
  const [availableRuns, setAvailableRuns] = useState<RunManifestRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [activeBasePath, setActiveBasePath] = useState<string>('');

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [hovered, setHovered] = useState<HoverCardData | null>(null);

  const [drillPath, setDrillPath] = useState<string[]>([]);
  const [drillMode, setDrillMode] = useState<'clusters' | 'chunks'>('clusters');
  const [chunkOwnerId, setChunkOwnerId] = useState<string | null>(null);

  const [filterState, setFilterState] = useState<FilterState>({
    levelMin: 0,
    levelMax: 0,
    cohesionMin: 0,
    minChunkCount: 0,
    nodeType: 'all',
  });

  const [query, setQuery] = useState('');
  const [routeStatus, setRouteStatus] = useState('');
  const [pendingAutoChunkRoute, setPendingAutoChunkRoute] = useState<{
    runId: string;
    chunkId: string;
    docLabel: string;
    sourcePath: string;
  } | null>(null);
  const [showParentLinks, setShowParentLinks] = useState(true);
  const [pcaScope, setPcaScope] = useState<PcaScope>('global');
  const [graphMode, setGraphMode] = useState<GraphMode>('clusters');
  const [compositionViewMode, setCompositionViewMode] = useState<'clusters' | 'chunks'>('clusters');
  const routeChunkCacheRef = useRef<Record<string, Record<string, ChunkRecord>>>({});

  useEffect(() => {
    let isMounted = true;

    const bootstrapRuns = async () => {
      try {
        const runs = await loadRunManifest();
        if (!isMounted) return;
        setAvailableRuns(runs);
        setSelectedRunId(runs.length > 0 ? runs[0].run_id : '__legacy__');
      } catch (error) {
        if (!isMounted) return;
        setLoadingError(error instanceof Error ? error.message : String(error));
      }
    };

    void bootstrapRuns();

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedRunId) return;
    let isMounted = true;

    const load = async () => {
      try {
        setLoadingError(null);
        const selectedRun = availableRuns.find((run) => run.run_id === selectedRunId) ?? null;
        const loaded =
          selectedRunId === '__legacy__' || !selectedRun ? await loadLegacyData() : await loadRunData(selectedRun);

        const transformed = transformRawTreeData(loaded.raw);
        if (!isMounted) return;

        setActiveBasePath(loaded.basePath);
        setData(transformed);
        setChunkIndex(loaded.chunks);
        setClusterPoints(loaded.clusterPoints);
        setSelectedId(transformed.rootId);
        setDrillPath([transformed.rootId]);
        setDrillMode('clusters');
        setChunkOwnerId(null);
        setSelectedChunkId(null);
        setRouteStatus('');
        setPendingAutoChunkRoute(null);
        setFilterState((prev) => ({ ...prev, levelMin: 0, levelMax: transformed.maxLevel }));
      } catch (error) {
        if (!isMounted) return;
        setLoadingError(error instanceof Error ? error.message : String(error));
      }
    };

    void load();
    return () => {
      isMounted = false;
    };
  }, [selectedRunId, availableRuns]);

  const handleQueryChange = useCallback((value: string) => {
    setQuery(value);
    setRouteStatus('');
  }, []);

  const searchResultIds = useMemo(() => {
    if (!data) return [];
    return searchNodes(data.nodeIndex, query).map((result) => result.nodeId);
  }, [data, query]);

  const searchMatchIds = useMemo(() => new Set(searchResultIds), [searchResultIds]);

  const searchResultNodes = useMemo(() => {
    if (!data) return [];
    return searchResultIds
      .map((nodeId) => data.nodeIndex[nodeId])
      .filter((node): node is KBNode => Boolean(node));
  }, [data, searchResultIds]);

  const nodeIdSet = useMemo(() => {
    if (!data) return new Set<string>();
    return new Set(Object.keys(data.nodeIndex));
  }, [data]);

  const chunkIdSet = useMemo(() => new Set(Object.keys(chunkIndex)), [chunkIndex]);

  const chunkToLeafNodeId = useMemo(() => {
    const map: Record<string, string> = {};
    for (const point of clusterPoints) {
      if (!point.chunkId || !point.leafNodeId) continue;
      if (!data?.nodeIndex[point.leafNodeId]) continue;
      if (!map[point.chunkId]) {
        map[point.chunkId] = point.leafNodeId;
      }
    }
    return map;
  }, [clusterPoints, data]);

  const chunkToFallbackOwnerId = useMemo(() => {
    if (!data) return {} as Record<string, string>;

    const descendantChunkIdsByNode = new Map<string, Set<string>>();
    const collectDescendantChunks = (nodeId: string): Set<string> => {
      const cached = descendantChunkIdsByNode.get(nodeId);
      if (cached) return cached;

      const node = data.nodeIndex[nodeId];
      const collected = new Set<string>(node?.directChildChunkIds ?? []);
      const childIds = data.childrenById[nodeId] ?? [];
      for (const childId of childIds) {
        const childChunks = collectDescendantChunks(childId);
        for (const chunkId of childChunks) {
          collected.add(chunkId);
        }
      }

      descendantChunkIdsByNode.set(nodeId, collected);
      return collected;
    };

    for (const nodeId of Object.keys(data.nodeIndex)) {
      collectDescendantChunks(nodeId);
    }

    const ownerByChunk: Record<string, string> = {};
    const sortedNodes = data.nodes
      .slice()
      .sort((a, b) => b.level - a.level || a.nodeId.localeCompare(b.nodeId));
    for (const node of sortedNodes) {
      const chunkIds = descendantChunkIdsByNode.get(node.nodeId);
      if (!chunkIds) continue;
      for (const chunkId of chunkIds) {
        if (!ownerByChunk[chunkId]) {
          ownerByChunk[chunkId] = node.nodeId;
        }
      }
    }

    return ownerByChunk;
  }, [data]);

  const filterSets = useMemo(() => {
    if (!data) {
      return {
        passFilterIds: new Set<string>(),
        treeVisibleIds: new Set<string>(),
      };
    }

    return computeFilterSets(data.nodes, filterState, data.parentById, data.rootId, selectedId);
  }, [data, filterState, selectedId]);

  const projectedPoints = useMemo(() => {
    if (!data) return [];
    if (pcaScope === 'global') {
      return projectCentroids(data.centroidNodeIds, data.centroidMatrix);
    }

    const filteredNodeIds: string[] = [];
    const filteredMatrix: number[][] = [];
    for (let i = 0; i < data.centroidNodeIds.length; i += 1) {
      const nodeId = data.centroidNodeIds[i];
      if (!filterSets.passFilterIds.has(nodeId)) continue;
      filteredNodeIds.push(nodeId);
      filteredMatrix.push(data.centroidMatrix[i]);
    }

    return projectCentroids(filteredNodeIds, filteredMatrix);
  }, [data, pcaScope, filterSets.passFilterIds]);

  const hoveredNode = useMemo(() => {
    if (!data || !hovered?.nodeId) return null;
    return data.nodeIndex[hovered.nodeId] ?? null;
  }, [data, hovered]);

  const selectedNode = useMemo(() => {
    if (!data || !selectedId) return null;
    return data.nodeIndex[selectedId] ?? null;
  }, [data, selectedId]);

  const selectedStructure = useMemo(() => {
    if (!data) return computeNodeStructureStats(null, {}, {});
    return computeNodeStructureStats(selectedId, data.nodeIndex, data.childrenById);
  }, [data, selectedId]);

  const childClusterBreakdown = useMemo(() => {
    if (!data) return [];
    return computeChildClusterBreakdown(selectedId, data.nodeIndex, data.childrenById);
  }, [data, selectedId]);

  const selectedParentId = useMemo(() => {
    if (!data || !selectedId) return null;
    return data.parentById[selectedId] ?? null;
  }, [data, selectedId]);

  const selectedChildNodeIds = useMemo(() => new Set(selectedStructure.directChildNodeIds), [selectedStructure]);

  const projectionPointById = useMemo(() => {
    const map: Record<string, { x: number; y: number }> = {};
    for (const point of projectedPoints) {
      map[point.nodeId] = { x: point.x, y: point.y };
    }
    return map;
  }, [projectedPoints]);

  const selectedProjectionPoint = useMemo(() => {
    if (!selectedId) return null;
    const point = projectionPointById[selectedId];
    if (!point) return null;
    return { nodeId: selectedId, x: point.x, y: point.y };
  }, [projectionPointById, selectedId]);

  const breadcrumbPath = useMemo(() => {
    if (!data || !selectedId) return [];
    return buildPathToRoot(selectedId, data.parentById);
  }, [data, selectedId]);

  const currentClusterId = useMemo(() => {
    if (!data) return null;
    if (drillPath.length === 0) return data.rootId;
    return drillPath[drillPath.length - 1];
  }, [data, drillPath]);

  const effectiveChunkOwnerId = useMemo(() => {
    if (!data || drillMode !== 'chunks') return null;
    return chunkOwnerId ?? selectedId ?? currentClusterId ?? data.rootId;
  }, [data, drillMode, chunkOwnerId, selectedId, currentClusterId]);

  const chunkOwnerStructure = useMemo(() => {
    if (!data) return computeNodeStructureStats(null, {}, {});
    return computeNodeStructureStats(effectiveChunkOwnerId, data.nodeIndex, data.childrenById);
  }, [data, effectiveChunkOwnerId]);

  const visibleChunkIds = useMemo(() => chunkOwnerStructure.descendantChunkIds, [chunkOwnerStructure]);

  const selectedChunkRecord = useMemo(() => {
    if (!selectedChunkId) return null;
    return chunkIndex[selectedChunkId] ?? null;
  }, [selectedChunkId, chunkIndex]);

  useEffect(() => {
    if (!selectedChunkId) return;
    if (!visibleChunkIds.includes(selectedChunkId)) {
      setSelectedChunkId(null);
    }
  }, [selectedChunkId, visibleChunkIds]);

  const handleSelectNode = useCallback(
    (nodeId: string) => {
      if (!data) return;
      setSelectedId(nodeId);
      setSelectedChunkId(null);
      setCompositionViewMode('clusters');
      setDrillMode('clusters');
      setChunkOwnerId(null);
      setDrillPath(contextPathForNode(nodeId, data.parentById, data.rootId));
    },
    [data],
  );

  const handleRouteToChunk = useCallback(
    (chunkId: string): boolean => {
      if (!data) return false;
      const ownerId = chunkToLeafNodeId[chunkId] ?? chunkToFallbackOwnerId[chunkId] ?? null;
      if (!ownerId || !data.nodeIndex[ownerId]) return false;

      setSelectedId(ownerId);
      setSelectedChunkId(chunkId);
      setCompositionViewMode('chunks');
      setDrillMode('chunks');
      setChunkOwnerId(ownerId);
      setDrillPath(contextPathForNode(ownerId, data.parentById, data.rootId));
      return true;
    },
    [data, chunkToLeafNodeId, chunkToFallbackOwnerId],
  );

  useEffect(() => {
    if (!pendingAutoChunkRoute) return;
    if (pendingAutoChunkRoute.runId !== selectedRunId) return;

    if (handleRouteToChunk(pendingAutoChunkRoute.chunkId)) {
      const source = pendingAutoChunkRoute.sourcePath ? ` (${pendingAutoChunkRoute.sourcePath})` : '';
      setRouteStatus(
        `Auto-routed to PDF ${pendingAutoChunkRoute.docLabel}${source} -> chunk ${pendingAutoChunkRoute.chunkId}`,
      );
    } else {
      setRouteStatus(`Auto-selected run but failed to route chunk ${pendingAutoChunkRoute.chunkId}`);
    }
    setPendingAutoChunkRoute(null);
  }, [pendingAutoChunkRoute, selectedRunId, handleRouteToChunk]);

  const resolveChunksForRun = useCallback(
    async (runId: string): Promise<Record<string, ChunkRecord>> => {
      if (runId === selectedRunId) return chunkIndex;

      const cached = routeChunkCacheRef.current[runId];
      if (cached) return cached;

      let loaded: Record<string, ChunkRecord> = {};
      if (runId === '__legacy__') {
        loaded = await loadLegacyChunksOnly();
      } else {
        const run = availableRuns.find((item) => item.run_id === runId) ?? null;
        if (run) loaded = await loadRunChunksOnly(run);
      }

      routeChunkCacheRef.current[runId] = loaded;
      return loaded;
    },
    [selectedRunId, chunkIndex, availableRuns],
  );

  const handleClusterClick = useCallback(
    (nodeId: string) => {
      if (!data) return;

      setSelectedId(nodeId);
      setSelectedChunkId(null);
      setCompositionViewMode('clusters');

      const childClusters = data.childrenById[nodeId] ?? [];
      if (childClusters.length > 0) {
        setDrillMode('clusters');
        setChunkOwnerId(null);
        setDrillPath((prev) => (prev[prev.length - 1] === nodeId ? prev : [...prev, nodeId]));
      } else {
        setDrillMode('chunks');
        setChunkOwnerId(nodeId);
      }
    },
    [data],
  );

  const handleBackDrill = useCallback(() => {
    if (!data) return;

    if (drillMode === 'chunks') {
      setDrillMode('clusters');
      setChunkOwnerId(null);
      setSelectedChunkId(null);
      return;
    }

    setDrillPath((prev) => {
      if (prev.length <= 1) return prev;
      const next = prev.slice(0, -1);
      const nextCurrent = next[next.length - 1];
      setSelectedId(nextCurrent);
      setSelectedChunkId(null);
      return next;
    });
  }, [data, drillMode]);

  const handleNavigatePath = useCallback((nodeId: string) => {
    setDrillPath((prev) => {
      const index = prev.indexOf(nodeId);
      if (index < 0) return prev;
      return prev.slice(0, index + 1);
    });
    setSelectedId(nodeId);
    setSelectedChunkId(null);
    setDrillMode('clusters');
    setChunkOwnerId(null);
  }, []);

  const handleOpenChunksForCluster = useCallback((nodeId: string) => {
    setSelectedId(nodeId);
    setSelectedChunkId(null);
    setDrillMode('chunks');
    setChunkOwnerId(nodeId);
  }, []);

  const handleChunkClick = useCallback((chunkId: string) => {
    setSelectedChunkId(chunkId);
  }, []);

  const handleHoverNode = useCallback((nodeId: string | null, x: number, y: number) => {
    if (!nodeId) {
      setHovered(null);
      return;
    }

    setHovered({ nodeId, x, y });
  }, []);

  const handleSelectSearchResult = useCallback(
    (nodeId: string) => {
      setRouteStatus('');
      handleSelectNode(nodeId);
    },
    [handleSelectNode],
  );

  const handleSubmitQuery = useCallback(() => {
    if (!data) return;

    const normalized = normalizeQuery(query);
    if (!normalized) {
      setRouteStatus('');
      return;
    }

    const route = resolveQueryRoute({
      query,
      nodeIndex: data.nodeIndex,
      chunkIndex,
      nodeIdSet,
      chunkIdSet,
      availableRuns,
    });

    if (route.intent === 'run' && route.matchedRunId) {
      if (route.matchedRunId !== selectedRunId) {
        setSelectedRunId(route.matchedRunId);
        setRouteStatus(`Switched to run ${route.matchedRunId}`);
      } else if (route.matchedSourcePath && route.matchedSourcePath.toLowerCase().endsWith('.pdf')) {
        window.open(`file://${route.matchedSourcePath}`, '_blank');
        setRouteStatus(`Opened source PDF ${route.matchedSourcePath}`);
      } else {
        setRouteStatus(`Run ${route.matchedRunId} is already active`);
      }
      return;
    }

    if (route.intent === 'chunk_id' && route.matchedChunkId) {
      if (handleRouteToChunk(route.matchedChunkId)) {
        const ownerId = chunkToLeafNodeId[route.matchedChunkId] ?? chunkToFallbackOwnerId[route.matchedChunkId] ?? 'unknown';
        setRouteStatus(`Routed to ${route.matchedChunkId} in ${ownerId}`);
      } else {
        setRouteStatus(`Chunk ${route.matchedChunkId} found, owner unavailable`);
      }
      return;
    }

    if (route.intent === 'node_id' && route.matchedNodeId) {
      if (data.nodeIndex[route.matchedNodeId]) {
        handleSelectNode(route.matchedNodeId);
        setRouteStatus(`Routed to cluster ${route.matchedNodeId}`);
      } else {
        setRouteStatus(`Cluster ${route.matchedNodeId} was not found in active run`);
      }
      return;
    }

    if (route.intent === 'document' && route.matchedChunkId) {
      if (handleRouteToChunk(route.matchedChunkId)) {
        const label = route.matchedDocTitle || route.matchedDocId || route.matchedChunkId;
        setRouteStatus(`Routed to document ${label} via ${route.matchedChunkId}`);
      } else {
        setRouteStatus(`Document match found but chunk ${route.matchedChunkId} was not routable`);
      }
      return;
    }

    if (route.intent === 'document' && route.matchedSourcePath) {
      window.open(`file://${route.matchedSourcePath}`, '_blank');
      setRouteStatus(`Opened PDF ${route.matchedSourcePath}`);
      return;
    }

    setRouteStatus(`Finding best PDF/cluster/chunk for "${normalized}"...`);

    const tokenized = queryTokens(normalized);
    const candidateRunIds = [selectedRunId, ...availableRuns.map((run) => run.run_id), '__legacy__'].filter(
      (runId, index, list) => Boolean(runId) && list.indexOf(runId) === index,
    );

    void (async () => {
      let best:
        | {
            runId: string;
            chunkId: string;
            score: number;
            docLabel: string;
            sourcePath: string;
          }
        | null = null;

      for (const runId of candidateRunIds) {
        const chunks = await resolveChunksForRun(runId);
        const entries = Object.values(chunks);
        if (entries.length === 0) continue;

        const runSourcePath =
          availableRuns.find((run) => run.run_id === runId)?.source_path ?? (runId === '__legacy__' ? 'legacy' : '');
        for (const chunk of entries) {
          const score = chunkRouteScore(normalized, tokenized, chunk);
          if (score <= 0) continue;

          if (
            !best ||
            score > best.score ||
            (score === best.score && `${runId}:${chunk.chunkId}`.localeCompare(`${best.runId}:${best.chunkId}`) < 0)
          ) {
            best = {
              runId,
              chunkId: chunk.chunkId,
              score,
              docLabel: chunk.docTitle || chunk.docId,
              sourcePath: runSourcePath,
            };
          }
        }
      }

      if (!best) {
        setRouteStatus(`No route match for "${normalized}"`);
        return;
      }

      if (best.runId !== selectedRunId) {
        setPendingAutoChunkRoute({
          runId: best.runId,
          chunkId: best.chunkId,
          docLabel: best.docLabel,
          sourcePath: best.sourcePath,
        });
        setSelectedRunId(best.runId);
        setRouteStatus(`Auto-selected PDF ${best.docLabel}, loading run ${best.runId}...`);
        return;
      }

      if (handleRouteToChunk(best.chunkId)) {
        const source = best.sourcePath ? ` (${best.sourcePath})` : '';
        setRouteStatus(`Auto-routed to PDF ${best.docLabel}${source} -> chunk ${best.chunkId}`);
      } else {
        setRouteStatus(`Auto-match found (${best.chunkId}) but routing failed`);
      }
    })();
  }, [
    data,
    query,
    chunkIndex,
    nodeIdSet,
    chunkIdSet,
    availableRuns,
    handleSelectNode,
    handleRouteToChunk,
    resolveChunksForRun,
    chunkToLeafNodeId,
    chunkToFallbackOwnerId,
    selectedRunId,
    setSelectedRunId,
  ]);

  if (loadingError) {
    return <div className="status-screen">{loadingError}</div>;
  }

  if (!data || !currentClusterId) {
    return <div className="status-screen">Loading tree data...</div>;
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Knowledge Base Explorer</p>
          <h1>Cluster Of Clusters Drilldown</h1>
          <p className="topbar-subnav">
            <a href="/chunks.html">Open Chunk Inspector page</a>
            {' · '}
            <a href="/clusters.html">Open Vector Topic Clusters page</a>
          </p>
        </div>
        <div className="topbar-kpis">
          <span>{data.nodes.length} nodes</span>
          <span>{data.centroidNodeIds.length} centroids</span>
          <span>{activeBasePath || 'legacy'}</span>
        </div>
        <div className="topbar-run-selector">
          <label htmlFor="run-select">Run</label>
          <select
            id="run-select"
            value={selectedRunId}
            onChange={(event) => setSelectedRunId(event.target.value)}
          >
            {availableRuns.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {formatRunLabel(run)}
              </option>
            ))}
            <option value="__legacy__">Legacy single output</option>
          </select>
        </div>
        <a className="topbar-page-link" href="/clusters.html">
          Open Vector Topic Clusters
        </a>
      </header>

        <ControlBar
          filterState={filterState}
          maxLevel={data.maxLevel}
          query={query}
          searchResults={searchResultNodes}
          showParentLinks={showParentLinks}
          pcaScope={pcaScope}
          graphMode={graphMode}
          routeStatus={routeStatus}
          onFilterChange={setFilterState}
          onQueryChange={handleQueryChange}
          onQuerySubmit={handleSubmitQuery}
          onSelectSearchResult={handleSelectSearchResult}
          onToggleParentLinks={setShowParentLinks}
          onPcaScopeChange={setPcaScope}
          onGraphModeChange={setGraphMode}
        />

      <main className="workspace-grid">
        <ClusterDrilldownView
          currentClusterId={currentClusterId}
          drillPath={drillPath}
          mode={drillMode}
          chunkOwnerId={effectiveChunkOwnerId}
          nodeIndex={data.nodeIndex}
          childrenById={data.childrenById}
          chunkIds={visibleChunkIds}
          chunkIndex={chunkIndex}
          selectedClusterId={selectedId}
          selectedChunkId={selectedChunkId}
          onClusterClick={handleClusterClick}
          onChunkClick={handleChunkClick}
          onBack={handleBackDrill}
          onNavigatePath={handleNavigatePath}
          onOpenChunksForCluster={handleOpenChunksForCluster}
          onHoverCluster={handleHoverNode}
        />

        <section className="right-stack">
          {graphMode === 'clusters' ? (
            <EmbeddingClusterGraph
              points={clusterPoints}
              selectedClusterId={selectedId}
              selectedChunkId={selectedChunkId}
              onSelectCluster={handleSelectNode}
              onSelectChunk={handleChunkClick}
            />
          ) : (
            <ProjectionView
              nodes={data.nodes}
              nodeIndex={data.nodeIndex}
              parentById={data.parentById}
              projectedPoints={projectedPoints}
              passFilterIds={filterSets.passFilterIds}
              selectedId={selectedId}
              hoveredId={hovered?.nodeId ?? null}
              searchMatchIds={searchMatchIds}
              showParentLinks={showParentLinks}
              pcaScope={pcaScope}
              selectedParentId={selectedParentId}
              selectedChildNodeIds={selectedChildNodeIds}
              onSelectNode={handleSelectNode}
              onHoverNode={handleHoverNode}
            />
          )}

          <DetailPanel
            selectedNode={selectedNode}
            breadcrumbPath={breadcrumbPath}
            structureStats={selectedStructure}
            childClusterBreakdown={childClusterBreakdown}
            projectionPoint={selectedProjectionPoint}
            pcaScope={pcaScope}
            compositionViewMode={compositionViewMode}
            onCompositionViewModeChange={setCompositionViewMode}
            chunkIndex={chunkIndex}
            selectedChunkId={selectedChunkId}
            selectedChunkRecord={selectedChunkRecord}
            onSelectChunk={setSelectedChunkId}
          />
        </section>
      </main>

      <NodeTooltip node={hoveredNode} x={hovered?.x ?? 0} y={hovered?.y ?? 0} />
    </div>
  );
}
