import { useEffect, useMemo, useState } from 'react';
import { EmbeddingClusterGraph } from './components/EmbeddingClusterGraph';
import { VectorClusterGraph } from './components/VectorClusterGraph';
import type { ChunkRecord, ClusterPoint, RunManifestRecord, VectorClusterPoint } from './types';
import { loadClusterPoints } from './utils/clusterPoints';
import { loadChunkIndex } from './utils/chunks';
import { loadVectorClusters } from './utils/vectorClusters';

const RUN_INDEX_CANDIDATES = ['/data/runs/index.json', '/out/runs/index.json', '../out/runs/index.json'];
const LEGACY_BASE_CANDIDATES = ['/out', '/data', '../out'];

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

async function hasRunMarker(basePath: string): Promise<boolean> {
  try {
    const response = await fetch(`${basePath}/tree_profile.json`);
    if (response.ok) {
      const payload = (await response.json()) as unknown;
      if (payload && typeof payload === 'object' && Array.isArray((payload as { nodes?: unknown }).nodes)) {
        return true;
      }
    }
  } catch {
    // Ignore and try build report marker.
  }

  try {
    const response = await fetch(`${basePath}/build_report.json`);
    if (response.ok) {
      const payload = (await response.json()) as unknown;
      if (payload && typeof payload === 'object' && typeof (payload as { run_id?: unknown }).run_id === 'string') {
        return true;
      }
    }
  } catch {
    // No marker found.
  }

  return false;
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

type RunLoadResult =
  | {
      kind: 'ok';
      vectorPoints: VectorClusterPoint[];
      chunkPoints: ClusterPoint[];
      chunkIndex: Record<string, ChunkRecord>;
      basePath: string;
    }
  | {
      kind: 'missing-data-file';
      vectorPoints: VectorClusterPoint[];
      chunkPoints: ClusterPoint[];
      chunkIndex: Record<string, ChunkRecord>;
      basePath: string;
    };

async function loadRunData(run: RunManifestRecord): Promise<RunLoadResult> {
  let markerPath: string | null = null;
  for (const base of baseCandidatesForRun(run)) {
    const normalized = normalizeBasePath(base);
    const [vectorPoints, chunkPoints, chunkIndex] = await Promise.all([
      loadVectorClusters(normalized),
      loadClusterPoints(normalized),
      loadChunkIndex(normalized),
    ]);
    if (vectorPoints.length > 0 || chunkPoints.length > 0) {
      return { kind: 'ok', vectorPoints, chunkPoints, chunkIndex, basePath: normalized };
    }
    if (!markerPath && (await hasRunMarker(normalized))) markerPath = normalized;
  }
  if (markerPath) {
    const [vectorPoints, chunkPoints, chunkIndex] = await Promise.all([
      loadVectorClusters(markerPath),
      loadClusterPoints(markerPath),
      loadChunkIndex(markerPath),
    ]);
    return { kind: 'missing-data-file', vectorPoints, chunkPoints, chunkIndex, basePath: markerPath };
  }
  throw new Error(`Failed to load run data for ${run.run_id}`);
}

async function loadLegacyData(): Promise<RunLoadResult> {
  let markerPath: string | null = null;
  for (const base of LEGACY_BASE_CANDIDATES) {
    const normalized = normalizeBasePath(base);
    const [vectorPoints, chunkPoints, chunkIndex] = await Promise.all([
      loadVectorClusters(normalized),
      loadClusterPoints(normalized),
      loadChunkIndex(normalized),
    ]);
    if (vectorPoints.length > 0 || chunkPoints.length > 0) {
      return { kind: 'ok', vectorPoints, chunkPoints, chunkIndex, basePath: normalized };
    }
    if (!markerPath && (await hasRunMarker(normalized))) markerPath = normalized;
  }
  if (markerPath) {
    const [vectorPoints, chunkPoints, chunkIndex] = await Promise.all([
      loadVectorClusters(markerPath),
      loadClusterPoints(markerPath),
      loadChunkIndex(markerPath),
    ]);
    return { kind: 'missing-data-file', vectorPoints, chunkPoints, chunkIndex, basePath: markerPath };
  }
  throw new Error('Failed to load vector clusters from run index and legacy locations.');
}

export function ClustersApp() {
  const [availableRuns, setAvailableRuns] = useState<RunManifestRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [activeBasePath, setActiveBasePath] = useState<string>('');
  const [vectorPoints, setVectorPoints] = useState<VectorClusterPoint[]>([]);
  const [chunkPoints, setChunkPoints] = useState<ClusterPoint[]>([]);
  const [chunkIndex, setChunkIndex] = useState<Record<string, ChunkRecord>>({});
  const [selectedLeafNodeId, setSelectedLeafNodeId] = useState<string | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [selectedTopicId, setSelectedTopicId] = useState<number | null>(null);
  const [selectedVectorId, setSelectedVectorId] = useState<string | null>(null);
  const [loadingError, setLoadingError] = useState<string | null>(null);
  const [missingVectorFile, setMissingVectorFile] = useState(false);
  const [missingChunkFile, setMissingChunkFile] = useState(false);

  useEffect(() => {
    let isMounted = true;

    const bootstrapRuns = async () => {
      try {
        const runs = await loadRunManifest();
        if (!isMounted) return;
        setAvailableRuns(runs);
        if (runs.length > 0) {
          setSelectedRunId(runs[0].run_id);
        } else {
          setSelectedRunId('__legacy__');
        }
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

        if (!isMounted) return;
        setActiveBasePath(loaded.basePath);
        setChunkIndex(loaded.chunkIndex);
        if (loaded.kind === 'ok') {
          setVectorPoints(loaded.vectorPoints);
          setChunkPoints(loaded.chunkPoints);
          setMissingVectorFile(loaded.vectorPoints.length === 0);
          setMissingChunkFile(loaded.chunkPoints.length === 0);
        } else {
          setVectorPoints(loaded.vectorPoints);
          setChunkPoints(loaded.chunkPoints);
          setMissingVectorFile(loaded.vectorPoints.length === 0);
          setMissingChunkFile(loaded.chunkPoints.length === 0);
        }
        setSelectedVectorId(null);
        setSelectedTopicId(null);
        setSelectedChunkId(null);
        setSelectedLeafNodeId(null);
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

  const selectedVector = useMemo(
    () => (selectedVectorId ? vectorPoints.find((point) => point.vectorId === selectedVectorId) ?? null : null),
    [selectedVectorId, vectorPoints],
  );
  const selectedChunkPoint = useMemo(
    () => (selectedChunkId ? chunkPoints.find((point) => point.chunkId === selectedChunkId) ?? null : null),
    [selectedChunkId, chunkPoints],
  );
  const selectedChunkRecord = useMemo(
    () => (selectedChunkId ? chunkIndex[selectedChunkId] ?? null : null),
    [selectedChunkId, chunkIndex],
  );

  const selectedTopicCount = useMemo(() => {
    if (selectedTopicId === null) return 0;
    return vectorPoints.filter((point) => point.topicId === selectedTopicId).length;
  }, [selectedTopicId, vectorPoints]);

  const topicCount = useMemo(() => new Set(vectorPoints.map((point) => point.topicId)).size, [vectorPoints]);
  const chunkClusterCount = useMemo(() => new Set(chunkPoints.map((point) => point.leafNodeId)).size, [chunkPoints]);
  const selectedRun = useMemo(
    () => (selectedRunId === '__legacy__' ? null : availableRuns.find((run) => run.run_id === selectedRunId) ?? null),
    [availableRuns, selectedRunId],
  );
  const selectedModelLabel = selectedRun?.embedding_model ?? 'Unknown';

  if (loadingError) {
    return <div className="status-screen">{loadingError}</div>;
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Knowledge Base Explorer</p>
          <h1>Vector-Native Topic Clustering</h1>
        </div>
        <div className="topbar-kpis">
          <span>{vectorPoints.length} vectors</span>
          <span>{topicCount} topics</span>
          <span>{chunkPoints.length} chunks</span>
          <span>{chunkClusterCount} leaf clusters</span>
          <span>{selectedModelLabel}</span>
          <span>{activeBasePath || 'legacy'}</span>
        </div>
        <div className="topbar-run-selector">
          <label htmlFor="run-select">Run</label>
          <select id="run-select" value={selectedRunId} onChange={(event) => setSelectedRunId(event.target.value)}>
            {availableRuns.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {formatRunLabel(run)}
              </option>
            ))}
            <option value="__legacy__">Legacy single output</option>
          </select>
        </div>
      </header>

      {(missingVectorFile || missingChunkFile) && (
        <section className="control-bar vector-missing-banner">
          {missingVectorFile ? 'Missing vector_clusters.json for this run. ' : ''}
          {missingChunkFile ? 'Missing cluster_points.json for this run. ' : ''}
          Regenerate this run to see both graphs.
        </section>
      )}

      <main className="cluster-compare-layout">
        <EmbeddingClusterGraph
          points={chunkPoints}
          selectedClusterId={selectedLeafNodeId}
          selectedChunkId={selectedChunkId}
          onSelectCluster={setSelectedLeafNodeId}
          onSelectChunk={setSelectedChunkId}
        />

        <VectorClusterGraph
          points={vectorPoints}
          selectedTopicId={selectedTopicId}
          selectedVectorId={selectedVectorId}
          onSelectTopic={setSelectedTopicId}
          onSelectVector={setSelectedVectorId}
        />
      </main>

      <section className="control-bar cluster-compare-meta">
        <span>
          Chunk selection: leaf {selectedLeafNodeId ?? '-'} · chunk {selectedChunkPoint?.chunkId ?? '-'}
        </span>
        <span>
          Vector selection: topic {selectedTopicId === null ? '-' : selectedTopicId} · vector{' '}
          {selectedVector?.vectorId ?? '-'}
        </span>
        <span>Vectors in selected topic: {selectedTopicId === null ? '-' : selectedTopicCount}</span>
        <span>
          Vector coords: {selectedVector ? `${selectedVector.x.toFixed(4)}, ${selectedVector.y.toFixed(4)}` : '-'}
        </span>
      </section>

      <section className="pane pane-detail">
        <div className="pane-header">
          <div>
            <h2>Selected Chunk Content</h2>
            <p>Click a dot in the chunk clustering graph</p>
          </div>
        </div>
        <div className="detail-scroll">
          <div className="detail-block">
            <div className="detail-metric-row">
              <span>Chunk ID</span>
              <strong>{selectedChunkId ?? '-'}</strong>
            </div>
            <div className="detail-metric-row">
              <span>Leaf Cluster</span>
              <strong>{selectedLeafNodeId ?? '-'}</strong>
            </div>
            <div className="detail-metric-row">
              <span>Chunk Type</span>
              <strong>{selectedChunkRecord?.chunkType ?? selectedChunkPoint?.chunkType ?? '-'}</strong>
            </div>
            <div className="detail-metric-row">
              <span>Document</span>
              <strong>{selectedChunkRecord?.docTitle ?? selectedChunkPoint?.docTitle ?? '-'}</strong>
            </div>
            <div className="detail-label detail-sub-label">Content</div>
            <pre className="cluster-chunk-content">
              {selectedChunkRecord?.text ??
                (selectedChunkId ? 'Chunk text not found in loaded chunk index.' : 'No chunk selected.')}
            </pre>
          </div>
        </div>
      </section>
    </div>
  );
}
