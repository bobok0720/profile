import { useEffect, useMemo, useState } from 'react';
import type { ChunkRecord, RunManifestRecord } from '../types';
import { loadChunkIndex } from '../utils/chunks';

const RUN_INDEX_CANDIDATES = ['/data/runs/index.json', '/out/runs/index.json', '../out/runs/index.json'];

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

async function loadRunChunks(run: RunManifestRecord): Promise<{ chunks: Record<string, ChunkRecord>; basePath: string }> {
  for (const base of baseCandidatesForRun(run)) {
    try {
      const normalized = normalizeBasePath(base);
      const chunks = await loadChunkIndex(normalized);
      if (Object.keys(chunks).length > 0) return { chunks, basePath: normalized };
    } catch {
      // Try next candidate.
    }
  }
  throw new Error(`Failed to load chunks for ${run.run_id}`);
}

function ChunkCard({ chunk }: { chunk: ChunkRecord }) {
  return (
    <article className="chunk-page-card">
      <div className="chunk-page-card-head">
        <strong>#{chunk.chunkIndex}</strong>
        <code>{chunk.chunkId}</code>
        <span>{chunk.chunkType || 'unknown'} · {chunk.tokenCount} tok</span>
      </div>
      <div className="chunk-page-card-meta">
        <span>Section: {chunk.sectionPath.length > 0 ? chunk.sectionPath.join(' / ') : chunk.subsection || chunk.majorSection || '-'}</span>
        <span>Prev: {chunk.prevChunkId ?? 'null'}</span>
        <span>Next: {chunk.nextChunkId ?? 'null'}</span>
      </div>
      <p>{chunk.text}</p>
    </article>
  );
}

export default function ChunkInspectorPage() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [availableRuns, setAvailableRuns] = useState<RunManifestRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState('');
  const [chunkIndex, setChunkIndex] = useState<Record<string, ChunkRecord>>({});
  const [activeBasePath, setActiveBasePath] = useState('');
  const [activeDocId, setActiveDocId] = useState('');

  useEffect(() => {
    let isMounted = true;

    const bootstrap = async () => {
      try {
        const runs = await loadRunManifest();
        if (!isMounted) return;
        setAvailableRuns(runs);
        setSelectedRunId(runs[0]?.run_id ?? '');
      } catch (loadError) {
        if (!isMounted) return;
        setError(loadError instanceof Error ? loadError.message : String(loadError));
      }
    };

    void bootstrap();

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedRunId) {
      setLoading(false);
      return;
    }

    let isMounted = true;

    const load = async () => {
      try {
        setLoading(true);
        setError(null);
        const selectedRun = availableRuns.find((run) => run.run_id === selectedRunId);
        if (!selectedRun) throw new Error(`Run not found: ${selectedRunId}`);

        const loaded = await loadRunChunks(selectedRun);
        if (!isMounted) return;

        setChunkIndex(loaded.chunks);
        setActiveBasePath(loaded.basePath);
      } catch (loadError) {
        if (!isMounted) return;
        setError(loadError instanceof Error ? loadError.message : String(loadError));
        setChunkIndex({});
      } finally {
        if (isMounted) setLoading(false);
      }
    };

    void load();

    return () => {
      isMounted = false;
    };
  }, [selectedRunId, availableRuns]);

  const docs = useMemo(() => {
    const map = new Map<string, { docId: string; title: string; count: number }>();
    for (const chunk of Object.values(chunkIndex)) {
      const item = map.get(chunk.docId);
      if (!item) {
        map.set(chunk.docId, { docId: chunk.docId, title: chunk.docTitle || chunk.docId, count: 1 });
        continue;
      }
      item.count += 1;
    }

    return Array.from(map.values()).sort((a, b) => a.title.localeCompare(b.title));
  }, [chunkIndex]);

  useEffect(() => {
    if (docs.length === 0) {
      setActiveDocId('');
      return;
    }

    if (!docs.some((doc) => doc.docId === activeDocId)) {
      setActiveDocId(docs[0].docId);
    }
  }, [docs, activeDocId]);

  const visibleChunks = useMemo(
    () =>
      Object.values(chunkIndex)
        .filter((chunk) => chunk.docId === activeDocId)
        .sort((a, b) => {
          if (a.chunkIndex !== b.chunkIndex) return a.chunkIndex - b.chunkIndex;
          return a.chunkId.localeCompare(b.chunkId);
        }),
    [chunkIndex, activeDocId],
  );

  if (error) {
    return <main className="chunk-page-status">{error}</main>;
  }

  return (
    <main className="chunk-page-shell">
      <header className="chunk-page-header">
        <div>
          <p className="eyebrow">Chunk Inspector</p>
          <h1>Exact Chunk Sequence</h1>
          <p>Dedicated page for reviewing exactly how text was chunked.</p>
        </div>
        <a className="chunk-page-link" href="/">
          Open Tree Explorer
        </a>
      </header>

      <section className="chunk-page-controls">
        <label>
          Run
          <select
            value={selectedRunId}
            onChange={(event) => setSelectedRunId(event.target.value)}
            disabled={availableRuns.length === 0}
          >
            {availableRuns.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {formatRunLabel(run)}
              </option>
            ))}
          </select>
        </label>

        <label>
          Document
          <select value={activeDocId} onChange={(event) => setActiveDocId(event.target.value)} disabled={docs.length === 0}>
            {docs.map((doc) => (
              <option key={doc.docId} value={doc.docId}>
                {doc.title} ({doc.count})
              </option>
            ))}
          </select>
        </label>

        <div className="chunk-page-kpis">
          <span>{Object.keys(chunkIndex).length} total chunks</span>
          <span>{visibleChunks.length} visible</span>
          <span>{activeBasePath || 'no source'}</span>
        </div>
      </section>

      {loading ? (
        <div className="chunk-page-status">Loading chunks...</div>
      ) : visibleChunks.length === 0 ? (
        <div className="chunk-page-status">No chunks found for selected document.</div>
      ) : (
        <section className="chunk-page-list">
          {visibleChunks.map((chunk) => (
            <ChunkCard key={chunk.chunkId} chunk={chunk} />
          ))}
        </section>
      )}
    </main>
  );
}
