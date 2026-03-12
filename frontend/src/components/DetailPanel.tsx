import { useEffect, useMemo, useState } from 'react';
import type { ChildClusterBreakdown, ChunkRecord, KBNode, NodeStructureStats, PcaScope, ProjectedPoint } from '../types';

interface DetailPanelProps {
  selectedNode: KBNode | null;
  breadcrumbPath: string[];
  structureStats: NodeStructureStats;
  childClusterBreakdown: ChildClusterBreakdown[];
  projectionPoint: ProjectedPoint | null;
  pcaScope: PcaScope;
  compositionViewMode: 'clusters' | 'chunks';
  onCompositionViewModeChange: (mode: 'clusters' | 'chunks') => void;
  chunkIndex: Record<string, ChunkRecord>;
  selectedChunkId: string | null;
  selectedChunkRecord: ChunkRecord | null;
  onSelectChunk: (chunkId: string | null) => void;
}

interface DetailMetricRowProps {
  label: string;
  value: string;
}

function DetailMetricRow({ label, value }: DetailMetricRowProps) {
  return (
    <div className="detail-metric-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

interface ChunkPreviewListProps {
  chunkIds: string[];
  chunkIndex: Record<string, ChunkRecord>;
}

function compactText(text: string): string {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (normalized.length <= 320) return normalized;
  return `${normalized.slice(0, 317)}...`;
}

function ChunkPreviewList({ chunkIds, chunkIndex }: ChunkPreviewListProps) {
  if (chunkIds.length === 0) return <code>-</code>;

  return (
    <div className="chunk-preview-list">
      {chunkIds.map((chunkId) => {
        const chunk = chunkIndex[chunkId];
        return (
          <div key={chunkId} className="chunk-preview-item">
            <div className="chunk-preview-head">
              <code>{chunkId}</code>
              <span>
                {chunk?.chunkType || 'unknown'} {chunk?.docTitle ? `· ${chunk.docTitle}` : ''}
              </span>
            </div>
            <p>{chunk ? compactText(chunk.text) : 'Chunk text not found in loaded chunk index.'}</p>
          </div>
        );
      })}
    </div>
  );
}

interface DocOption {
  docId: string;
  title: string;
  chunkCount: number;
}

function ChunkSequenceViewer({
  chunkIndex,
  selectedChunkId,
  onSelectChunk,
}: {
  chunkIndex: Record<string, ChunkRecord>;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string | null) => void;
}) {
  const allChunks = useMemo(
    () =>
      Object.values(chunkIndex).sort((a, b) => {
        if (a.docId !== b.docId) return a.docId.localeCompare(b.docId);
        if (a.chunkIndex !== b.chunkIndex) return a.chunkIndex - b.chunkIndex;
        return a.chunkId.localeCompare(b.chunkId);
      }),
    [chunkIndex],
  );

  const docs = useMemo<DocOption[]>(() => {
    const map = new Map<string, DocOption>();
    for (const chunk of allChunks) {
      const current = map.get(chunk.docId);
      if (!current) {
        map.set(chunk.docId, {
          docId: chunk.docId,
          title: chunk.docTitle || chunk.docId,
          chunkCount: 1,
        });
        continue;
      }
      current.chunkCount += 1;
    }

    return Array.from(map.values()).sort((a, b) => a.title.localeCompare(b.title));
  }, [allChunks]);

  const [activeDocId, setActiveDocId] = useState<string>('');

  useEffect(() => {
    if (docs.length === 0) {
      setActiveDocId('');
      return;
    }

    if (selectedChunkId) {
      const selected = chunkIndex[selectedChunkId];
      if (selected?.docId) {
        setActiveDocId(selected.docId);
        return;
      }
    }

    if (!docs.some((doc) => doc.docId === activeDocId)) {
      setActiveDocId(docs[0].docId);
    }
  }, [docs, activeDocId, selectedChunkId, chunkIndex]);

  const visibleChunks = useMemo(() => {
    if (!activeDocId) return [];
    return allChunks.filter((chunk) => chunk.docId === activeDocId);
  }, [allChunks, activeDocId]);

  const activeDoc = docs.find((doc) => doc.docId === activeDocId) ?? null;

  if (docs.length === 0) {
    return <div className="detail-sub-note">No chunk data loaded.</div>;
  }

  return (
    <div className="chunk-sequence-viewer">
      <div className="chunk-sequence-toolbar">
        <label htmlFor="doc-sequence-select">Document</label>
        <select
          id="doc-sequence-select"
          value={activeDocId}
          onChange={(event) => {
            onSelectChunk(null);
            setActiveDocId(event.target.value);
          }}
        >
          {docs.map((doc) => (
            <option key={doc.docId} value={doc.docId}>
              {doc.title} ({doc.chunkCount})
            </option>
          ))}
        </select>
        <span>{activeDoc?.chunkCount ?? 0} chunks</span>
      </div>

      <div className="chunk-sequence-list">
        {visibleChunks.map((chunk) => (
          <button
            key={chunk.chunkId}
            type="button"
            className={`chunk-sequence-card ${selectedChunkId === chunk.chunkId ? 'is-selected' : ''}`}
            onClick={() => onSelectChunk(chunk.chunkId)}
          >
            <div className="chunk-sequence-head">
              <strong>#{chunk.chunkIndex}</strong>
              <code>{chunk.chunkId}</code>
              <span>
                {chunk.chunkType || 'unknown'} · {chunk.tokenCount} tok
              </span>
            </div>
            <div className="chunk-sequence-meta">
              {chunk.sectionPath.length > 0 ? chunk.sectionPath.join(' / ') : chunk.subsection || chunk.majorSection || 'Unknown section'}
            </div>
            <p>{chunk.text || 'Chunk text unavailable.'}</p>
          </button>
        ))}
      </div>
    </div>
  );
}

export function DetailPanel({
  selectedNode,
  breadcrumbPath,
  structureStats,
  childClusterBreakdown,
  projectionPoint,
  pcaScope,
  compositionViewMode,
  onCompositionViewModeChange,
  chunkIndex,
  selectedChunkId,
  selectedChunkRecord,
  onSelectChunk,
}: DetailPanelProps) {
  if (!selectedNode) {
    return (
      <section className="pane pane-detail">
        <div className="pane-header">
          <div>
            <h2>Node Details</h2>
            <p>Select a node in either view</p>
          </div>
        </div>
        <div className="detail-empty">No node selected.</div>
      </section>
    );
  }

  const projectionText = projectionPoint
    ? `x ${projectionPoint.x.toFixed(3)}, y ${projectionPoint.y.toFixed(3)} (${pcaScope})`
    : `Not visible in current ${pcaScope} projection`;

  return (
    <section className="pane pane-detail">
      <div className="pane-header">
        <div>
          <h2>Node Details</h2>
          <p>{selectedNode.nodeId}</p>
        </div>
      </div>

      <div className="detail-scroll">
        {selectedChunkId && (
          <div className="detail-block selected-chunk-block">
            <div className="detail-section-title">Selected Chunk</div>
            <DetailMetricRow label="Chunk ID" value={selectedChunkId} />
            <DetailMetricRow label="Chunk Type" value={selectedChunkRecord?.chunkType || 'unknown'} />
            <DetailMetricRow label="Document" value={selectedChunkRecord?.docTitle || 'unknown'} />
            <DetailMetricRow label="Chunk Index" value={String(selectedChunkRecord?.chunkIndex ?? '-')} />
            <DetailMetricRow label="Token Count" value={String(selectedChunkRecord?.tokenCount ?? '-')} />
            <div className="detail-label detail-sub-label">Chunk Content</div>
            <div className="selected-chunk-content">
              {selectedChunkRecord?.text || 'Chunk content not found in loaded chunk index.'}
            </div>
          </div>
        )}

        <div className="detail-helper">
          A node is a cluster in the hierarchy. Its centroid is the embedding summary of that cluster. The node's
          children are the subnodes or chunks used to build it.
        </div>

        <div className="detail-block">
          <div className="detail-label">Path To Root</div>
          <div className="breadcrumb-row">
            {breadcrumbPath.map((id) => (
              <span key={id} className="crumb">
                {id.replace(/^node_/, '')}
              </span>
            ))}
          </div>
        </div>

        <div className="detail-block">
          <div className="detail-section-title">Node Overview</div>
          <DetailMetricRow label="ID" value={selectedNode.nodeId} />
          <DetailMetricRow label="Level" value={String(selectedNode.level)} />
          <DetailMetricRow label="Type" value={selectedNode.isLeaf ? '◫ Node (leaf)' : '◫ Node (internal)'} />
          <DetailMetricRow label="Cohesion" value={selectedNode.cohesionScore.toFixed(3)} />
        </div>

        <div className="detail-block">
          <div className="detail-section-title">Structure</div>
          <DetailMetricRow label="Direct child nodes" value={String(structureStats.directChildNodeCount)} />
          <DetailMetricRow label="Direct child chunks" value={String(structureStats.directChildChunkCount)} />
          <DetailMetricRow label="Total descendant nodes" value={String(structureStats.descendantNodeCount)} />
          <DetailMetricRow label="Total descendant chunks" value={String(structureStats.descendantChunkCount)} />

          <div className="icon-guide">
            <div>◫ {structureStats.directChildNodeCount} direct child nodes</div>
            <div>▤ {structureStats.directChildChunkCount} direct child chunks</div>
            <div>◎ Centroid of this node</div>
          </div>

          <div className="detail-toggle-row">
            <button
              type="button"
              className={compositionViewMode === 'clusters' ? 'is-active' : ''}
              onClick={() => onCompositionViewModeChange('clusters')}
            >
              Combined clusters
            </button>
            <button
              type="button"
              className={compositionViewMode === 'chunks' ? 'is-active' : ''}
              onClick={() => onCompositionViewModeChange('chunks')}
            >
              Chunks in cluster
            </button>
          </div>

          <div className="detail-sub-note">
            Click the selected cluster again in the graph to toggle between these two views.
          </div>

          {compositionViewMode === 'clusters' ? (
            <div className="composition-list">
              {childClusterBreakdown.length === 0 ? (
                <div className="detail-sub-note">No direct child clusters.</div>
              ) : (
                childClusterBreakdown.map((child) => (
                  <div key={child.childNodeId} className="composition-item">
                    <div className="composition-title">◫ {child.keywordLabel}</div>
                    <div className="composition-meta">
                      {child.childNodeId} · {child.descendantNodeCount} descendant nodes · {child.descendantChunkCount}{' '}
                      chunks
                    </div>
                  </div>
                ))
              )}
            </div>
          ) : (
            <div className="composition-list">
              <div className="detail-label detail-sub-label">Direct child chunks</div>
              <ChunkPreviewList chunkIds={structureStats.directChildChunkIds} chunkIndex={chunkIndex} />

              <div className="detail-label detail-sub-label">Descendant chunks by child cluster</div>
              {childClusterBreakdown.length === 0 ? (
                <div className="detail-sub-note">No child-cluster chunk groups.</div>
              ) : (
                childClusterBreakdown.map((child) => (
                  <details key={child.childNodeId} className="chunk-group" open>
                    <summary>
                      ◫ {child.keywordLabel} · ▤ {child.descendantChunkCount}
                    </summary>
                    <ChunkPreviewList chunkIds={child.chunkIds} chunkIndex={chunkIndex} />
                  </details>
                ))
              )}
            </div>
          )}
        </div>

        <div className="detail-block">
          <div className="detail-section-title">Chunk Sequence</div>
          <div className="detail-sub-note">Ordered per document so you can inspect exact chunk boundaries and content.</div>
          <ChunkSequenceViewer chunkIndex={chunkIndex} selectedChunkId={selectedChunkId} onSelectChunk={onSelectChunk} />
        </div>

        <div className="detail-block">
          <div className="detail-section-title">Centroid</div>
          <DetailMetricRow label="Projection point" value={projectionText} />
          <DetailMetricRow label="Centroid summarizes" value="this node" />
          <div className="detail-label detail-sub-label">Representative chunks</div>
          <ChunkPreviewList chunkIds={selectedNode.representativeChunkIds} chunkIndex={chunkIndex} />
        </div>

        <div className="detail-block">
          <div className="detail-section-title">Content</div>
          <p>{selectedNode.summary || 'No summary available.'}</p>
          <div className="detail-label detail-sub-label">Keywords</div>
          <div className="keyword-wrap">
            {(selectedNode.keywords.length > 0 ? selectedNode.keywords : ['-']).map((keyword) => (
              <span key={keyword} className="keyword-chip">
                {keyword}
              </span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
