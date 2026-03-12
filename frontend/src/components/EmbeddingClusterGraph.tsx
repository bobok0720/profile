import { useCallback, useMemo, useState } from 'react';
import type { ClusterPoint } from '../types';

interface EmbeddingClusterGraphProps {
  points: ClusterPoint[];
  selectedClusterId: string | null;
  selectedChunkId: string | null;
  onSelectCluster: (nodeId: string) => void;
  onSelectChunk: (chunkId: string) => void;
}

function minMax(values: number[]): [number, number] {
  if (values.length === 0) return [0, 1];
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  if (min === max) return [min - 1, max + 1];
  return [min, max];
}

function hashColor(input: string): string {
  let hash = 0;
  for (let i = 0; i < input.length; i += 1) {
    hash = (hash * 31 + input.charCodeAt(i)) >>> 0;
  }
  const hue = hash % 360;
  return `hsl(${hue} 64% 44%)`;
}

export function EmbeddingClusterGraph({
  points,
  selectedClusterId,
  selectedChunkId,
  onSelectCluster,
  onSelectChunk,
}: EmbeddingClusterGraphProps) {
  const [scale, setScale] = useState(1);
  const [tx, setTx] = useState(0);
  const [ty, setTy] = useState(0);

  const drawing = useMemo(() => {
    const width = 900;
    const height = 560;
    const padding = 36;

    const xs = points.map((point) => point.x);
    const ys = points.map((point) => point.y);
    const [xMin, xMax] = minMax(xs);
    const [yMin, yMax] = minMax(ys);

    const mapX = (x: number) => {
      const t = (x - xMin) / (xMax - xMin || 1);
      return padding + t * (width - padding * 2);
    };
    const mapY = (y: number) => {
      const t = (y - yMin) / (yMax - yMin || 1);
      return height - padding - t * (height - padding * 2);
    };

    return {
      width,
      height,
      mapped: points.map((point) => ({
        ...point,
        px: mapX(point.x),
        py: mapY(point.y),
        color: hashColor(point.leafNodeId),
      })),
    };
  }, [points]);

  const clusterCount = useMemo(() => new Set(points.map((point) => point.leafNodeId)).size, [points]);

  const zoomAt = useCallback((cx: number, cy: number, factor: number) => {
    setScale((prevScale) => {
      const nextScale = Math.max(0.6, Math.min(20, prevScale * factor));
      const appliedFactor = nextScale / prevScale;
      setTx((prevTx) => cx - appliedFactor * (cx - prevTx));
      setTy((prevTy) => cy - appliedFactor * (cy - prevTy));
      return nextScale;
    });
  }, []);

  const resetView = useCallback(() => {
    setScale(1);
    setTx(0);
    setTy(0);
  }, []);

  return (
    <section className="pane pane-projection">
      <div className="pane-header">
        <div>
          <h2>Exact Leaf Clusters (Embedded Chunks)</h2>
          <p>
            {points.length} chunk vectors · {clusterCount} clusters
          </p>
        </div>
        <div className="cluster-zoom-controls">
          <button type="button" onClick={() => zoomAt(drawing.width / 2, drawing.height / 2, 1.18)}>
            +
          </button>
          <button type="button" onClick={() => zoomAt(drawing.width / 2, drawing.height / 2, 0.85)}>
            -
          </button>
          <button type="button" onClick={resetView}>
            Reset
          </button>
        </div>
      </div>
      <div className="pane-body cluster-graph-body">
        {points.length === 0 ? (
          <div className="cluster-graph-empty">No `cluster_points.json` found for this run.</div>
        ) : (
          <svg
            className="cluster-graph-svg"
            viewBox={`0 0 ${drawing.width} ${drawing.height}`}
            role="img"
            aria-label="Clustered embedding points"
            onWheel={(event) => {
              event.preventDefault();
              const svg = event.currentTarget;
              const rect = svg.getBoundingClientRect();
              const cx = ((event.clientX - rect.left) / rect.width) * drawing.width;
              const cy = ((event.clientY - rect.top) / rect.height) * drawing.height;
              const rawFactor = Math.exp(-event.deltaY * 0.0016);
              const factor = Math.max(0.852, Math.min(1.08, rawFactor));
              zoomAt(cx, cy, factor);
            }}
          >
            <g transform={`translate(${tx} ${ty}) scale(${scale})`}>
              {drawing.mapped.map((point) => {
                const selectedPoint = selectedChunkId === point.chunkId;
                const selectedCluster = selectedClusterId === point.leafNodeId;
                const faded = Boolean(selectedClusterId) && !selectedCluster;

                return (
                  <circle
                    key={point.chunkId}
                    cx={point.px}
                    cy={point.py}
                    r={selectedPoint ? 6 : 4}
                    fill={point.color}
                    stroke={selectedPoint ? '#1f2f26' : '#ffffff'}
                    strokeWidth={selectedPoint ? 2 : 1}
                    opacity={faded ? 0.25 : selectedCluster ? 0.855 : 0.78}
                    onClick={(event) => {
                      event.stopPropagation();
                      onSelectCluster(point.leafNodeId);
                      onSelectChunk(point.chunkId);
                    }}
                  >
                    <title>{`${point.chunkId} · ${point.leafNodeId}`}</title>
                  </circle>
                );
              })}
            </g>
          </svg>
        )}
      </div>
    </section>
  );
}
