import { memo, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react';
import { hierarchy, pack } from 'd3-hierarchy';
import type { ChunkRecord, KBNode } from '../types';
import { getLevelColor } from '../utils/visual';

interface ClusterDrilldownViewProps {
  currentClusterId: string;
  drillPath: string[];
  mode: 'clusters' | 'chunks';
  chunkOwnerId: string | null;
  nodeIndex: Record<string, KBNode>;
  childrenById: Record<string, string[]>;
  chunkIds: string[];
  chunkIndex: Record<string, ChunkRecord>;
  selectedClusterId: string | null;
  selectedChunkId: string | null;
  onClusterClick: (nodeId: string) => void;
  onChunkClick: (chunkId: string) => void;
  onBack: () => void;
  onNavigatePath: (nodeId: string) => void;
  onOpenChunksForCluster: (nodeId: string) => void;
  onHoverCluster: (nodeId: string | null, x: number, y: number) => void;
}

interface ClusterBubbleData {
  nodeId: string;
  title: string;
  chunkCount: number;
  docCount: number;
  innerDotCount: number;
  isLeaf: boolean;
  selected: boolean;
  levelColor: string;
  diameter: number;
}

interface OuterClusterFrameData {
  nodeId: string;
  title: string;
  subtitle: string;
  diameter: number;
  innerDotCount: number;
}

interface ChunkTileData {
  chunkId: string;
  preview: string;
  docTitle: string;
  chunkType: string;
  selected: boolean;
}

function buildDotCloud(nodeKey: string, innerDotCount: number, diameter: number): Array<{ left: string; top: string; size: number; opacity: number }> {
  const hash = nodeKey.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0);
  const dots: Array<{ left: string; top: string; size: number; opacity: number }> = [];
  const maxRadius = diameter * 0.36;
  const center = diameter / 2;

  for (let i = 0; i < innerDotCount; i += 1) {
    const angle = (((i * 137.5 + hash) % 360) * Math.PI) / 180;
    const radialBase = Math.sqrt((i + 1) / (innerDotCount + 1)) * maxRadius;
    const jitter = Math.sin((i + 1) * (hash + 0.61)) * (diameter * 0.015);
    const radial = Math.max(2, radialBase + jitter);
    const x = center + Math.cos(angle) * radial;
    const y = center + Math.sin(angle) * radial;
    const size = 2 + ((i + hash) % 3);
    const opacity = 0.34 + (((i + hash) % 5) / 10);

    dots.push({
      left: `${x}px`,
      top: `${y}px`,
      size,
      opacity,
    });
  }

  return dots;
}

const ClusterBubble = memo(({ data }: NodeProps) => {
  const nodeData = data as unknown as ClusterBubbleData;
  const dotStyles = useMemo(() => {
    return buildDotCloud(nodeData.nodeId, nodeData.innerDotCount, nodeData.diameter);
  }, [nodeData.nodeId, nodeData.innerDotCount, nodeData.diameter]);

  return (
    <div
      className={`cluster-bubble ${nodeData.selected ? 'is-selected' : ''} ${nodeData.isLeaf ? 'is-leaf' : ''}`}
      style={{
        width: nodeData.diameter,
        height: nodeData.diameter,
        background: nodeData.levelColor,
      }}
    >
      <div className="cluster-dot-cloud">
        {dotStyles.map((dot, idx) => (
          <span
            key={`${nodeData.nodeId}-dot-${idx}`}
            className="cluster-dot"
            style={{
              left: dot.left,
              top: dot.top,
              width: dot.size,
              height: dot.size,
              opacity: dot.opacity,
            }}
          />
        ))}
      </div>
      <div className="cluster-bubble-overlay">
        <div className="cluster-bubble-title">{nodeData.title}</div>
        <div className="cluster-bubble-meta">c{nodeData.chunkCount} · d{nodeData.docCount}</div>
      </div>
    </div>
  );
});

ClusterBubble.displayName = 'ClusterBubble';

const OuterClusterFrame = memo(({ data }: NodeProps) => {
  const frameData = data as unknown as OuterClusterFrameData;
  const dotStyles = useMemo(
    () => buildDotCloud(frameData.nodeId, frameData.innerDotCount, frameData.diameter),
    [frameData.nodeId, frameData.innerDotCount, frameData.diameter],
  );

  return (
    <div className="outer-cluster-frame" style={{ width: frameData.diameter, height: frameData.diameter }}>
      <div className="cluster-dot-cloud">
        {dotStyles.map((dot, idx) => (
          <span
            key={`${frameData.nodeId}-frame-dot-${idx}`}
            className="cluster-dot"
            style={{
              left: dot.left,
              top: dot.top,
              width: dot.size,
              height: dot.size,
              opacity: dot.opacity * 0.75,
            }}
          />
        ))}
      </div>
      <div className="outer-cluster-overlay">
        <div className="outer-cluster-title">{frameData.title}</div>
        <div className="outer-cluster-subtitle">{frameData.subtitle}</div>
      </div>
    </div>
  );
});

OuterClusterFrame.displayName = 'OuterClusterFrame';

const ChunkTile = memo(({ data }: NodeProps) => {
  const nodeData = data as unknown as ChunkTileData;
  return (
    <div className={`chunk-tile ${nodeData.selected ? 'is-selected' : ''}`}>
      <div className="chunk-tile-id">▤ {nodeData.chunkId}</div>
      <div className="chunk-tile-meta">
        {nodeData.chunkType || 'unknown'} {nodeData.docTitle ? `· ${nodeData.docTitle}` : ''}
      </div>
      <p>{nodeData.preview}</p>
    </div>
  );
});

ChunkTile.displayName = 'ChunkTile';

function compactLabel(node: KBNode): string {
  const keyword = node.keywords[0]?.trim();
  if (keyword && keyword.length > 0) return keyword;
  return node.nodeId.replace(/^node_/, '');
}

function compactText(text: string): string {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (normalized.length <= 130) return normalized;
  return `${normalized.slice(0, 127)}...`;
}

function ClusterDrilldownViewInner(props: ClusterDrilldownViewProps) {
  const {
    currentClusterId,
    drillPath,
    mode,
    chunkOwnerId,
    nodeIndex,
    childrenById,
    chunkIds,
    chunkIndex,
    selectedClusterId,
    selectedChunkId,
    onClusterClick,
    onChunkClick,
    onBack,
    onNavigatePath,
    onOpenChunksForCluster,
    onHoverCluster,
  } = props;

  const [instance, setInstance] = useState<ReactFlowInstance | null>(null);
  const transitionTimeoutRef = useRef<number | null>(null);

  const currentCluster = nodeIndex[currentClusterId];
  const clusterChildren = childrenById[currentClusterId] ?? [];
  const activeChunkOwnerId = chunkOwnerId ?? currentClusterId;
  const activeChunkOwner = nodeIndex[activeChunkOwnerId];

  const flowNodes = useMemo<Node[]>(() => {
    if (mode === 'clusters') {
      const items = clusterChildren
        .map((clusterId) => nodeIndex[clusterId])
        .filter((node): node is KBNode => Boolean(node))
        .map((node) => ({
          id: node.nodeId,
          value: Math.max(1, node.chunkCount),
          node,
        }));

      const outerDiameter = 640;
      const outerPadding = 44;
      const frameId = `frame-${currentClusterId}`;
      const centerX = 560;
      const centerY = 360;
      const outerX = centerX - outerDiameter / 2;
      const outerY = centerY - outerDiameter / 2;

      const frameNode: Node = {
        id: frameId,
        type: 'outerClusterFrame',
        position: { x: outerX, y: outerY },
        draggable: false,
        selectable: false,
        data: {
          nodeId: currentClusterId,
          title: currentCluster ? compactLabel(currentCluster) : currentClusterId,
          subtitle: `${items.length} inner clusters`,
          diameter: outerDiameter,
          innerDotCount: Math.max(30, Math.min(170, Math.max(1, items.length) * 7)),
        } as Record<string, unknown>,
      };

      if (items.length === 0) {
        return [frameNode];
      }

      const root = hierarchy<{ children?: Array<{ id: string; value: number; node: KBNode }>; value: number }>({
        value: 0,
        children: items,
      }).sum((d) => d.value);

      const packedRoot = pack<typeof root.data>()
        .size([outerDiameter - outerPadding * 2, outerDiameter - outerPadding * 2])
        .padding(15)(root as any);
      const packedChildren = (packedRoot.children ?? []) as unknown as Array<{
        data?: { id?: string; value?: number; node?: KBNode };
        x?: number;
        y?: number;
        r?: number;
      }>;

      const childNodes = packedChildren
        .filter(
          (child): child is { data: { id: string; value: number; node: KBNode }; x: number; y: number; r: number } =>
            Boolean(child.data?.node) &&
            Number.isFinite(child.x) &&
            Number.isFinite(child.y) &&
            Number.isFinite(child.r),
        )
        .map((child) => {
          const node = child.data.node;
          const radius = Math.max(46, Math.round(child.r));

          return {
            id: node.nodeId,
            type: 'clusterBubble',
            position: {
              x: outerX + outerPadding + child.x - radius,
              y: outerY + outerPadding + child.y - radius,
            },
            draggable: false,
            selectable: false,
            data: {
              nodeId: node.nodeId,
              title: compactLabel(node),
              chunkCount: node.chunkCount,
              docCount: node.docCount,
              innerDotCount: Math.max(
                10,
                Math.min(
                  110,
                  (childrenById[node.nodeId]?.length ?? 0) > 0
                    ? (childrenById[node.nodeId]?.length ?? 0) * 7
                    : Math.round(Math.sqrt(Math.max(1, node.chunkCount)) * 3.2),
                ),
              ),
              isLeaf: node.isLeaf,
              selected: selectedClusterId === node.nodeId,
              levelColor: getLevelColor(node.level),
              diameter: radius * 2,
            } as Record<string, unknown>,
          };
        });

      return [frameNode, ...childNodes];
    }

    const cols = Math.max(2, Math.min(6, Math.ceil(Math.sqrt(Math.max(1, chunkIds.length)))));
    const gapX = 220;
    const gapY = 128;

    return chunkIds.map((chunkId, index) => {
      const chunk = chunkIndex[chunkId];
      return {
        id: chunkId,
        type: 'chunkTile',
        position: {
          x: (index % cols) * gapX,
          y: Math.floor(index / cols) * gapY,
        },
        draggable: false,
        selectable: false,
        data: {
          chunkId,
          preview: chunk ? compactText(chunk.text) : 'Chunk text unavailable.',
          docTitle: chunk?.docTitle ?? '',
          chunkType: chunk?.chunkType ?? '',
          selected: selectedChunkId === chunkId,
        } as Record<string, unknown>,
      };
    });
  }, [mode, clusterChildren, currentClusterId, currentCluster, nodeIndex, childrenById, chunkIds, chunkIndex, selectedClusterId, selectedChunkId]);

  useEffect(() => {
    return () => {
      if (transitionTimeoutRef.current !== null) {
        window.clearTimeout(transitionTimeoutRef.current);
        transitionTimeoutRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!instance) return;
    instance.fitView({ padding: 0.2, duration: 520 });
  }, [instance, flowNodes, mode, currentClusterId, activeChunkOwnerId]);

  return (
    <section className="pane pane-drilldown">
      <div className="pane-header">
        <div>
          <h2>{mode === 'clusters' ? 'Cluster Drilldown' : 'Cluster Chunks'}</h2>
          <p>
            {mode === 'clusters'
              ? `Inside ◫ ${currentCluster ? compactLabel(currentCluster) : currentClusterId}`
              : `Chunks for ◫ ${activeChunkOwner ? compactLabel(activeChunkOwner) : activeChunkOwnerId}`}
          </p>
        </div>
        <div className="drill-actions">
          <button type="button" onClick={onBack}>
            Back
          </button>
          {mode === 'clusters' && (
            <button type="button" onClick={() => onOpenChunksForCluster(currentClusterId)}>
              View Chunks
            </button>
          )}
          <button type="button" onClick={() => instance?.fitView({ padding: 0.2, duration: 220 })}>
            Fit
          </button>
        </div>
      </div>

      <div className="drill-breadcrumb">
        {drillPath.map((nodeId) => {
          const node = nodeIndex[nodeId];
          const isCurrent = mode === 'clusters' && nodeId === currentClusterId;
          return (
            <button
              key={nodeId}
              type="button"
              className={isCurrent ? 'is-current' : ''}
              onClick={() => {
                if (isCurrent) {
                  onOpenChunksForCluster(nodeId);
                } else {
                  onNavigatePath(nodeId);
                }
              }}
            >
              ◫ {node ? compactLabel(node) : nodeId}
            </button>
          );
        })}
        {mode === 'chunks' && (
          <span>
            ▤ chunks ({chunkIds.length})
          </span>
        )}
      </div>

      <div className="pane-body">
        {mode === 'clusters' && flowNodes.length === 0 ? (
          <div className="drill-empty">
            <p>No child clusters at this level.</p>
            <button type="button" onClick={() => onOpenChunksForCluster(currentClusterId)}>
              Show chunks that build this cluster
            </button>
          </div>
        ) : mode === 'chunks' && flowNodes.length === 0 ? (
          <div className="drill-empty">
            <p>No chunks found for this cluster.</p>
          </div>
        ) : (
          <ReactFlow
            nodes={flowNodes}
            edges={[]}
            nodeTypes={{ clusterBubble: ClusterBubble, outerClusterFrame: OuterClusterFrame, chunkTile: ChunkTile }}
            onInit={setInstance}
            onNodeClick={(_, node) => {
              if (mode === 'clusters') {
                if (node.id.startsWith('frame-')) {
                  onOpenChunksForCluster(currentClusterId);
                  return;
                }
                if (transitionTimeoutRef.current !== null) {
                  window.clearTimeout(transitionTimeoutRef.current);
                  transitionTimeoutRef.current = null;
                }

                if (!instance) {
                  onClusterClick(node.id);
                  return;
                }

                const rawData = node.data as Record<string, unknown>;
                const diameter = typeof rawData.diameter === 'number' && rawData.diameter > 0 ? rawData.diameter : 120;
                instance.fitBounds(
                  {
                    x: node.position.x,
                    y: node.position.y,
                    width: diameter,
                    height: diameter,
                  },
                  { padding: 0.18, duration: 420 },
                );

                transitionTimeoutRef.current = window.setTimeout(() => {
                  onClusterClick(node.id);
                  transitionTimeoutRef.current = null;
                }, 360);
              } else {
                onChunkClick(node.id);
              }
            }}
            onNodeMouseEnter={(event, node) => {
              if (mode === 'clusters' && !node.id.startsWith('frame-')) {
                onHoverCluster(node.id, event.clientX, event.clientY);
              }
            }}
            onNodeMouseMove={(event, node) => {
              if (mode === 'clusters' && !node.id.startsWith('frame-')) {
                onHoverCluster(node.id, event.clientX, event.clientY);
              }
            }}
            onNodeMouseLeave={() => onHoverCluster(null, 0, 0)}
            onPaneClick={() => onHoverCluster(null, 0, 0)}
            minZoom={0.2}
            maxZoom={2.6}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={22} size={1} color="#dce6df" />
            <Controls showInteractive={false} position="bottom-left" />
          </ReactFlow>
        )}
      </div>
    </section>
  );
}

export function ClusterDrilldownView(props: ClusterDrilldownViewProps) {
  return (
    <ReactFlowProvider>
      <ClusterDrilldownViewInner {...props} />
    </ReactFlowProvider>
  );
}
