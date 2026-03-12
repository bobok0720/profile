import { memo, useMemo, useState } from 'react';
import {
  Background,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react';
import { scaleLinear } from 'd3-scale';
import type { KBNode, PcaScope, ProjectedPoint } from '../types';
import { gatherMetrics } from '../utils/treeLayout';
import { cohesionStrokeWidth, docCountTone, getLevelColor, nodeSizeFromChunkCount } from '../utils/visual';

interface ProjectionViewProps {
  nodes: KBNode[];
  nodeIndex: Record<string, KBNode>;
  parentById: Record<string, string | null>;
  projectedPoints: ProjectedPoint[];
  passFilterIds: Set<string>;
  selectedId: string | null;
  hoveredId: string | null;
  searchMatchIds: Set<string>;
  showParentLinks: boolean;
  pcaScope: PcaScope;
  selectedParentId: string | null;
  selectedChildNodeIds: Set<string>;
  onSelectNode: (nodeId: string) => void;
  onHoverNode: (nodeId: string | null, x: number, y: number) => void;
}

interface ProjectionNodeData {
  nodeId: string;
  isLeaf: boolean;
  levelColor: string;
  toneColor: string;
  cohesionScore: number;
  dimmed: boolean;
  selected: boolean;
  hovered: boolean;
  matched: boolean;
  childOfSelected: boolean;
  docCount: number;
  size: number;
}

const ProjectionDot = memo(({ data }: NodeProps) => {
  const nodeData = data as unknown as ProjectionNodeData;
  const className = [
    'projection-dot',
    nodeData.isLeaf ? 'projection-dot-leaf' : 'projection-dot-internal',
    nodeData.selected ? 'is-selected' : '',
    nodeData.hovered ? 'is-hovered' : '',
    nodeData.matched ? 'is-matched' : '',
    nodeData.dimmed ? 'is-dimmed' : '',
    nodeData.childOfSelected ? 'is-child-of-selected' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      className={className}
      style={{
        width: nodeData.size,
        height: nodeData.size,
        borderColor: nodeData.toneColor,
        borderWidth: cohesionStrokeWidth(nodeData.cohesionScore),
        backgroundColor: nodeData.levelColor,
      }}
      title={`d${nodeData.docCount}`}
    />
  );
});

ProjectionDot.displayName = 'ProjectionDot';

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

function ProjectionViewInner(props: ProjectionViewProps) {
  const {
    nodes,
    nodeIndex,
    parentById,
    projectedPoints,
    passFilterIds,
    selectedId,
    hoveredId,
    searchMatchIds,
    showParentLinks,
    pcaScope,
    selectedParentId,
    selectedChildNodeIds,
    onSelectNode,
    onHoverNode,
  } = props;

  const [instance, setInstance] = useState<ReactFlowInstance | null>(null);

  const pointById = useMemo(() => {
    const map: Record<string, ProjectedPoint> = {};
    for (const point of projectedPoints) map[point.nodeId] = point;
    return map;
  }, [projectedPoints]);

  const metrics = useMemo(() => gatherMetrics(nodes), [nodes]);

  const flowNodes = useMemo<Node[]>(() => {
    const xs = projectedPoints.map((point) => point.x);
    const ys = projectedPoints.map((point) => point.y);
    const [xMin, xMax] = minMax(xs);
    const [yMin, yMax] = minMax(ys);

    // Compact projection area; React Flow handles pan/zoom on top.
    const scaleX = scaleLinear().domain([xMin, xMax]).range([0, 900]);
    const scaleY = scaleLinear().domain([yMin, yMax]).range([0, 560]);

    const mapped: Node[] = [];
    for (const point of projectedPoints) {
      const node = nodeIndex[point.nodeId];
      if (!node) continue;

      mapped.push({
        id: point.nodeId,
        type: 'projectionDot',
        position: { x: scaleX(point.x), y: scaleY(point.y) },
        data: {
          nodeId: node.nodeId,
          isLeaf: node.isLeaf,
          levelColor: getLevelColor(node.level),
          toneColor: docCountTone(node.docCount, metrics.minDoc, metrics.maxDoc),
          cohesionScore: node.cohesionScore,
          dimmed: !passFilterIds.has(node.nodeId),
          selected: selectedId === node.nodeId,
          hovered: hoveredId === node.nodeId,
          matched: searchMatchIds.has(node.nodeId),
          childOfSelected: selectedChildNodeIds.has(node.nodeId),
          docCount: node.docCount,
          size: Math.max(10, Math.round(nodeSizeFromChunkCount(node, metrics.minChunk, metrics.maxChunk) * 0.38)),
        } as Record<string, unknown>,
        draggable: false,
        selectable: false,
      });
    }
    return mapped;
  }, [metrics.maxChunk, metrics.maxDoc, metrics.minChunk, metrics.minDoc, nodeIndex, passFilterIds, projectedPoints, searchMatchIds, selectedId, hoveredId, selectedChildNodeIds]);

  const flowEdges = useMemo<Edge[]>(() => {
    if (!showParentLinks) return [];

    const edges: Edge[] = [];
    const visibleNodeIds = new Set(flowNodes.map((node) => node.id));

    for (const node of nodes) {
      const parentId = parentById[node.nodeId];
      if (!parentId || !pointById[parentId] || !pointById[node.nodeId]) continue;
      if (!visibleNodeIds.has(parentId) || !visibleNodeIds.has(node.nodeId)) continue;
      if (!passFilterIds.has(parentId) || !passFilterIds.has(node.nodeId)) continue;

      const isParentEdge = Boolean(selectedId) && node.nodeId === selectedId && parentId === selectedParentId;
      const isChildEdge = Boolean(selectedId) && parentId === selectedId;

      edges.push({
        id: `proj-${parentId}-${node.nodeId}`,
        source: parentId,
        target: node.nodeId,
        type: 'straight',
        style: {
          stroke: isParentEdge || isChildEdge ? '#D86B3C' : '#9AACA2',
          strokeWidth: isParentEdge ? 2.3 : isChildEdge ? 1.5 : 1.0,
          opacity: isParentEdge ? 0.98 : isChildEdge ? 0.68 : 0.35,
        },
        selectable: false,
        focusable: false,
      });
    }

    return edges;
  }, [showParentLinks, flowNodes, nodes, parentById, pointById, passFilterIds, selectedId, selectedParentId]);

  return (
    <section className="pane pane-projection">
      <div className="pane-header">
        <div>
          <h2>Centroid Projection (PCA)</h2>
          <p>{flowNodes.length} plotted centroids · scope: {pcaScope}</p>
        </div>
        <div className="projection-legend">
          <span className="legend-item legend-selected" />
          <small>◎ selected centroid</small>
          <span className="legend-item legend-child-centroid" />
          <small>◫ child-node centroids</small>
        </div>
        <button type="button" onClick={() => instance?.fitView({ padding: 0.2, duration: 220 })}>
          Fit
        </button>
      </div>
      <div className="pane-body">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={{ projectionDot: ProjectionDot }}
          onInit={setInstance}
          onNodeClick={(_, node) => onSelectNode(node.id)}
          onNodeMouseEnter={(event, node) => onHoverNode(node.id, event.clientX, event.clientY)}
          onNodeMouseMove={(event, node) => onHoverNode(node.id, event.clientX, event.clientY)}
          onNodeMouseLeave={() => onHoverNode(null, 0, 0)}
          onPaneClick={() => onHoverNode(null, 0, 0)}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          minZoom={0.2}
          maxZoom={3.2}
          nodesConnectable={false}
          elementsSelectable={false}
          nodesDraggable={false}
          proOptions={{ hideAttribution: true }}
        >
          <Background gap={24} size={1} color="#E2E9E3" />
          <Controls showInteractive={false} position="bottom-left" />
        </ReactFlow>
      </div>
    </section>
  );
}

export function ProjectionView(props: ProjectionViewProps) {
  return (
    <ReactFlowProvider>
      <ProjectionViewInner {...props} />
    </ReactFlowProvider>
  );
}
