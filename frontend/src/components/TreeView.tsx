import { memo, useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  ReactFlowProvider,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react';
import type { KBNode, NodeStructureStats } from '../types';
import { computeTreeLayout, gatherMetrics } from '../utils/treeLayout';
import { cohesionStrokeWidth, docCountTone, getLevelColor, nodeSizeFromChunkCount } from '../utils/visual';

interface TreeViewProps {
  rootId: string;
  nodeIndex: Record<string, KBNode>;
  nodes: KBNode[];
  childrenById: Record<string, string[]>;
  expandedIds: Set<string>;
  treeVisibleIds: Set<string>;
  passFilterIds: Set<string>;
  selectedId: string | null;
  hoveredId: string | null;
  searchMatchIds: Set<string>;
  selectedStructure: NodeStructureStats;
  onSelectNode: (nodeId: string) => void;
  onToggleNode: (nodeId: string) => void;
  onHoverNode: (nodeId: string | null, x: number, y: number) => void;
}

interface TreeNodeData {
  nodeId: string;
  title: string;
  isLeaf: boolean;
  chunkCount: number;
  docCount: number;
  cohesionScore: number;
  levelColor: string;
  toneColor: string;
  hiddenChildCount: number;
  dimmed: boolean;
  matched: boolean;
  selected: boolean;
  hovered: boolean;
  width: number;
  height: number;
}

const TreeNodeCard = memo(({ data }: NodeProps) => {
  const nodeData = data as unknown as TreeNodeData;
  const borderWidth = cohesionStrokeWidth(nodeData.cohesionScore);
  const className = [
    'tree-node-card',
    nodeData.isLeaf ? 'tree-node-leaf' : 'tree-node-internal',
    nodeData.selected ? 'is-selected' : '',
    nodeData.hovered ? 'is-hovered' : '',
    nodeData.matched ? 'is-matched' : '',
    nodeData.dimmed ? 'is-dimmed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      className={className}
      style={{
        width: nodeData.width,
        height: nodeData.height,
        borderColor: nodeData.toneColor,
        borderWidth,
        backgroundColor: nodeData.levelColor,
      }}
    >
      <div className="tree-node-title">{nodeData.title}</div>
      <div className="tree-node-meta">c{nodeData.chunkCount} · d{nodeData.docCount}</div>
      {nodeData.hiddenChildCount > 0 && <div className="tree-node-hidden">+{nodeData.hiddenChildCount}</div>}
    </div>
  );
});

TreeNodeCard.displayName = 'TreeNodeCard';

function TreeViewInner(props: TreeViewProps) {
  const {
    rootId,
    nodeIndex,
    nodes,
    childrenById,
    expandedIds,
    treeVisibleIds,
    passFilterIds,
    selectedId,
    hoveredId,
    searchMatchIds,
    selectedStructure,
    onSelectNode,
    onToggleNode,
    onHoverNode,
  } = props;

  const [instance, setInstance] = useState<ReactFlowInstance | null>(null);

  const metrics = useMemo(() => gatherMetrics(nodes), [nodes]);

  const layout = useMemo(
    () => computeTreeLayout(rootId, childrenById, treeVisibleIds, expandedIds),
    [rootId, childrenById, treeVisibleIds, expandedIds],
  );

  const flowNodes = useMemo<Node[]>(() => {
    const mapped: Node[] = [];
    for (const layoutNode of layout.nodes) {
      const node = nodeIndex[layoutNode.id];
      if (!node) continue;

      const baseSize = nodeSizeFromChunkCount(node, metrics.minChunk, metrics.maxChunk);
      const width = node.isLeaf ? baseSize : Math.max(76, Math.round(baseSize * 1.45));
      const height = node.isLeaf ? baseSize : Math.max(42, Math.round(baseSize * 0.78));
      const title = node.keywords[0] ?? node.nodeId.replace(/^node_/, '');

      mapped.push({
        id: node.nodeId,
        type: 'treeNode',
        data: {
          nodeId: node.nodeId,
          title,
          isLeaf: node.isLeaf,
          chunkCount: node.chunkCount,
          docCount: node.docCount,
          cohesionScore: node.cohesionScore,
          levelColor: getLevelColor(node.level),
          toneColor: docCountTone(node.docCount, metrics.minDoc, metrics.maxDoc),
          hiddenChildCount: layoutNode.hiddenChildCount,
          dimmed: !passFilterIds.has(node.nodeId),
          matched: searchMatchIds.has(node.nodeId),
          selected: selectedId === node.nodeId,
          hovered: hoveredId === node.nodeId,
          width,
          height,
        } as Record<string, unknown>,
        position: { x: layoutNode.x, y: layoutNode.y },
        draggable: false,
        selectable: false,
      });
    }
    return mapped;
  }, [layout.nodes, metrics.minChunk, metrics.maxChunk, metrics.minDoc, metrics.maxDoc, nodeIndex, passFilterIds, searchMatchIds, selectedId, hoveredId]);

  const flowEdges = useMemo<Edge[]>(() => {
    return layout.links.map((link) => ({
      id: `${link.sourceId}-${link.targetId}`,
      source: link.sourceId,
      target: link.targetId,
      type: 'smoothstep',
      animated: false,
      markerEnd: { type: MarkerType.ArrowClosed, width: 10, height: 10, color: '#7A8B80' },
      style: {
        strokeWidth: 1.1,
        stroke: '#8AA598',
        opacity: 0.72,
      },
      selectable: false,
      focusable: false,
    }));
  }, [layout.links]);

  return (
    <section className="pane pane-tree">
      <div className="pane-header">
        <div>
          <h2>Hierarchy</h2>
          <p>{flowNodes.length} visible nodes</p>
        </div>
        <button type="button" onClick={() => instance?.fitView({ padding: 0.2, duration: 240 })}>
          Fit
        </button>
      </div>
      <div className="hierarchy-chip-row">
        <span className="hierarchy-chip-label">Direct children:</span>
        <span className="hierarchy-chip hierarchy-chip-node">◫ node ×{selectedStructure.directChildNodeCount}</span>
        <span className="hierarchy-chip hierarchy-chip-chunk">▤ chunk ×{selectedStructure.directChildChunkCount}</span>
      </div>
      <div className="pane-body">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={{ treeNode: TreeNodeCard }}
          onInit={setInstance}
          onNodeClick={(_, node) => {
            onSelectNode(node.id);
            // Progressive disclosure: keep tree compact by toggling branch visibility on click.
            if ((childrenById[node.id]?.length ?? 0) > 0) onToggleNode(node.id);
          }}
          onNodeMouseEnter={(event, node) => onHoverNode(node.id, event.clientX, event.clientY)}
          onNodeMouseMove={(event, node) => onHoverNode(node.id, event.clientX, event.clientY)}
          onNodeMouseLeave={() => onHoverNode(null, 0, 0)}
          onPaneClick={() => onHoverNode(null, 0, 0)}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          minZoom={0.2}
          maxZoom={1.8}
          nodesConnectable={false}
          elementsSelectable={false}
          nodesDraggable={false}
          proOptions={{ hideAttribution: true }}
          defaultEdgeOptions={{ type: 'smoothstep' }}
        >
          <Background gap={20} size={1} color="#D5E0D8" />
          <Controls showInteractive={false} position="bottom-left" />
        </ReactFlow>
      </div>
    </section>
  );
}

export function TreeView(props: TreeViewProps) {
  return (
    <ReactFlowProvider>
      <TreeViewInner {...props} />
    </ReactFlowProvider>
  );
}
