import type { KBNode } from '../types';

interface NodeTooltipProps {
  node: KBNode | null;
  x: number;
  y: number;
}

export function NodeTooltip({ node, x, y }: NodeTooltipProps) {
  if (!node) return null;

  const summary = node.summary.length > 200 ? `${node.summary.slice(0, 197)}...` : node.summary;

  return (
    <div className="node-tooltip" style={{ left: x + 12, top: y + 12 }}>
      <div className="tooltip-id">{node.nodeId}</div>
      <div className="tooltip-summary">{summary || 'No summary available.'}</div>
      <div className="tooltip-row">
        <span>keywords</span>
        <strong>{node.keywords.slice(0, 6).join(', ') || '-'}</strong>
      </div>
      <div className="tooltip-row">
        <span>chunks</span>
        <strong>{node.chunkCount}</strong>
      </div>
      <div className="tooltip-row">
        <span>docs</span>
        <strong>{node.docCount}</strong>
      </div>
      <div className="tooltip-row">
        <span>cohesion</span>
        <strong>{node.cohesionScore.toFixed(3)}</strong>
      </div>
    </div>
  );
}
