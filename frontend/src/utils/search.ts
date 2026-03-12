import type { KBNode } from '../types';

export interface SearchResult {
  nodeId: string;
  score: number;
}

function textIncludes(text: string, query: string): boolean {
  return text.toLowerCase().includes(query);
}

export function searchNodes(nodeIndex: Record<string, KBNode>, query: string): SearchResult[] {
  const trimmed = query.trim().toLowerCase();
  if (!trimmed) return [];

  const results: SearchResult[] = [];

  for (const node of Object.values(nodeIndex)) {
    let score = 0;

    if (node.nodeId.toLowerCase() === trimmed) score += 200;
    else if (textIncludes(node.nodeId, trimmed)) score += 120;

    if (node.summary && textIncludes(node.summary, trimmed)) score += 80;

    for (const keyword of node.keywords) {
      if (keyword.toLowerCase() === trimmed) score += 90;
      else if (textIncludes(keyword, trimmed)) score += 60;
    }

    if (score > 0) {
      results.push({ nodeId: node.nodeId, score });
    }
  }

  return results.sort((a, b) => b.score - a.score || a.nodeId.localeCompare(b.nodeId));
}
