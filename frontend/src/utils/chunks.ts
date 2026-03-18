import type { ChunkRecord } from '../types';

interface RawChunkLine {
  chunk_id?: unknown;
  doc_id?: unknown;
  doc_source_path?: unknown;
  text?: unknown;
  doc_title?: unknown;
  chunk_index?: unknown;
  token_count?: unknown;
  prev_chunk_id?: unknown;
  next_chunk_id?: unknown;
  section_path?: unknown;
  major_section?: unknown;
  subsection?: unknown;
  chunk_type?: unknown;
  is_appendix?: unknown;
  is_reference?: unknown;
  is_heading?: unknown;
  retrieval_priority?: unknown;
  index_tier?: unknown;
}

function normalizeChunkLine(raw: RawChunkLine): ChunkRecord | null {
  if (typeof raw.chunk_id !== 'string' || raw.chunk_id.trim().length === 0) return null;

  return {
    chunkId: raw.chunk_id,
    docId: typeof raw.doc_id === 'string' ? raw.doc_id : 'unknown_doc',
    docSourcePath: typeof raw.doc_source_path === 'string' ? raw.doc_source_path : '',
    text: typeof raw.text === 'string' ? raw.text : '',
    docTitle: typeof raw.doc_title === 'string' ? raw.doc_title : '',
    chunkIndex: typeof raw.chunk_index === 'number' && Number.isFinite(raw.chunk_index) ? raw.chunk_index : -1,
    tokenCount: typeof raw.token_count === 'number' && Number.isFinite(raw.token_count) ? raw.token_count : 0,
    prevChunkId: typeof raw.prev_chunk_id === 'string' ? raw.prev_chunk_id : null,
    nextChunkId: typeof raw.next_chunk_id === 'string' ? raw.next_chunk_id : null,
    sectionPath: Array.isArray(raw.section_path) ? raw.section_path.filter((item): item is string => typeof item === 'string') : [],
    majorSection: typeof raw.major_section === 'string' ? raw.major_section : '',
    subsection: typeof raw.subsection === 'string' ? raw.subsection : '',
    chunkType: typeof raw.chunk_type === 'string' ? raw.chunk_type : '',
    isAppendix: Boolean(raw.is_appendix),
    isReference: Boolean(raw.is_reference),
    isHeading: Boolean(raw.is_heading),
    retrievalPriority: typeof raw.retrieval_priority === 'string' ? raw.retrieval_priority : 'normal',
    indexTier: typeof raw.index_tier === 'string' ? raw.index_tier : 'primary',
  };
}

function parseJsonlToIndex(rawText: string): Record<string, ChunkRecord> {
  const index: Record<string, ChunkRecord> = {};
  const lines = rawText.split('\n');

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    try {
      const parsed = JSON.parse(trimmed) as RawChunkLine;
      const normalized = normalizeChunkLine(parsed);
      if (normalized) index[normalized.chunkId] = normalized;
    } catch {
      // Ignore malformed lines and continue parsing the rest of the file.
    }
  }

  return index;
}

export async function loadChunkIndex(basePath?: string): Promise<Record<string, ChunkRecord>> {
  const normalizedBase = (basePath || '').replace(/\/+$/, '');
  const dynamicCandidates =
    normalizedBase.length > 0
      ? [`${normalizedBase}/chunks.json`, `${normalizedBase}/chunks.jsonl`]
      : [];
  const candidates = [...dynamicCandidates, '/data/chunks.json', '/data/chunks.jsonl'];

  for (const url of candidates) {
    try {
      const response = await fetch(url);
      if (!response.ok) continue;

      if (url.endsWith('.json')) {
        const payload = (await response.json()) as Array<RawChunkLine>;
        if (!Array.isArray(payload)) continue;

        const index: Record<string, ChunkRecord> = {};
        for (const item of payload) {
          const normalized = normalizeChunkLine(item);
          if (normalized) index[normalized.chunkId] = normalized;
        }
        return index;
      }

      const text = await response.text();
      return parseJsonlToIndex(text);
    } catch {
      // Try next candidate.
    }
  }

  return {};
}
