import type { FilterState, GraphMode, KBNode, PcaScope } from '../types';

interface ControlBarProps {
  filterState: FilterState;
  maxLevel: number;
  query: string;
  searchResults: KBNode[];
  showParentLinks: boolean;
  pcaScope: PcaScope;
  graphMode: GraphMode;
  onFilterChange: (next: FilterState) => void;
  onQueryChange: (value: string) => void;
  onSelectSearchResult: (nodeId: string) => void;
  onToggleParentLinks: (value: boolean) => void;
  onPcaScopeChange: (value: PcaScope) => void;
  onGraphModeChange: (value: GraphMode) => void;
}

export function ControlBar(props: ControlBarProps) {
  const {
    filterState,
    maxLevel,
    query,
    searchResults,
    showParentLinks,
    pcaScope,
    graphMode,
    onFilterChange,
    onQueryChange,
    onSelectSearchResult,
    onToggleParentLinks,
    onPcaScopeChange,
    onGraphModeChange,
  } = props;

  return (
    <section className="control-bar">
      <div className="control-row">
        <label className="control-label search-control">
          <span>Search</span>
          <input
            value={query}
            onChange={(event) => onQueryChange(event.target.value)}
            placeholder="keyword, summary text, or node_id"
          />
        </label>

        <label className="control-label">
          <span>Level Min</span>
          <input
            type="number"
            value={filterState.levelMin}
            min={0}
            max={filterState.levelMax}
            onChange={(event) =>
              onFilterChange({
                ...filterState,
                levelMin: Math.max(0, Math.min(Number(event.target.value) || 0, filterState.levelMax)),
              })
            }
          />
        </label>

        <label className="control-label">
          <span>Level Max</span>
          <input
            type="number"
            value={filterState.levelMax}
            min={filterState.levelMin}
            max={maxLevel}
            onChange={(event) =>
              onFilterChange({
                ...filterState,
                levelMax: Math.max(filterState.levelMin, Math.min(Number(event.target.value) || 0, maxLevel)),
              })
            }
          />
        </label>

        <label className="control-label">
          <span>Min Cohesion</span>
          <input
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={filterState.cohesionMin}
            onChange={(event) =>
              onFilterChange({
                ...filterState,
                cohesionMin: Math.max(0, Math.min(1, Number(event.target.value) || 0)),
              })
            }
          />
        </label>

        <label className="control-label">
          <span>Min Chunks</span>
          <input
            type="number"
            min={0}
            step={1}
            value={filterState.minChunkCount}
            onChange={(event) =>
              onFilterChange({
                ...filterState,
                minChunkCount: Math.max(0, Number(event.target.value) || 0),
              })
            }
          />
        </label>

        <label className="control-label">
          <span>Node Type</span>
          <select
            value={filterState.nodeType}
            onChange={(event) =>
              onFilterChange({
                ...filterState,
                nodeType: event.target.value as FilterState['nodeType'],
              })
            }
          >
            <option value="all">All</option>
            <option value="leaf">Leaf only</option>
            <option value="internal">Internal only</option>
          </select>
        </label>

        <label className="control-toggle">
          <input
            type="checkbox"
            checked={showParentLinks}
            onChange={(event) => onToggleParentLinks(event.target.checked)}
          />
          <span>Projection parent links</span>
        </label>

        <label className="control-label">
          <span>Graph</span>
          <select value={graphMode} onChange={(event) => onGraphModeChange(event.target.value as GraphMode)}>
            <option value="clusters">Exact leaf clusters</option>
            <option value="centroids">Centroid projection</option>
          </select>
        </label>

        <label className="control-label">
          <span>PCA Scope</span>
          <select value={pcaScope} onChange={(event) => onPcaScopeChange(event.target.value as PcaScope)}>
            <option value="global">Global (all centroids)</option>
            <option value="filtered">Filtered nodes only</option>
          </select>
        </label>
      </div>

      {query.trim().length > 0 && (
        <div className="search-results">
          {searchResults.length === 0 ? (
            <span className="search-empty">No search matches</span>
          ) : (
            searchResults.slice(0, 12).map((node) => (
              <button key={node.nodeId} type="button" onClick={() => onSelectSearchResult(node.nodeId)}>
                {node.nodeId.replace(/^node_/, '')}
              </button>
            ))
          )}
        </div>
      )}
    </section>
  );
}
