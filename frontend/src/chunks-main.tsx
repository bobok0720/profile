import React from 'react';
import ReactDOM from 'react-dom/client';
import ChunkInspectorPage from './pages/ChunkInspectorPage';
import './styles.css';

ReactDOM.createRoot(document.getElementById('chunk-root')!).render(
  <React.StrictMode>
    <ChunkInspectorPage />
  </React.StrictMode>,
);
