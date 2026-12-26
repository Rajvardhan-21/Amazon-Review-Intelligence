import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

export default function PlotlyChart({ data, layout = {}, config = {}, className = 'w-full h-[320px]' }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !data) return;

    const mergedLayout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(15,23,42,0.35)',
      font: { color: '#CBD5E1', family: 'Inter, system-ui, sans-serif', size: 12 },
      margin: { t: 36, r: 24, b: 48, l: 54 },
      autosize: true,
      ...layout,
    };

    const mergedConfig = {
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    };

    Plotly.newPlot(el, data, mergedLayout, mergedConfig);

    const handleResize = () => {
      try {
        Plotly.Plots.resize(el);
      } catch {}
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
      try {
        Plotly.purge(el);
      } catch {}
    };
  }, [data, layout, config]);

  return <div ref={containerRef} className={className} />;
}
