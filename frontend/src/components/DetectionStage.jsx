import React, { useState } from 'react';

const COLORS = ['#38bdf8', '#f59e0b', '#10b981'];
const PLACEHOLDERS = {
  SEF: ['C2', 'C3', 'C4'],
  PAN: ['Canine #33', '1st Premolar #34', '2nd/3rd Molar'],
};

export default function DetectionStage({ data, previewUrl, modality }) {
  const [hoverIdx, setHoverIdx] = useState(null);
  const [bri, setBri] = useState(100);
  const [con, setCon] = useState(100);
  const [showRoi, setShowRoi] = useState(true);

  const det = data?.step1_detection || null;
  const imgSrc = det ? det.original_image_b64 : previewUrl;

  return (
    <section className="card">
      <div className="card-head">
        <div className="card-title">
          <span className="step-tag">01</span>
          <span>{modality === 'SEF' ? 'Vertebrae Detection (C2, C3, C4)' : 'Dental ROI Detection'}</span>
        </div>
        {det && <span className="card-sub">{det.detector}</span>}
      </div>

      <div className="card-body">
        <div className="det-grid">
          <div>
            <div className="toolbar">
              <div className="sliders">
                <label>
                  BRI
                  <input type="range" min="60" max="160" value={bri} onChange={(e) => setBri(Number(e.target.value))} />
                </label>
                <label>
                  CON
                  <input type="range" min="60" max="180" value={con} onChange={(e) => setCon(Number(e.target.value))} />
                </label>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                {det && (
                  <button type="button" className="mini-btn" onClick={() => setShowRoi((v) => !v)}>
                    {showRoi ? 'Hide Boxes' : 'Show Boxes'}
                  </button>
                )}
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => {
                    setBri(100);
                    setCon(100);
                  }}
                >
                  Reset
                </button>
              </div>
            </div>

            <div className="viewer">
              <div className="viewer-inner">
                <img src={imgSrc} alt="Radiograph" style={{ filter: `brightness(${bri}%) contrast(${con}%)` }} />
                {det && showRoi && (
                  <svg className="viewer-svg" viewBox="0 0 1000 1000" preserveAspectRatio="none">
                    {det.regions.map((r, i) => {
                      const b = r.bbox_norm;
                      const c = COLORS[i % 3];
                      const active = hoverIdx === i;
                      return (
                        <g key={r.id}>
                          <rect
                            x={b.x1 * 1000}
                            y={b.y1 * 1000}
                            width={(b.x2 - b.x1) * 1000}
                            height={(b.y2 - b.y1) * 1000}
                            fill={active ? `${c}26` : 'none'}
                            stroke={c}
                            strokeWidth={active ? 5 : 3}
                          />
                          <rect
                            x={b.x1 * 1000}
                            y={Math.max(0, b.y1 * 1000 - 26)}
                            width={Math.max(58, r.label.length * 13)}
                            height={24}
                            fill={c}
                          />
                          <text
                            x={b.x1 * 1000 + 6}
                            y={Math.max(17, b.y1 * 1000 - 8)}
                            fill="#05070a"
                            fontSize="16"
                            fontWeight="700"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            {r.label}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
            </div>
          </div>

          <div className="roi-grid">
            {det
              ? det.regions.map((r, i) => (
                  <div
                    key={r.id}
                    className={`roi ${hoverIdx === i ? 'hi' : ''}`}
                    onMouseEnter={() => setHoverIdx(i)}
                    onMouseLeave={() => setHoverIdx(null)}
                  >
                    <div className="roi-head">
                      <span style={{ borderLeft: `3px solid ${COLORS[i % 3]}`, paddingLeft: 6 }}>{r.label}</span>
                      <span className="roi-conf">
                        {r.confidence != null ? `${(r.confidence * 100).toFixed(0)}%` : r.crop_size}
                      </span>
                    </div>
                    <div className="roi-img">
                      <img src={r.image_b64} alt={r.label} style={{ filter: `brightness(${bri}%) contrast(${con}%)` }} />
                    </div>
                    <div className="roi-stats">
                      {Object.entries(r.metrics || {}).map(([k, v]) => (
                        <div className="stat" key={k}>
                          <span>{k}</span>
                          <b>{v}</b>
                        </div>
                      ))}
                    </div>
                  </div>
                ))
              : PLACEHOLDERS[modality].map((name, i) => (
                  <div className="roi" key={name}>
                    <div className="roi-head">
                      <span style={{ borderLeft: `3px solid ${COLORS[i % 3]}`, paddingLeft: 6 }}>{name}</span>
                    </div>
                    <div className="roi-empty">—</div>
                  </div>
                ))}
          </div>
        </div>
      </div>
    </section>
  );
}
