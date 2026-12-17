import React from 'react';

function StageBox({ title, block, showAdj }) {
  const pred = block.predicted_idx;
  return (
    <div className="stage-box">
      <div className="stage-top">
        <div>
          <div className="stage-kind">{title}</div>
          <div className="stage-val">{block.predicted_label}</div>
        </div>
        <div className="stage-pct">{block.confidence.toFixed(1)}%</div>
      </div>
      <div className="bars">
        {block.probabilities.map((p, idx) => {
          const isTop = idx === pred;
          const isAdj = showAdj && !isTop && Math.abs(idx - pred) === 1;
          return (
            <div className={`bar-row ${isTop ? 'top' : ''} ${isAdj ? 'adj' : ''}`} key={p.code}>
              <span>{p.code}</span>
              <div className="track">
                <div className="fill" style={{ width: `${Math.min(100, p.prob)}%` }} />
              </div>
              <span style={{ textAlign: 'right' }}>{p.prob.toFixed(1)}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function StagingStage({ data }) {
  const st = data.step2_staging;
  return (
    <section className="card">
      <div className="card-head">
        <div className="card-title">
          <span className="step-tag">02</span>
          <span>Stage Prediction (3 / 5 / 9)</span>
        </div>
        <span className="card-sub">{st.architecture}</span>
      </div>
      <div className="card-body">
        <div className="stage-grid">
          <StageBox title="3-Class" block={st.stage_3} showAdj={false} />
          <StageBox title="5-Class" block={st.stage_5} showAdj={true} />
          <StageBox title="9-Stage" block={st.stage_9} showAdj={true} />
        </div>
      </div>
    </section>
  );
}
