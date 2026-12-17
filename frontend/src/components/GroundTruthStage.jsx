import React, { useState } from 'react';

const OPT_3 = ['X (Pre-peak)', 'Y (Peak)', 'Z (Post-peak)'];
const OPT_5 = ['Group A', 'Group B', 'Group C (Peak)', 'Group D', 'Group E'];
const OPT_9 = ['PP2=', 'MP3=', 'Pisi', 'S', 'MP3 cap', 'DP3u', 'PP3u', 'MP3u', 'RU'];

function StatusPill({ delta }) {
  if (delta === 0) return <span className="pill ok">Exact Match</span>;
  if (Math.abs(delta) === 1) return <span className="pill tol">±1 Stage ({delta > 0 ? '+1' : '-1'})</span>;
  return <span className="pill diff">Diff ({delta > 0 ? `+${delta}` : delta})</span>;
}

export default function GroundTruthStage({ data }) {
  const { step2_staging: st, step3_ground_truth: gt, clinical_inputs: clin, patient_id: pid } = data;
  const [m3, setM3] = useState('');
  const [m5, setM5] = useState('');
  const [m9, setM9] = useState('');

  const mkRow = (sys, predLbl, predIdx, gtLbl, gtIdx) => ({
    sys,
    predLbl,
    gtLbl: gtIdx !== '' && gtIdx != null ? gtLbl : '—',
    delta: gtIdx !== '' && gtIdx != null ? predIdx - Number(gtIdx) : null,
  });

  const rows =
    gt.found && gt.ground_truth
      ? [
          mkRow('3-Class', st.stage_3.predicted_label, st.stage_3.predicted_idx, gt.ground_truth.stage_3_label, gt.ground_truth.stage_3_idx),
          mkRow('5-Class', st.stage_5.predicted_label, st.stage_5.predicted_idx, gt.ground_truth.stage_5_label, gt.ground_truth.stage_5_idx),
          mkRow('9-Stage', st.stage_9.predicted_label, st.stage_9.predicted_idx, gt.ground_truth.stage_9_label, gt.ground_truth.stage_9_idx),
        ]
      : [
          mkRow('3-Class', st.stage_3.predicted_label, st.stage_3.predicted_idx, m3 !== '' ? OPT_3[m3] : '—', m3),
          mkRow('5-Class', st.stage_5.predicted_label, st.stage_5.predicted_idx, m5 !== '' ? OPT_5[m5] : '—', m5),
          mkRow('9-Stage', st.stage_9.predicted_label, st.stage_9.predicted_idx, m9 !== '' ? OPT_9[m9] : '—', m9),
        ];

  return (
    <section className="card">
      <div className="card-head">
        <div className="card-title">
          <span className="step-tag">03</span>
          <span>Ground Truth</span>
        </div>
        <span className="card-sub">
          ID {pid} · {clin.gender_label} · {clin.age_years}y ({clin.age_months}m)
        </span>
      </div>

      <div className="card-body">
        {!gt.found && (
          <div className="manual-row">
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Actual 3-Class</label>
              <select value={m3} onChange={(e) => setM3(e.target.value)}>
                <option value="">—</option>
                {OPT_3.map((l, i) => <option key={l} value={i}>{l}</option>)}
              </select>
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Actual 5-Class</label>
              <select value={m5} onChange={(e) => setM5(e.target.value)}>
                <option value="">—</option>
                {OPT_5.map((l, i) => <option key={l} value={i}>{l}</option>)}
              </select>
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Actual 9-Stage</label>
              <select value={m9} onChange={(e) => setM9(e.target.value)}>
                <option value="">—</option>
                {OPT_9.map((l, i) => <option key={l} value={i}>{l}</option>)}
              </select>
            </div>
          </div>
        )}

        <table className="gt-table">
          <thead>
            <tr>
              <th>System</th>
              <th>Predicted</th>
              <th>Actual</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.sys}>
                <td>{r.sys}</td>
                <td className="mono" style={{ color: '#38bdf8', fontWeight: 600 }}>{r.predLbl}</td>
                <td className="mono" style={{ fontWeight: 600 }}>{r.gtLbl}</td>
                <td>{r.delta !== null ? <StatusPill delta={r.delta} /> : <span style={{ color: '#68778c' }}>—</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
