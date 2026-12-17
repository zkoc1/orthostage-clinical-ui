import React, { useRef, useState } from 'react';

export default function InputPanel({
  modality,
  selectedFile,
  onFileSelect,
  onClearFile,
  patientId,
  onPatientIdChange,
  ageMonths,
  onAgeMonthsChange,
  gender,
  onGenderChange,
  onAnalyze,
  loading,
  samples,
  activeSampleId,
  onSelectSample,
}) {
  const inputRef = useRef(null);
  const [over, setOver] = useState(false);

  const pick = (files) => {
    if (files && files.length > 0) onFileSelect(files[0]);
  };

  return (
    <aside className="sidebar">
      <div>
        <div className="lbl">Radiograph</div>
        <div
          className={`drop ${over ? 'over' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            pick(e.dataTransfer.files);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            style={{ display: 'none' }}
            onChange={(e) => pick(e.target.files)}
          />
          <div className="drop-title">Upload Image</div>
          <div className="drop-sub">{modality === 'SEF' ? 'CEPH (.jpg, .png)' : 'OPG (.jpg, .png)'}</div>
        </div>

        {selectedFile && (
          <div className="file-row">
            <span title={selectedFile.name}>{selectedFile.name}</span>
            <button type="button" onClick={onClearFile}>
              Clear
            </button>
          </div>
        )}
      </div>

      <div>
        <div className="lbl">Metadata</div>
        <div className="field">
          <label>Patient ID</label>
          <input value={patientId} onChange={(e) => onPatientIdChange(e.target.value)} placeholder="Auto" />
        </div>
        <div className="row2">
          <div className="field">
            <label>Age (mo)</label>
            <input
              type="number"
              min="36"
              max="260"
              value={ageMonths}
              onChange={(e) => onAgeMonthsChange(e.target.value)}
              placeholder="Auto"
            />
          </div>
          <div className="field">
            <label>Sex</label>
            <select value={gender} onChange={(e) => onGenderChange(e.target.value)}>
              <option value="">Auto</option>
              <option value="0">Female</option>
              <option value="1">Male</option>
            </select>
          </div>
        </div>

        <button
          type="button"
          className="btn-primary"
          disabled={loading || (!selectedFile && !activeSampleId)}
          onClick={onAnalyze}
        >
          {loading ? 'Analyzing...' : 'Analyze'}
        </button>
      </div>

      {modality === 'SEF' && samples.length > 0 && (
        <div>
          <div className="lbl">Test Cases</div>
          <div className="samples">
            {samples.map((s) => (
              <button
                key={s.patient_id}
                type="button"
                className={`sample ${activeSampleId === s.patient_id ? 'active' : ''}`}
                onClick={() => onSelectSample(s)}
              >
                <span>{s.patient_id}</span>
                <small>
                  {s.stage_3} · {s.stage_9}
                </small>
              </button>
            ))}
          </div>
        </div>
      )}
    </aside>
  );
}
