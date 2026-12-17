import React, { useEffect, useState } from 'react';
import HeaderBar from './components/HeaderBar.jsx';
import InputPanel from './components/InputPanel.jsx';
import DetectionStage from './components/DetectionStage.jsx';
import StagingStage from './components/StagingStage.jsx';
import GroundTruthStage from './components/GroundTruthStage.jsx';

function readDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function safeJson(res) {
  const text = await res.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export default function App() {
  const [modality, setModality] = useState('SEF');
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [activeSampleId, setActiveSampleId] = useState('');
  const [patientId, setPatientId] = useState('');
  const [ageMonths, setAgeMonths] = useState('');
  const [gender, setGender] = useState('');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  useEffect(() => {
    let alive = true;
    const loadMeta = async () => {
      try {
        const rh = await fetch('/api/health');
        const dh = await safeJson(rh);
        if (alive && dh?.ok) {
          setHealth(dh);
          const rs = await fetch('/api/samples');
          const ds = await safeJson(rs);
          if (alive && ds?.sef) setSamples(ds.sef);
        } else if (alive) {
          setHealth(null);
        }
      } catch {
        if (alive) setHealth(null);
      }
    };
    loadMeta();
    const timer = setInterval(loadMeta, 4000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  const handleModalityChange = (nextMod) => {
    setModality(nextMod);
    setResult(null);
    setError('');
    setSelectedFile(null);
    setPreviewUrl('');
    setActiveSampleId('');
    setPatientId('');
    setAgeMonths('');
    setGender('');
  };

  const handleFileSelect = async (file) => {
    setSelectedFile(file);
    setActiveSampleId('');
    setResult(null);
    setError('');
    const stem = file.name.replace(/\.[^.]+$/, '');
    setPatientId(stem);
    setAgeMonths('');
    setGender('');
    try {
      setPreviewUrl(await readDataUrl(file));
    } catch {
      setError('Unable to read image file.');
    }
    if (stem) {
      try {
        const res = await fetch(`/api/patient-demographics/${modality}/${encodeURIComponent(stem)}`);
        const demo = await safeJson(res);
        if (demo?.found) {
          setAgeMonths(String(demo.age_months));
          setGender(String(demo.gender));
        }
      } catch {
        // backend offline
      }
    }
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    setPreviewUrl('');
    setPatientId('');
    setResult(null);
    setError('');
  };

  const runAnalysis = async (overridePayload = null) => {
    setLoading(true);
    setError('');
    try {
      const payload = overridePayload || {
        modality,
        image_b64: previewUrl && selectedFile ? previewUrl : null,
        filename: selectedFile ? selectedFile.name : '',
        patient_id: patientId.trim() || activeSampleId || null,
        age_months: ageMonths !== '' ? Number(ageMonths) : null,
        gender: gender !== '' ? Number(gender) : null,
      };

      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await safeJson(res);
      if (!res.ok || !data) {
        throw new Error(data?.detail || 'Backend service offline (port 8000). Start start_app.bat and retry.');
      }
      setResult(data);
    } catch (err) {
      setError(err.message || 'Backend service unreachable on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectSample = (s) => {
    setSelectedFile(null);
    setActiveSampleId(s.patient_id);
    setPatientId(s.patient_id);
    setAgeMonths('');
    setGender('');
    setResult(null);
    setPreviewUrl(`/api/sample-image/${s.patient_id}`);
    runAnalysis({
      modality: 'SEF',
      image_b64: null,
      filename: s.filename,
      patient_id: s.patient_id,
      age_months: null,
      gender: null,
    });
  };

  const hasImage = Boolean(result || previewUrl);

  return (
    <div>
      <HeaderBar modality={modality} onModalityChange={handleModalityChange} health={health} />
      <div className="layout">
        <InputPanel
          modality={modality}
          selectedFile={selectedFile}
          onFileSelect={handleFileSelect}
          onClearFile={handleClearFile}
          patientId={patientId}
          onPatientIdChange={setPatientId}
          ageMonths={ageMonths}
          onAgeMonthsChange={setAgeMonths}
          gender={gender}
          onGenderChange={setGender}
          onAnalyze={() => runAnalysis()}
          loading={loading}
          samples={samples}
          activeSampleId={activeSampleId}
          onSelectSample={handleSelectSample}
        />

        <main className="main">
          {error && <div className="err-bar">{error}</div>}
          {!hasImage ? (
            <div className="empty">Select a radiograph to begin.</div>
          ) : (
            <>
              <DetectionStage data={result} previewUrl={previewUrl} modality={modality} />
              {result && <StagingStage data={result} />}
              {result && <GroundTruthStage data={result} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
