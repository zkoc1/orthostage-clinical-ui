import React from 'react';

export default function HeaderBar({ modality, onModalityChange, health }) {
  const active = modality === 'SEF' ? health?.sef : health?.pan;
  const online = Boolean(health?.ok);
  const live = Boolean(active?.ready);

  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-mark">OS</span>
        <span>OrthoStage</span>
      </div>

      <div className="switch">
        <button
          type="button"
          className={modality === 'SEF' ? 'active' : ''}
          onClick={() => onModalityChange('SEF')}
        >
          CEPH
        </button>
        <button
          type="button"
          className={modality === 'PAN' ? 'active' : ''}
          onClick={() => onModalityChange('PAN')}
        >
          OPG
        </button>
      </div>

      <div className="status">
        <span className={`dot ${!online ? 'err' : live ? 'ok' : 'warn'}`} />
        <span>
          {!online
            ? 'OFFLINE'
            : live
            ? `${modality === 'SEF' ? 'CEPH' : 'OPG'} · ${health.sef?.device?.toUpperCase() || 'CPU'}`
            : 'PREVIEW'}
        </span>
      </div>
    </header>
  );
}
