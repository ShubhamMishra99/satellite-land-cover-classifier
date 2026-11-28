import React, { useState, useEffect } from 'react';
import { Eye, RefreshCw, AlertTriangle, Info, Cpu, Layers, Sliders } from 'lucide-react';

export interface ExplainData {
  predicted_class: string;
  predicted_index: number;
  confidence: number;
  confidence_percentage: string;
  target_class: string;
  target_index: number;
  is_predicted_class: boolean;
  target_layer: string;
  model_name: string;
  model_display_name: string;
  original_size: [number, number];
  original_image_base64: string;
  heatmap_base64: string;
  overlay_base64: string;
  heatmap_stats: {
    raw_min: number;
    raw_max: number;
    raw_mean: number;
    normalized_mean: number;
    normalized_std: number;
    nonzero_fraction: number;
    feature_map_height: number;
    feature_map_width: number;
  };
  explanation_time_ms: number;
  class_color: string;
  disclaimer: string;
}

interface GradCAMPanelProps {
  imageFile: File | null;
  selectedModel: 'resnet18' | 'custom_cnn';
  onModelChange: (model: 'resnet18' | 'custom_cnn') => void;
  predictedClass?: string;
  isSupported?: boolean;
}

const EUROSAT_CLASS_LIST = [
  'AnnualCrop',
  'Forest',
  'HerbaceousVegetation',
  'Highway',
  'Industrial',
  'Pasture',
  'PermanentCrop',
  'Residential',
  'River',
  'SeaLake',
];

export const GradCAMPanel: React.FC<GradCAMPanelProps> = ({
  imageFile,
  selectedModel,
  onModelChange,
  predictedClass,
}) => {
  const [targetClass, setTargetClass] = useState<string>('');
  const [alpha, setAlpha] = useState<number>(0.45);
  const [isExplaining, setIsExplaining] = useState<boolean>(false);
  const [explainData, setExplainData] = useState<ExplainData | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);

  // Clear stale explanation when image file changes
  useEffect(() => {
    setExplainData(null);
    setExplainError(null);
    setTargetClass('');
  }, [imageFile]);

  const runExplanation = async (modelOverride?: 'resnet18' | 'custom_cnn') => {
    if (!imageFile) return;
    const activeModel = modelOverride ?? selectedModel;

    setIsExplaining(true);
    setExplainError(null);

    const formData = new FormData();
    formData.append('file', imageFile);
    formData.append('model', activeModel);
    formData.append('alpha', String(alpha));
    if (targetClass) {
      formData.append('target_class', targetClass);
    }

    try {
      const response = await fetch('/explain', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        let errDetail = 'Grad-CAM explanation failed';
        try {
          const errJson = await response.json();
          errDetail = errJson.detail || errDetail;
        } catch {
          // ignore JSON parse failure
        }
        throw new Error(errDetail);
      }

      const data: ExplainData = await response.json();
      setExplainData(data);
    } catch (err: any) {
      setExplainError(
        err?.message || 'Unable to generate Grad-CAM explanation. Ensure the backend server is running.'
      );
    } finally {
      setIsExplaining(false);
    }
  };

  if (!imageFile) {
    return null;
  }

  return (
    <div
      className="glass-panel"
      style={{
        marginTop: '2rem',
        padding: '2rem',
      }}
      aria-labelledby="explain-prediction-heading"
    >
      {/* Header Row */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
          marginBottom: '1.25rem',
        }}
      >
        <div>
          <span className="eyebrow-badge" style={{ marginBottom: '0.6rem' }}>
            <Eye size={13} />
            EXPLAINABLE AI • GRAD-CAM
          </span>
          <h3 id="explain-prediction-heading" style={{ fontSize: '1.35rem', fontWeight: 700 }}>
            Explain Prediction
          </h3>
          <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginTop: '0.3rem' }}>
            Highlighted regions indicate image areas that contributed to the model&apos;s prediction.
          </p>
        </div>

        {/* Model Switcher + Generate Button */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', flexWrap: 'wrap' }}>
          <div
            role="group"
            aria-label="Grad-CAM Model Selector"
            style={{
              display: 'inline-flex',
              padding: '0.25rem',
              borderRadius: '10px',
              background: 'rgba(4, 9, 22, 0.75)',
              border: '1px solid rgba(255, 255, 255, 0.08)',
              gap: '0.25rem',
            }}
          >
            <button
              type="button"
              onClick={() => {
                onModelChange('resnet18');
                if (explainData) runExplanation('resnet18');
              }}
              style={{
                padding: '0.45rem 0.8rem',
                borderRadius: '8px',
                border: 'none',
                cursor: 'pointer',
                fontSize: '0.8rem',
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.35rem',
                background: selectedModel === 'resnet18' ? 'rgba(0, 240, 255, 0.16)' : 'transparent',
                color: selectedModel === 'resnet18' ? '#00F0FF' : 'var(--text-muted)',
              }}
            >
              <Cpu size={14} />
              <span>ResNet-18</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onModelChange('custom_cnn');
                if (explainData) runExplanation('custom_cnn');
              }}
              style={{
                padding: '0.45rem 0.8rem',
                borderRadius: '8px',
                border: 'none',
                cursor: 'pointer',
                fontSize: '0.8rem',
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.35rem',
                background: selectedModel === 'custom_cnn' ? 'rgba(129, 140, 248, 0.2)' : 'transparent',
                color: selectedModel === 'custom_cnn' ? '#A5B4FC' : 'var(--text-muted)',
              }}
            >
              <Layers size={14} />
              <span>Custom CNN</span>
            </button>
          </div>

          <button
            type="button"
            id="btn-explain-prediction"
            onClick={() => runExplanation()}
            disabled={isExplaining}
            className="btn btn-primary"
            style={{ padding: '0.6rem 1.25rem', fontSize: '0.88rem' }}
          >
            {isExplaining ? (
              <>
                <RefreshCw size={16} className="animate-spin" />
                <span>Generating Grad-CAM...</span>
              </>
            ) : explainData ? (
              <>
                <RefreshCw size={16} />
                <span>Regenerate Explanation</span>
              </>
            ) : (
              <>
                <Eye size={16} />
                <span>Explain Prediction</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Controls Bar: Target Class & Blend Opacity */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '1.25rem',
          alignItems: 'center',
          padding: '0.85rem 1rem',
          borderRadius: '10px',
          background: 'rgba(4, 9, 22, 0.55)',
          border: '1px solid rgba(255, 255, 255, 0.06)',
          marginBottom: '1.5rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem' }}>
          <label
            htmlFor="gradcam-target-class"
            style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', fontWeight: 600 }}
          >
            Target Class:
          </label>
          <select
            id="gradcam-target-class"
            value={targetClass}
            onChange={(e) => setTargetClass(e.target.value)}
            style={{
              background: 'rgba(8, 16, 36, 0.95)',
              color: '#FFFFFF',
              border: '1px solid rgba(255, 255, 255, 0.15)',
              borderRadius: '8px',
              padding: '0.4rem 0.65rem',
              fontSize: '0.82rem',
            }}
          >
            <option value="">
              Predicted Class {predictedClass ? `(${predictedClass})` : '(Auto)'}
            </option>
            {EUROSAT_CLASS_LIST.map((cls) => (
              <option key={cls} value={cls}>
                {cls}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          <Sliders size={14} color="var(--cyan)" />
          <label
            htmlFor="gradcam-alpha"
            style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', fontWeight: 600 }}
          >
            Overlay Opacity: {Math.round(alpha * 100)}%
          </label>
          <input
            id="gradcam-alpha"
            type="range"
            min="0.2"
            max="0.8"
            step="0.05"
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
            style={{ accentColor: '#00F0FF', cursor: 'pointer' }}
          />
        </div>
      </div>

      {/* Error Notice */}
      {explainError && (
        <div
          role="alert"
          style={{
            padding: '1rem',
            borderRadius: '10px',
            background: 'rgba(244, 63, 94, 0.12)',
            border: '1px solid rgba(244, 63, 94, 0.35)',
            color: '#FDA4AF',
            display: 'flex',
            alignItems: 'center',
            gap: '0.65rem',
            fontSize: '0.88rem',
            marginBottom: '1.25rem',
          }}
        >
          <AlertTriangle size={18} style={{ flexShrink: 0 }} />
          <span>{explainError}</span>
        </div>
      )}

      {/* Visualization Cards */}
      {explainData ? (
        <>
          <div
            className="gradcam-grid"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
              gap: '1.25rem',
              marginBottom: '1.25rem',
            }}
          >
            {[
              {
                title: '1. Original Satellite Image',
                src: explainData.original_image_base64,
                alt: 'Original satellite tile',
                caption: `${explainData.original_size[0]} × ${explainData.original_size[1]} px RGB input`,
              },
              {
                title: '2. Grad-CAM Heatmap',
                src: explainData.heatmap_base64,
                alt: 'Grad-CAM class activation heatmap',
                caption: `${explainData.heatmap_stats.feature_map_height}×${explainData.heatmap_stats.feature_map_width} activation grid (Jet colormap)`,
              },
              {
                title: '3. Heatmap Overlay',
                src: explainData.overlay_base64,
                alt: 'Original satellite image with Grad-CAM heatmap overlay',
                caption: `Explaining "${explainData.target_class}" (${explainData.model_display_name})`,
              },
            ].map((card) => (
              <div
                key={card.title}
                className="glass-card"
                style={{
                  padding: '1rem',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  textAlign: 'center',
                }}
              >
                <div
                  style={{
                    fontSize: '0.85rem',
                    fontWeight: 700,
                    color: '#FFFFFF',
                    marginBottom: '0.75rem',
                  }}
                >
                  {card.title}
                </div>
                <div
                  style={{
                    width: '180px',
                    height: '180px',
                    borderRadius: '10px',
                    overflow: 'hidden',
                    border: '1px solid rgba(0, 240, 255, 0.28)',
                    background: '#020617',
                    marginBottom: '0.75rem',
                  }}
                >
                  <img
                    src={card.src}
                    alt={card.alt}
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'cover',
                      imageRendering: 'pixelated',
                    }}
                  />
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                  {card.caption}
                </div>
              </div>
            ))}
          </div>

          {/* Metadata & Limitations */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              gap: '0.75rem',
              padding: '0.75rem 1rem',
              borderRadius: '8px',
              background: 'rgba(255, 255, 255, 0.03)',
              border: '1px solid rgba(255, 255, 255, 0.06)',
              fontSize: '0.78rem',
              color: 'var(--text-secondary)',
              marginBottom: '0.75rem',
            }}
          >
            <span>
              <strong>Target Layer:</strong> <code>{explainData.target_layer}</code>
            </span>
            <span>
              <strong>Explained Class:</strong> {explainData.target_class} (Pred: {explainData.predicted_class}{' '}
              {explainData.confidence_percentage})
            </span>
            <span>
              <strong>Latency:</strong> {explainData.explanation_time_ms} ms
            </span>
          </div>

          <div
            style={{
              padding: '0.75rem 1rem',
              borderRadius: '8px',
              background: 'rgba(2, 132, 199, 0.08)',
              border: '1px solid rgba(56, 189, 248, 0.2)',
              fontSize: '0.76rem',
              color: 'var(--text-secondary)',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '0.5rem',
              lineHeight: 1.45,
            }}
          >
            <Info size={15} color="#38BDF8" style={{ flexShrink: 0, marginTop: '2px' }} />
            <span>{explainData.disclaimer}</span>
          </div>
        </>
      ) : (
        <div
          style={{
            padding: '1.5rem',
            borderRadius: '12px',
            border: '1px dashed rgba(255, 255, 255, 0.1)',
            textAlign: 'center',
            color: 'var(--text-muted)',
            fontSize: '0.88rem',
          }}
        >
          Click <strong>Explain Prediction</strong> to visualize the spatial regions driving{' '}
          {selectedModel === 'resnet18' ? 'ResNet-18' : 'Custom CNN'} activations.
        </div>
      )}

      <style>{`
        @media (max-width: 820px) {
          .gradcam-grid {
            grid-template-columns: 1fr !important;
          }
        }
      `}</style>
    </div>
  );
};
