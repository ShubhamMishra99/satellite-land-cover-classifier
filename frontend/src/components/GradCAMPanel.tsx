import React, { useState, useEffect, useMemo } from 'react';
import {
  Eye,
  RefreshCw,
  AlertTriangle,
  Info,
  Cpu,
  Layers,
  Sliders,
  Brain,
  Grid,
  BarChart3,
  GitCompare,
  BookOpen,
  ShieldCheck,
  CheckCircle2,
} from 'lucide-react';
import type { PredictionData } from './ClassifierWorkspace';
import { EUROSAT_KNOWLEDGE } from '../data/eurosatKnowledge';

export interface RegionAttributionItem {
  region: string;
  label: string;
  mean_activation: number;
  relative_percentage: number;
  rank: number;
}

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
  region_attribution?: RegionAttributionItem[];
  all_probabilities?: Record<string, number>;
  top1_top2_margin?: number;
  explanation_time_ms: number;
  class_color: string;
  disclaimer: string;
}

interface GradCAMPanelProps {
  imageFile: File | null;
  selectedModel: 'resnet18' | 'custom_cnn';
  onModelChange: (model: 'resnet18' | 'custom_cnn') => void;
  activePrediction?: PredictionData | null;
  predictionsCache?: Partial<Record<'resnet18' | 'custom_cnn', PredictionData>>;
  onPredictionFetched?: (model: 'resnet18' | 'custom_cnn', pred: PredictionData) => void;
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
  activePrediction,
  predictionsCache = {},
  onPredictionFetched,
}) => {
  const [targetClass, setTargetClass] = useState<string>('');
  const [alpha, setAlpha] = useState<number>(0.45);
  const [isExplaining, setIsExplaining] = useState<boolean>(false);
  const [explainCache, setExplainCache] = useState<
    Partial<Record<'resnet18' | 'custom_cnn', ExplainData>>
  >({});
  const [explainError, setExplainError] = useState<string | null>(null);

  const [isComparing, setIsComparing] = useState<boolean>(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  // Clear cached explanations when image file changes
  useEffect(() => {
    setExplainCache({});
    setExplainError(null);
    setCompareError(null);
    setTargetClass('');
  }, [imageFile]);

  const explainData = explainCache[selectedModel] ?? null;
  const currentPrediction = activePrediction ?? predictionsCache[selectedModel] ?? null;

  const fetchExplainForModel = async (
    modelKey: 'resnet18' | 'custom_cnn',
    targetOverride?: string,
    alphaOverride?: number
  ): Promise<ExplainData> => {
    if (!imageFile) {
      throw new Error('No image selected.');
    }
    const formData = new FormData();
    formData.append('file', imageFile);
    formData.append('model', modelKey);
    formData.append('alpha', String(alphaOverride ?? alpha));
    const tc = targetOverride !== undefined ? targetOverride : targetClass;
    if (tc) {
      formData.append('target_class', tc);
    }

    const response = await fetch('/explain', {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      let errDetail = `Grad-CAM explanation failed for ${modelKey}`;
      try {
        const errJson = await response.json();
        errDetail = errJson.detail || errDetail;
      } catch {
        // ignore JSON parse failure
      }
      throw new Error(errDetail);
    }

    return (await response.json()) as ExplainData;
  };

  const fetchPredictForModel = async (
    modelKey: 'resnet18' | 'custom_cnn'
  ): Promise<PredictionData> => {
    if (!imageFile) {
      throw new Error('No image selected.');
    }
    const formData = new FormData();
    formData.append('file', imageFile);
    formData.append('model', modelKey);

    const response = await fetch('/predict', {
      method: 'POST',
      body: formData,
    });
    if (!response.ok) {
      let errDetail = `Prediction failed for ${modelKey}`;
      try {
        const errJson = await response.json();
        errDetail = errJson.detail || errDetail;
      } catch {
        // ignore
      }
      throw new Error(errDetail);
    }
    const pred = (await response.json()) as PredictionData;
    onPredictionFetched?.(modelKey, pred);
    return pred;
  };

  const runExplanation = async (modelOverride?: 'resnet18' | 'custom_cnn') => {
    if (!imageFile) return;
    const activeModel = modelOverride ?? selectedModel;

    setIsExplaining(true);
    setExplainError(null);

    try {
      const data = await fetchExplainForModel(activeModel);
      setExplainCache((prev) => ({ ...prev, [activeModel]: data }));
    } catch (err: any) {
      setExplainError(
        err?.message || 'Unable to generate Grad-CAM explanation. Ensure the backend server is running.'
      );
    } finally {
      setIsExplaining(false);
    }
  };

  const handleCompareBothModels = async () => {
    if (!imageFile) return;
    setIsComparing(true);
    setCompareError(null);

    try {
      const models: ('resnet18' | 'custom_cnn')[] = ['resnet18', 'custom_cnn'];
      const tasks: Promise<void>[] = [];

      for (const m of models) {
        if (!explainCache[m]) {
          tasks.push(
            fetchExplainForModel(m).then((res) => {
              setExplainCache((prev) => ({ ...prev, [m]: res }));
            })
          );
        }
        if (!predictionsCache[m]) {
          tasks.push(
            fetchPredictForModel(m).then(() => undefined)
          );
        }
      }

      await Promise.all(tasks);
    } catch (err: any) {
      setCompareError(err?.message || 'Unable to compare both models.');
    } finally {
      setIsComparing(false);
    }
  };

  // Top 5 classes and exact margin from unrounded Softmax probabilities
  const top5Stats = useMemo(() => {
    const probsMap =
      explainData?.all_probabilities && Object.keys(explainData.all_probabilities).length > 0
        ? explainData.all_probabilities
        : currentPrediction?.all_probabilities;

    if (!probsMap || Object.keys(probsMap).length === 0) {
      return null;
    }

    const sorted = Object.entries(probsMap)
      .sort(([, a], [, b]) => b - a)
      .slice(0, 5)
      .map(([clsName, prob], idx) => ({
        rank: idx + 1,
        className: clsName,
        probability: prob,
      }));

    const margin =
      explainData?.top1_top2_margin !== undefined
        ? explainData.top1_top2_margin
        : sorted.length >= 2
          ? sorted[0].probability - sorted[1].probability
          : sorted[0]?.probability ?? 0;

    return {
      top5: sorted,
      margin,
    };
  }, [explainData, currentPrediction]);

  // Sorted region attribution (Rank 1..4)
  const sortedRegions = useMemo(() => {
    if (!explainData?.region_attribution || explainData.region_attribution.length === 0) {
      return [];
    }
    return [...explainData.region_attribution].sort((a, b) => a.rank - b.rank);
  }, [explainData]);

  // Educational category info for the predicted class
  const predictedClassName = explainData?.predicted_class ?? currentPrediction?.predicted_class;
  const categoryInfo = predictedClassName ? EUROSAT_KNOWLEDGE[predictedClassName] ?? null : null;

  // ResNet-18 vs Custom CNN comparison data
  const resnetExplain = explainCache.resnet18 ?? null;
  const cnnExplain = explainCache.custom_cnn ?? null;
  const resnetPred = predictionsCache.resnet18 ?? (selectedModel === 'resnet18' ? currentPrediction : null);
  const cnnPred = predictionsCache.custom_cnn ?? (selectedModel === 'custom_cnn' ? currentPrediction : null);
  const hasBothCompared = Boolean((resnetExplain || resnetPred) && (cnnExplain || cnnPred));

  if (!imageFile) {
    return null;
  }

  const featH = explainData?.heatmap_stats?.feature_map_height;
  const featW = explainData?.heatmap_stats?.feature_map_width;
  const expectedGrid = selectedModel === 'resnet18' ? '2×2' : '16×16';
  const actualGrid = featH && featW ? `${featW}×${featH}` : expectedGrid;

  const oodStatus = currentPrediction?.status;
  const oodStatusCopy =
    oodStatus === 'accepted'
      ? 'Accepted — The image passed structural sanity, domain distance, and confidence checks for the 10-class EuroSAT domain.'
      : oodStatus === 'uncertain'
        ? 'Uncertain — The image appears in-domain, but maximum Softmax confidence fell below the calibrated operating threshold.'
        : oodStatus === 'potentially_unsupported'
          ? 'Potentially Unsupported — The OOD detector flagged this input as outside the supported Sentinel-2 EuroSAT land-cover distribution.'
          : 'Run "Analyze Image" to evaluate OOD status alongside Grad-CAM attribution.';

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
            EXPLAINABLE AI DASHBOARD • GRAD-CAM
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
                if (explainData && !explainCache.resnet18) {
                  runExplanation('resnet18');
                }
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
              <span>ResNet-18 (2×2)</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onModelChange('custom_cnn');
                if (explainData && !explainCache.custom_cnn) {
                  runExplanation('custom_cnn');
                }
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
              <span>Custom CNN (16×16)</span>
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
              Predicted Class {predictedClassName ? `(${predictedClassName})` : '(Auto)'}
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

      {/* Visualization Cards + XAI Dashboard */}
      {explainData ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* 3-Image Grad-CAM Grid */}
          <div
            className="gradcam-grid"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
              gap: '1.25rem',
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
                caption: `${actualGrid} activation grid (Jet colormap)`,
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

          {/* Technical Metadata & Spatial Resolution Strip */}
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '0.5rem',
              padding: '0.85rem 1rem',
              borderRadius: '10px',
              background: 'rgba(255, 255, 255, 0.03)',
              border: '1px solid rgba(255, 255, 255, 0.08)',
              fontSize: '0.78rem',
              color: 'var(--text-secondary)',
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0.75rem' }}>
              <span>
                <strong>Target Layer:</strong> <code>{explainData.target_layer}</code>
              </span>
              <span>
                <strong>Activation Resolution:</strong> <code>{actualGrid}</code>
              </span>
              <span>
                <strong>Predicted:</strong> {explainData.predicted_class} ({explainData.confidence_percentage})
              </span>
              <span>
                <strong>Latency:</strong> {explainData.explanation_time_ms} ms
              </span>
            </div>
            <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', lineHeight: 1.45 }}>
              <strong>Spatial Resolution Note:</strong> ResNet-18 downsamples 64×64 inputs by 32× to a{' '}
              <code>2×2</code> grid at <code>layer4[-1]</code> before bilinear upsampling (coarse quadrant-level
              attribution), whereas Custom CNN preserves a <code>16×16</code> activation grid at{' '}
              <code>features[-1].block[2]</code> before its final MaxPool layer.
            </div>
          </div>

          {/* =============================================================
              FEATURE 1: "Why Did the Model Make This Prediction?"
              ============================================================= */}
          <div
            className="glass-card"
            style={{
              padding: '1.35rem',
              borderColor: 'rgba(0, 240, 255, 0.25)',
              background: 'rgba(6, 16, 38, 0.72)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', marginBottom: '0.75rem' }}>
              <Brain size={18} color="#00F0FF" />
              <h4 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#FFFFFF' }}>
                Why Did the Model Make This Prediction?
              </h4>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
                gap: '0.75rem',
                marginBottom: '0.9rem',
                padding: '0.75rem',
                borderRadius: '8px',
                background: 'rgba(2, 6, 23, 0.55)',
              }}
            >
              <div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>PREDICTED CLASS</div>
                <div style={{ fontWeight: 700, color: explainData.class_color, fontSize: '0.98rem' }}>
                  {explainData.predicted_class}
                </div>
              </div>
              <div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>SOFTMAX CONFIDENCE</div>
                <div style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: '#FFFFFF', fontSize: '0.98rem' }}>
                  {explainData.confidence_percentage}
                </div>
              </div>
              <div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>MODEL USED</div>
                <div style={{ fontWeight: 600, color: 'var(--cyan)', fontSize: '0.9rem' }}>
                  {explainData.model_display_name}
                </div>
              </div>
              <div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>DOMINANT REGIONS</div>
                <div style={{ fontWeight: 600, color: '#E2E8F0', fontSize: '0.88rem' }}>
                  {sortedRegions.length >= 2
                    ? `${sortedRegions[0].label} (${sortedRegions[0].relative_percentage.toFixed(1)}%), ${sortedRegions[1].label} (${sortedRegions[1].relative_percentage.toFixed(1)}%)`
                    : 'See heatmap overlay'}
                </div>
              </div>
            </div>

            <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              {explainData.model_display_name} assigned its highest logit to{' '}
              <strong style={{ color: '#FFFFFF' }}>{explainData.predicted_class}</strong> with{' '}
              <strong style={{ color: '#FFFFFF' }}>{explainData.confidence_percentage}</strong> Softmax probability
              {top5Stats && top5Stats.top5.length >= 2
                ? ` (a ${(top5Stats.margin * 100).toFixed(2)}% margin over ${top5Stats.top5[1].className})`
                : ''}
              .{' '}
              {sortedRegions.length >= 2
                ? `Grad-CAM gradient attribution for "${explainData.target_class}" was strongest in the ${sortedRegions[0].label} (${sortedRegions[0].relative_percentage.toFixed(1)}%) and ${sortedRegions[1].label} (${sortedRegions[1].relative_percentage.toFixed(1)}%) quadrants.`
                : 'Grad-CAM highlights the spatial regions where feature-map activations had the largest positive gradient with respect to the target class logit.'}{' '}
              <span style={{ color: '#93C5FD' }}>
                Important distinction: Grad-CAM visualizes local gradient sensitivity in the convolutional feature map—it
                indicates where the network looked, not verified semantic identification of physical land-cover objects.
              </span>
            </p>
          </div>

          {/* =============================================================
              FEATURE 2 & FEATURE 3: Region-Wise Attribution + Top-5 Confidence
              ============================================================= */}
          <div
            className="xai-two-col"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
              gap: '1.25rem',
            }}
          >
            {/* Feature 2: Region-Wise Activation Analysis */}
            <div className="glass-card" style={{ padding: '1.25rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.85rem' }}>
                <Grid size={17} color="#00F0FF" />
                <h4 style={{ fontSize: '0.98rem', fontWeight: 700, color: '#FFFFFF' }}>
                  Region-Wise Activation Analysis
                </h4>
              </div>

              {sortedRegions.length > 0 ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  {sortedRegions.map((reg) => (
                    <div key={reg.region}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: '0.82rem',
                          marginBottom: '0.28rem',
                        }}
                      >
                        <span style={{ color: reg.rank === 1 ? '#FFFFFF' : 'var(--text-secondary)', fontWeight: reg.rank === 1 ? 700 : 500 }}>
                          #{reg.rank} {reg.label}
                        </span>
                        <span style={{ fontFamily: 'var(--font-mono)', color: reg.rank === 1 ? 'var(--cyan)' : 'var(--text-secondary)' }}>
                          {reg.relative_percentage.toFixed(1)}% (mean {reg.mean_activation.toFixed(3)})
                        </span>
                      </div>
                      <div
                        style={{
                          width: '100%',
                          height: '8px',
                          borderRadius: '4px',
                          background: 'rgba(255, 255, 255, 0.07)',
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            width: `${Math.min(Math.max(reg.relative_percentage, 0), 100)}%`,
                            height: '100%',
                            borderRadius: '4px',
                            background:
                              reg.rank === 1
                                ? 'linear-gradient(90deg, #00F0FF, #38BDF8)'
                                : 'rgba(56, 189, 248, 0.45)',
                            transition: 'width 0.4s ease',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                  <p style={{ fontSize: '0.74rem', color: 'var(--text-muted)', lineHeight: 1.45, marginTop: '0.35rem' }}>
                    Quadrant shares are normalized from the actual Grad-CAM map after <code>ReLU</code> clipping, so values
                    represent <strong>positive attribution only</strong> (negative gradients are zeroed).
                  </p>
                </div>
              ) : (
                <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Region-wise attribution data unavailable for this response.
                </p>
              )}
            </div>

            {/* Feature 3: Prediction Confidence Distribution (Top-5) */}
            <div className="glass-card" style={{ padding: '1.25rem' }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '0.5rem',
                  marginBottom: '0.85rem',
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <BarChart3 size={17} color="#38BDF8" />
                  <h4 style={{ fontSize: '0.98rem', fontWeight: 700, color: '#FFFFFF' }}>
                    Top-5 Softmax Distribution
                  </h4>
                </div>
                {top5Stats && (
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.72rem',
                      color: '#34D399',
                      background: 'rgba(16, 185, 129, 0.12)',
                      border: '1px solid rgba(16, 185, 129, 0.3)',
                      padding: '0.18rem 0.5rem',
                      borderRadius: '6px',
                    }}
                  >
                    1st–2nd Margin: +{(top5Stats.margin * 100).toFixed(2)}%
                  </span>
                )}
              </div>

              {top5Stats ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  {top5Stats.top5.map((item) => {
                    const isTop = item.rank === 1;
                    return (
                      <div key={item.className}>
                        <div
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            fontSize: '0.82rem',
                            marginBottom: '0.28rem',
                          }}
                        >
                          <span style={{ color: isTop ? '#FFFFFF' : 'var(--text-secondary)', fontWeight: isTop ? 700 : 500 }}>
                            {item.rank}. {item.className}
                            {isTop && (
                              <span
                                style={{
                                  marginLeft: '0.45rem',
                                  fontSize: '0.65rem',
                                  fontFamily: 'var(--font-mono)',
                                  color: '#00F0FF',
                                  background: 'rgba(0, 240, 255, 0.12)',
                                  padding: '0.1rem 0.35rem',
                                  borderRadius: '4px',
                                }}
                              >
                                HIGHEST
                              </span>
                            )}
                          </span>
                          <span style={{ fontFamily: 'var(--font-mono)', color: isTop ? '#00F0FF' : 'var(--text-secondary)' }}>
                            {(item.probability * 100).toFixed(2)}%
                          </span>
                        </div>
                        <div
                          style={{
                            width: '100%',
                            height: '8px',
                            borderRadius: '4px',
                            background: 'rgba(255, 255, 255, 0.07)',
                            overflow: 'hidden',
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.min(Math.max(item.probability * 100, 0), 100)}%`,
                              height: '100%',
                              borderRadius: '4px',
                              background: isTop
                                ? 'linear-gradient(90deg, #00F0FF, #38BDF8)'
                                : 'rgba(129, 140, 248, 0.45)',
                              transition: 'width 0.4s ease',
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  Probability distribution unavailable.
                </p>
              )}
            </div>
          </div>

          {/* =============================================================
              FEATURE 4: ResNet-18 vs Custom CNN Comparison Panel
              ============================================================= */}
          <div className="glass-card" style={{ padding: '1.35rem' }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: '0.75rem',
                marginBottom: '1rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem' }}>
                <GitCompare size={18} color="#818CF8" />
                <h4 style={{ fontSize: '1.02rem', fontWeight: 700, color: '#FFFFFF' }}>
                  ResNet-18 vs Custom CNN Comparison
                </h4>
              </div>

              <button
                type="button"
                id="btn-compare-models"
                onClick={handleCompareBothModels}
                disabled={isComparing}
                className="btn btn-secondary"
                style={{ padding: '0.45rem 1rem', fontSize: '0.8rem' }}
              >
                {isComparing ? (
                  <>
                    <RefreshCw size={14} className="animate-spin" />
                    <span>Comparing Both Models...</span>
                  </>
                ) : hasBothCompared ? (
                  <>
                    <CheckCircle2 size={14} color="#34D399" />
                    <span>Refresh Comparison</span>
                  </>
                ) : (
                  <>
                    <GitCompare size={14} />
                    <span>Compare Both Models</span>
                  </>
                )}
              </button>
            </div>

            {compareError && (
              <div style={{ fontSize: '0.82rem', color: '#FDA4AF', marginBottom: '0.85rem' }}>
                {compareError}
              </div>
            )}

            {hasBothCompared ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                {(() => {
                  const rClass = resnetExplain?.predicted_class ?? resnetPred?.predicted_class ?? '—';
                  const cClass = cnnExplain?.predicted_class ?? cnnPred?.predicted_class ?? '—';
                  const agree = rClass !== '—' && cClass !== '—' && rClass === cClass;
                  return (
                    <div
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.45rem',
                        width: 'fit-content',
                        padding: '0.3rem 0.75rem',
                        borderRadius: '9999px',
                        fontSize: '0.76rem',
                        fontFamily: 'var(--font-mono)',
                        background: agree ? 'rgba(16, 185, 129, 0.14)' : 'rgba(245, 158, 11, 0.14)',
                        border: `1px solid ${agree ? 'rgba(16, 185, 129, 0.35)' : 'rgba(245, 158, 11, 0.35)'}`,
                        color: agree ? '#34D399' : '#FBBF24',
                      }}
                    >
                      {agree ? `AGREEMENT: Both predict ${rClass}` : `DISAGREEMENT: ResNet-18 (${rClass}) vs Custom CNN (${cClass})`}
                    </div>
                  );
                })()}

                <div
                  className="xai-two-col"
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                    gap: '1rem',
                  }}
                >
                  {[
                    {
                      label: 'ResNet-18 Transfer Learning',
                      gridLabel: '2×2 Grad-CAM Grid',
                      exp: resnetExplain,
                      pred: resnetPred,
                      accent: '#00F0FF',
                    },
                    {
                      label: 'Custom CNN Baseline',
                      gridLabel: '16×16 Grad-CAM Grid',
                      exp: cnnExplain,
                      pred: cnnPred,
                      accent: '#818CF8',
                    },
                  ].map((item) => (
                    <div
                      key={item.label}
                      style={{
                        padding: '1rem',
                        borderRadius: '10px',
                        background: 'rgba(2, 6, 23, 0.55)',
                        border: `1px solid ${item.accent}33`,
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem' }}>
                        <span style={{ fontWeight: 700, fontSize: '0.9rem', color: '#FFFFFF' }}>{item.label}</span>
                        <span style={{ fontSize: '0.7rem', fontFamily: 'var(--font-mono)', color: item.accent }}>
                          {item.gridLabel}
                        </span>
                      </div>
                      <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.45rem', marginBottom: '0.75rem' }}>
                        <div>
                          Class: <strong style={{ color: '#FFFFFF' }}>{item.exp?.predicted_class ?? item.pred?.predicted_class ?? '—'}</strong>
                        </div>
                        <div>
                          Conf:{' '}
                          <strong style={{ color: item.accent }}>
                            {item.exp?.confidence_percentage ?? item.pred?.confidence_percentage ?? '—'}
                          </strong>
                        </div>
                        <div>
                          Inference:{' '}
                          <span style={{ fontFamily: 'var(--font-mono)' }}>
                            {item.pred ? `${item.pred.inference_time_ms} ms` : '—'}
                          </span>
                        </div>
                        <div>
                          Grad-CAM:{' '}
                          <span style={{ fontFamily: 'var(--font-mono)' }}>
                            {item.exp ? `${item.exp.explanation_time_ms} ms` : '—'}
                          </span>
                        </div>
                      </div>
                      {item.exp && (
                        <div style={{ display: 'flex', justifyContent: 'center' }}>
                          <img
                            src={item.exp.overlay_base64}
                            alt={`${item.label} Grad-CAM overlay`}
                            style={{
                              width: '128px',
                              height: '128px',
                              borderRadius: '8px',
                              objectFit: 'cover',
                              imageRendering: 'pixelated',
                              border: `1px solid ${item.accent}44`,
                            }}
                          />
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                Click <strong>Compare Both Models</strong> to inspect ResNet-18 (2×2 Grad-CAM) side-by-side against
                Custom CNN (16×16 Grad-CAM) on the same image, reusing already-fetched results.
              </p>
            )}
          </div>

          {/* =============================================================
              FEATURE 5 & FEATURE 6: Educational Category Info + Reliability
              ============================================================= */}
          <div
            className="xai-two-col"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
              gap: '1.25rem',
            }}
          >
            {/* Feature 5: Land-Use Category Explanation */}
            <div className="glass-card" style={{ padding: '1.25rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
                <BookOpen size={17} color="#38BDF8" />
                <h4 style={{ fontSize: '0.98rem', fontWeight: 700, color: '#FFFFFF' }}>
                  Land-Use Category Guide (Educational Reference)
                </h4>
              </div>
              {categoryInfo ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', fontSize: '0.82rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span
                      style={{
                        width: '10px',
                        height: '10px',
                        borderRadius: '50%',
                        backgroundColor: categoryInfo.color,
                      }}
                    />
                    <strong style={{ color: '#FFFFFF', fontSize: '0.95rem' }}>{categoryInfo.name}</strong>
                  </div>
                  <p style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>{categoryInfo.definition}</p>
                  <div style={{ color: 'var(--text-secondary)' }}>
                    <strong style={{ color: '#E2E8F0' }}>Typical examples:</strong> {categoryInfo.examples.join(' • ')}
                  </div>
                  <div style={{ color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                    <strong style={{ color: '#E2E8F0' }}>In Sentinel-2 imagery:</strong>{' '}
                    {categoryInfo.satelliteRepresentation}
                  </div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>
                    Note: General EuroSAT domain description—separate from model-specific Grad-CAM attribution above.
                  </div>
                </div>
              ) : (
                <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Category reference unavailable.</p>
              )}
            </div>

            {/* Feature 6: Model Reliability and Limitations */}
            <div className="glass-card" style={{ padding: '1.25rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
                <ShieldCheck size={17} color="#34D399" />
                <h4 style={{ fontSize: '0.98rem', fontWeight: 700, color: '#FFFFFF' }}>
                  Model Reliability &amp; Limitations
                </h4>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>
                    Confidence: <strong style={{ color: '#FFFFFF' }}>{explainData.confidence_percentage}</strong>
                  </span>
                  <span style={{ color: 'var(--text-secondary)' }}>
                    OOD Status:{' '}
                    <strong
                      style={{
                        color:
                          oodStatus === 'accepted'
                            ? '#34D399'
                            : oodStatus === 'uncertain'
                              ? '#FBBF24'
                              : oodStatus === 'potentially_unsupported'
                                ? '#FB7185'
                                : 'var(--text-muted)',
                        textTransform: 'uppercase',
                        fontFamily: 'var(--font-mono)',
                      }}
                    >
                      {oodStatus ?? 'Not Evaluated'}
                    </strong>
                  </span>
                </div>

                {currentPrediction?.ood_score !== undefined && currentPrediction?.ood_score !== null && (
                  <div style={{ fontSize: '0.76rem', fontFamily: 'var(--font-mono)', color: 'var(--cyan)' }}>
                    OOD Score: {currentPrediction.ood_score.toFixed(4)} ({currentPrediction.detection_method ?? 'ood'})
                  </div>
                )}

                <p style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>{oodStatusCopy}</p>

                <div
                  style={{
                    padding: '0.6rem 0.75rem',
                    borderRadius: '8px',
                    background: 'rgba(245, 158, 11, 0.08)',
                    border: '1px solid rgba(245, 158, 11, 0.25)',
                    fontSize: '0.75rem',
                    color: '#FDE68A',
                    lineHeight: 1.45,
                  }}
                >
                  Softmax confidence is a normalized exponential score over the 10 closed-set EuroSAT classes and is{' '}
                  <strong>not necessarily a calibrated probability of real-world correctness</strong>.
                </div>
              </div>
            </div>
          </div>

          {/* Grad-CAM Scientific Disclaimer */}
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
        </div>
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
          Click <strong>Explain Prediction</strong> to launch the Explainable AI Dashboard for{' '}
          {selectedModel === 'resnet18' ? 'ResNet-18' : 'Custom CNN'}.
        </div>
      )}

      <style>{`
        @media (max-width: 820px) {
          .gradcam-grid, .xai-two-col {
            grid-template-columns: 1fr !important;
          }
        }
      `}</style>
    </div>
  );
};
