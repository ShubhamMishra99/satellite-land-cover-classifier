import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom/vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { ClassifierWorkspace } from '../components/ClassifierWorkspace';

const SAMPLE_PREDICTION_ACCEPTED = {
  status: 'accepted',
  is_confident: true,
  is_supported: true,
  is_suitable: true,
  ood_score: 0.9921,
  ood_threshold: 0.6,
  detection_method: 'hybrid_mahalanobis_suitability',
  threshold_used: 0.6,
  uncertainty_reason: null,
  predicted_class: 'Forest',
  predicted_index: 1,
  confidence: 0.9921,
  confidence_percentage: '99.21%',
  top3: [
    { rank: 1, class: 'Forest', probability: 0.9921, percentage: '99.21%' },
    { rank: 2, class: 'Pasture', probability: 0.005, percentage: '0.50%' },
    { rank: 3, class: 'HerbaceousVegetation', probability: 0.0029, percentage: '0.29%' },
  ],
  all_probabilities: {
    AnnualCrop: 0.0,
    Forest: 0.9921,
    HerbaceousVegetation: 0.0029,
    Highway: 0.0,
    Industrial: 0.0,
    Pasture: 0.005,
    PermanentCrop: 0.0,
    Residential: 0.0,
    River: 0.0,
    SeaLake: 0.0,
  },
  model_name: 'resnet18',
  model_display_name: 'ResNet-18 Transfer Learning',
  original_size: [64, 64] as [number, number],
  inference_time_ms: 4.2,
  class_color: '#2E7D32',
  disclaimer: 'Confidence disclaimer.',
};

const SAMPLE_EXPLAIN_RESPONSE = {
  predicted_class: 'Forest',
  predicted_index: 1,
  confidence: 0.9921,
  confidence_percentage: '99.21%',
  target_class: 'Forest',
  target_index: 1,
  is_predicted_class: true,
  target_layer: 'backbone.layer4[-1]',
  model_name: 'resnet18',
  model_display_name: 'ResNet-18 Transfer Learning',
  original_size: [64, 64] as [number, number],
  original_image_base64: 'data:image/png;base64,iVBORw0KGgo=',
  heatmap_base64: 'data:image/png;base64,iVBORw0KGgo=',
  overlay_base64: 'data:image/png;base64,iVBORw0KGgo=',
  heatmap_stats: {
    raw_min: 0.1,
    raw_max: 2.5,
    raw_mean: 1.3,
    normalized_mean: 0.5,
    normalized_std: 0.25,
    nonzero_fraction: 0.9,
    feature_map_height: 2,
    feature_map_width: 2,
  },
  explanation_time_ms: 18.4,
  class_color: '#2E7D32',
  disclaimer: 'Grad-CAM is not proof of model correctness.',
};

describe('ClassifierWorkspace & GradCAMPanel', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    // Mock URL.createObjectURL / revokeObjectURL for jsdom
    (globalThis.URL as any).createObjectURL = vi.fn(() => 'blob:mock-preview-url');
    (globalThis.URL as any).revokeObjectURL = vi.fn();
  });

  it('handles file upload, model selection, accepted prediction, and Grad-CAM explanation', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/samples')) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.includes('/predict')) {
        return new Response(JSON.stringify(SAMPLE_PREDICTION_ACCEPTED), { status: 200 });
      }
      if (url.includes('/explain')) {
        return new Response(JSON.stringify(SAMPLE_EXPLAIN_RESPONSE), { status: 200 });
      }
      return new Response('{}', { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<ClassifierWorkspace />);

    // Upload a valid satellite tile
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], 'forest_tile.jpg', { type: 'image/jpeg' });
    fireEvent.change(fileInput, { target: { files: [file] } });

    expect(screen.getByText('forest_tile.jpg')).toBeInTheDocument();

    // Switch model to Custom CNN then back to ResNet-18
    const cnnTab = screen.getByRole('tab', { name: /Custom CNN Baseline/i });
    fireEvent.click(cnnTab);
    expect(cnnTab).toHaveAttribute('aria-selected', 'true');

    const resnetTab = screen.getByRole('tab', { name: /ResNet-18 Transfer Learning/i });
    fireEvent.click(resnetTab);
    expect(resnetTab).toHaveAttribute('aria-selected', 'true');

    // Run prediction
    fireEvent.click(screen.getByRole('button', { name: /Analyze Image/i }));

    await waitFor(() => {
      expect(screen.getByText(/Satellite image successfully classified\./i)).toBeInTheDocument();
    });
    expect(screen.getAllByText('Forest').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/OOD Score/i)).toBeInTheDocument();

    // Run Grad-CAM explanation
    fireEvent.click(screen.getByRole('button', { name: /Explain Prediction/i }));

    await waitFor(() => {
      expect(screen.getByText('1. Original Satellite Image')).toBeInTheDocument();
    });
    expect(screen.getByText('2. Grad-CAM Heatmap')).toBeInTheDocument();
    expect(screen.getByText('3. Heatmap Overlay')).toBeInTheDocument();
    expect(
      screen.getByText(/Highlighted regions indicate image areas that contributed to the model's prediction\./i)
    ).toBeInTheDocument();
  });

  it('displays potentially_unsupported OOD state and score properly', async () => {
    const unsupportedResponse = {
      ...SAMPLE_PREDICTION_ACCEPTED,
      status: 'potentially_unsupported',
      is_confident: false,
      is_supported: false,
      is_suitable: false,
      ood_score: -14.82,
      ood_threshold: -5.5,
      detection_method: 'hybrid_mahalanobis_suitability',
      uncertainty_reason: 'Image outside supported satellite domain.',
    };

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/samples')) return new Response(JSON.stringify([]), { status: 200 });
        if (url.includes('/predict')) return new Response(JSON.stringify(unsupportedResponse), { status: 200 });
        return new Response('{}', { status: 404 });
      })
    );

    const { container } = render(<ClassifierWorkspace />);
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], 'dog.jpg', { type: 'image/jpeg' });
    fireEvent.change(fileInput, { target: { files: [file] } });

    fireEvent.click(screen.getByRole('button', { name: /Analyze Image/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/This image may not belong to the supported satellite land-cover categories\./i)
      ).toBeInTheDocument();
    });
    expect(screen.getByText('-14.8200')).toBeInTheDocument();
    expect(screen.getByText(/not a formal guarantee/i)).toBeInTheDocument();
  });

  it('displays uncertain state message and backend error handling', async () => {
    const uncertainResponse = {
      ...SAMPLE_PREDICTION_ACCEPTED,
      status: 'uncertain',
      is_confident: false,
      is_supported: true,
      confidence: 0.42,
      confidence_percentage: '42.00%',
      uncertainty_reason: 'Low softmax confidence.',
    };

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/samples')) return new Response(JSON.stringify([]), { status: 200 });
        if (url.includes('/predict')) return new Response(JSON.stringify(uncertainResponse), { status: 200 });
        return new Response('{}', { status: 404 });
      })
    );

    const { container } = render(<ClassifierWorkspace />);
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;

    // Reject oversized file client-side
    const hugeFile = new File([new Uint8Array(16)], 'huge.jpg', { type: 'image/jpeg' });
    Object.defineProperty(hugeFile, 'size', { value: 11 * 1024 * 1024 });
    fireEvent.change(fileInput, { target: { files: [hugeFile] } });
    expect(screen.getByText(/exceeds the 10 MB maximum upload limit/i)).toBeInTheDocument();

    // Valid file returning uncertain status
    const okFile = new File([new Uint8Array([1, 2, 3])], 'ambiguous.jpg', { type: 'image/jpeg' });
    fireEvent.change(fileInput, { target: { files: [okFile] } });
    fireEvent.click(screen.getByRole('button', { name: /Analyze Image/i }));

    await waitFor(() => {
      expect(screen.getByText(/The model is not sufficiently confident about this image\./i)).toBeInTheDocument();
    });
  });
});
