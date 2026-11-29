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
  region_attribution: [
    { region: 'top_left', label: 'Top Left', mean_activation: 0.72, relative_percentage: 38.5, rank: 1 },
    { region: 'bottom_right', label: 'Bottom Right', mean_activation: 0.51, relative_percentage: 27.27, rank: 2 },
    { region: 'top_right', label: 'Top Right', mean_activation: 0.39, relative_percentage: 20.86, rank: 3 },
    { region: 'bottom_left', label: 'Bottom Left', mean_activation: 0.25, relative_percentage: 13.37, rank: 4 },
  ],
  all_probabilities: {
    Forest: 0.992145,
    HerbaceousVegetation: 0.00412,
    Pasture: 0.00201,
    PermanentCrop: 0.00081,
    River: 0.00032,
    AnnualCrop: 0.00025,
    SeaLake: 0.00018,
    Highway: 0.00009,
    Residential: 0.00005,
    Industrial: 0.000025,
  },
  top1_top2_margin: 0.988025,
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

    // Explainable AI Dashboard sections
    expect(screen.getByText('Why Did the Model Make This Prediction?')).toBeInTheDocument();
    expect(screen.getByText('Region-Wise Activation Analysis')).toBeInTheDocument();
    expect(screen.getByText('Top-5 Softmax Distribution')).toBeInTheDocument();
    expect(screen.getByText('ResNet-18 vs Custom CNN Comparison')).toBeInTheDocument();
    expect(screen.getByText(/Land-Use Category Guide/i)).toBeInTheDocument();
    expect(screen.getByText('Model Reliability & Limitations')).toBeInTheDocument();
    expect(screen.getAllByText(/2×2/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/16×16/i).length).toBeGreaterThanOrEqual(1);
  });

  it('compares both models while reusing already-fetched prediction and Grad-CAM responses', async () => {
    const customPredictResponse = {
      ...SAMPLE_PREDICTION_ACCEPTED,
      predicted_class: 'HerbaceousVegetation',
      predicted_index: 2,
      confidence: 0.684,
      confidence_percentage: '68.40%',
      model_name: 'custom_cnn',
      model_display_name: 'Custom CNN Baseline',
      inference_time_ms: 2.1,
    };

    const customExplainResponse = {
      ...SAMPLE_EXPLAIN_RESPONSE,
      predicted_class: 'HerbaceousVegetation',
      predicted_index: 2,
      confidence: 0.684,
      confidence_percentage: '68.40%',
      target_class: 'HerbaceousVegetation',
      target_index: 2,
      target_layer: 'features[-1].block[2]',
      model_name: 'custom_cnn',
      model_display_name: 'Custom CNN Baseline',
      heatmap_stats: {
        ...SAMPLE_EXPLAIN_RESPONSE.heatmap_stats,
        feature_map_height: 16,
        feature_map_width: 16,
      },
    };

    const requestedModels: Array<{ endpoint: string; model: string }> = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/samples')) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      const formData = init?.body as FormData | undefined;
      const model = String(formData?.get('model') || 'resnet18');

      if (url.includes('/predict')) {
        requestedModels.push({ endpoint: 'predict', model });
        return new Response(
          JSON.stringify(model === 'custom_cnn' ? customPredictResponse : SAMPLE_PREDICTION_ACCEPTED),
          { status: 200 }
        );
      }
      if (url.includes('/explain')) {
        requestedModels.push({ endpoint: 'explain', model });
        return new Response(
          JSON.stringify(model === 'custom_cnn' ? customExplainResponse : SAMPLE_EXPLAIN_RESPONSE),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<ClassifierWorkspace />);
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], 'forest_tile.jpg', { type: 'image/jpeg' });
    fireEvent.change(fileInput, { target: { files: [file] } });

    // 1. Predict with resnet18
    fireEvent.click(screen.getByRole('button', { name: /Analyze Image/i }));
    await waitFor(() => {
      expect(screen.getByText(/Satellite image successfully classified\./i)).toBeInTheDocument();
    });

    // 2. Explain with resnet18
    fireEvent.click(screen.getByRole('button', { name: /Explain Prediction/i }));
    await waitFor(() => {
      expect(screen.getByText('Why Did the Model Make This Prediction?')).toBeInTheDocument();
    });

    // 3. Compare Both Models — should only fetch custom_cnn (reusing cached resnet18)
    fireEvent.click(screen.getByRole('button', { name: /Compare Both Models/i }));
    await waitFor(() => {
      expect(screen.getByText(/DISAGREEMENT: ResNet-18 \(Forest\) vs Custom CNN \(HerbaceousVegetation\)/i)).toBeInTheDocument();
    });

    expect(requestedModels.filter((r) => r.endpoint === 'predict' && r.model === 'resnet18')).toHaveLength(1);
    expect(requestedModels.filter((r) => r.endpoint === 'explain' && r.model === 'resnet18')).toHaveLength(1);
    expect(requestedModels.filter((r) => r.endpoint === 'predict' && r.model === 'custom_cnn')).toHaveLength(1);
    expect(requestedModels.filter((r) => r.endpoint === 'explain' && r.model === 'custom_cnn')).toHaveLength(1);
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
