# Grad-CAM Visual Explainability Methodology

## 1. Formulation
Gradient-weighted Class Activation Mapping (Grad-CAM) highlights spatial regions at a target convolutional layer $A$ that positively influence the raw score $y^c$ for target class $c$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k} \alpha_k^c A^k\right)$$

## 2. Implementation (`src/explainability/gradcam.py`)
- **Custom CNN Target Layer**: `features[-1].block[2]` (ConvBlock 3 ReLU activation before final `MaxPool2d`, yielding a `16 x 16` activation grid for `64 x 64` inputs).
- **ResNet-18 Target Layer**: `backbone.layer4[-1]` (final residual block, yielding a `2 x 2` activation grid for `64 x 64` inputs).
- **In-Place ReLU & Frozen-Parameter Safety**: Hooks attach gradients directly on the forward activation tensor (`output.register_hook`), and the cloned input tensor sets `requires_grad_(True)` so gradients flow cleanly even when backbone weights are frozen, without mutating model weights or affecting subsequent `/predict` calls.
- **Post-Processing**: Raw CAMs are min-max normalized to `[0.0, 1.0]`, bilinearly resized to original `(width, height)`, colorized with OpenCV `COLORMAP_JET`, and blended onto the original RGB image (`alpha = 0.45` default, configurable in `[0.1, 0.9]`).

## 3. API & UI Integration
- **Endpoint**: `POST /explain` (and `/api/explain`) accepts `file`, `model` (`resnet18` | `custom_cnn`), optional `target_class`, and optional `alpha`. Returns PNG base64 data URIs for the original image, heatmap, and overlay alongside activation stats and latency.
- **Frontend**: `GradCAMPanel.tsx` displays the 3-card comparison (Original, Grad-CAM Heatmap, Heatmap Overlay), target class selector, opacity slider, and model switcher.

## 4. Scientific Limitations
1. Grad-CAM is a local gradient heuristic—not proof of model correctness or domain validity. Out-of-distribution inputs still yield non-zero heatmaps.
2. ResNet-18's standard stride-32 downsampling produces a coarse `2 x 2` spatial grid at `layer4[-1]` on `64 x 64` EuroSAT tiles.
3. ReLU clipping discards negative feature contributions that suppress the target class.
