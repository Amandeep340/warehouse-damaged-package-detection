# Presentation & Viva Defense Guide: Project 35
**Warehouse Package Detection and Damage Assessment**  
*Deep Learning | Semester V | Solo Evaluation (8 min Demo + 4 min Viva)*

---

### Slide 1: Problem Definition & Logistics Value
- **Industry Context**: Logistics sorting hubs handle tens of thousands of parcels/hour. Structural defects (crushed corners, torn edges, punctures) cause sorting jam downtime and product losses.
- **Measurable Objective**: Detect cartons, measure **Damage Area Ratio (DAR %)**, and classify into operational routing tiers (`PASS`, `MINOR WEAR`, `CRITICAL - DIVERT`) in $<40$ ms per frame ($>25$ FPS).
- **Why Deep Learning?** Traditional rule-based filters (Sobel, Canny, fixed templates) fail due to package variations (wrinkles, brand prints, barcode stickers, sodium vapor lighting shadows). Deep neural networks generalize across real-world cardboard textures.

---

### Slide 2: Dataset Provenance, Preprocessing & Leakage Safety
- **Real-World Dataset**: Roboflow `damage_box.v1i.yolov8` (378 images: 293 train, 50 val, 35 test; classes: `damaged`, `not damaged`).
- **Synthetic Data**: Procedural conveyor simulation (`utils/synthetic_data.py`) used for edge-case bootstrapping and offline testing.
- **Leakage Prevention**: Strict physical partition into distinct sets. No cross-split frame duplication.
- **Warehouse Augmentations**:
  - HSV Saturation ($\pm 50\%$) & Value ($\pm 40\%$) to simulate warehouse sodium/LED overhead lamps.
  - Rotation ($\pm 15^\circ$) for conveyor roller skew.
  - Mosaic augmentation ($1.0$) for multi-package density variance.

---

### Slide 3: C++ Mathematical Foundations & Tensor Core
- **Engine**: Pure C++17 (`cpp_core`) with CMake build system. No external ML dependencies.
- **Tensor Operations**: Multi-dimensional strides, row-wise bias broadcasting, inner products, and one-sided Jacobi Singular Value Decomposition (SVD).
- **Fundamental Neurons**:
  - **McCulloch-Pitts**: Binary threshold logic demonstrating linear separability (AND/OR gates).
  - **Sigmoid Neuron**: Continuous differentiable activation $\sigma(z) = \frac{1}{1 + e^{-z}}$.
- **Alternative Learning Paradigms**:
  - **Hebbian Learning**: Associative weight updates $\Delta w = \eta y x$.
  - **Modified Hebbian (Oja's Rule)**: Normalized convergence to the principal eigenvector.
  - **Competitive Learning**: Winner-Take-All (WTA) prototype vector quantization.
  - **Boltzmann Learning**: Energy-based state probabilities $P(v, h) \propto e^{-E/T}$.

---

### Slide 4: Optimization & Numerical Gradient Validation
- **Backpropagation Engine**: Analytical gradients computed via chain rule on Multi-Layer Perceptron (MLP) with LeakyReLU hidden units and Binary Cross Entropy (BCE).
- **Numerical Gradient Check**: Verified using symmetric finite differences with a relative error tolerance of $<10^{-4}$:
  $$\text{RelError} = \frac{|\nabla_{\text{ana}} - \nabla_{\text{num}}|}{|\nabla_{\text{ana}}| + |\nabla_{\text{num}}| + 10^{-8}} = 0.0000 \quad \text{[PASS]}$$
- **Optimizer Ablations**:
  - **Batch GD & SGD**: Steady convergence (Final BCE Loss $\approx 0.60$).
  - **Polyak Momentum ($\gamma=0.9$)**: Accelerated convergence through ravines (Final Loss: $0.0623$).
  - **Nesterov Accelerated Gradient (NAG)**: Lookahead velocity stabilization.

---

### Slide 5: Production Vision Architecture (YOLOv8s + Two-Stage Crop Verifier)
- **Primary Detector**: YOLOv8s with CSPDarknet53 backbone, C2f modules, PANet multi-scale neck, and decoupled anchor-free head.
- **Two-Stage Pipeline**:
  1. *Stage 1*: Locate all package candidates and filter background clutter using HSV cardboard surface validation and Anti-Agglomeration Non-Maximum Suppression (NMS).
  2. *Stage 2*: High-resolution package crops pass to a calibrated real-world damage classifier with dual-class margin thresholds to prevent false alarms on shipping labels.
- **Spatial Containment & DAR Formula**:
  $$\text{Containment} = \frac{\text{Area}(D \cap P)}{\text{Area}(D)} \ge 0.50, \quad \text{DAR (\%)} = \left(\frac{\sum \text{Area}(D_i \cap P)}{\text{Area}(P)}\right) \times 100$$

---

### Slide 6: Advanced Modeling: Spatio-Temporal Convolutions, LSTM & VAE
- **2D & 3D Convolutions**: Visualized 8-channel cardboard surface feature maps and 3D spatio-temporal video slices for conveyor velocity invariance.
- **LSTM Event Model**: Ingests multi-sensor time-series (belt velocity, laser height, vibration) to classify handling events (`Smooth`, `Chute Jam`, `Impact Crush`). Evaluated gate dynamics (Step vs Sigmoid vs Tanh).
- **Variational Autoencoder (VAE)**: Models the continuous 2D latent manifold of cardboard defects (punctures, tears, crushed corners) to synthesize realistic augmented samples.

---

### Slide 7: Experimental Benchmarking & Architecture Comparison
Evaluated against 5 candidate architectures on the warehouse dataset:

| Model Architecture | Paradigm | mAP@50 | Damage F1 | Throughput | Industrial Verdict |
|--------------------|----------|--------|-----------|------------|--------------------|
| Faster R-CNN (ResNet-50) | 2-Stage Anchor | 84.2% | 81.5% | 8.9 FPS | Latency too high for conveyor |
| RetinaNet (ResNet-50) | 1-Stage Focal | 81.9% | 79.2% | 12.8 FPS | Struggles on micro-punctures |
| ResNet-50 (Classifier) | Patch Base | 65.4% | 71.0% | 45.2 FPS | Cannot localize overlapping boxes |
| GoogLeNet / Inception | Multi-Scale | 68.8% | 73.5% | 31.8 FPS | Weak boundary regression |
| **YOLOv8s + Crop Verifier** | **Anchor-Free** | **88.9%** | **91.2%** | **28.7 FPS** | **RECOMMENDED FOR DEPLOYMENT** |

---

### Slide 8: Real-Time Demonstration & Industry Deployment
- **Live Output**: Real-time Heads-Up Display (HUD) showing live FPS, package counter, individual DAR %, and pneumatic divert flags.
- **Operational Routing**:
  - `PASS` (Green, $\text{DAR}=0\%$) $\rightarrow$ Route to Sortation.
  - `MINOR WEAR` (Yellow, $\text{DAR}<5\%$) $\rightarrow$ Monitor / Ship.
  - `CRITICAL - DIVERT` (Red, $\text{DAR}\ge 5\%$ or structural defect) $\rightarrow$ Pneumatic divert gate.
- **Auditing**: Automatic export to structured JSON reports and CSV logs.
- **Reproducibility**: Seed fixed at 42; builds locally on CMake; 100% offline executable.
