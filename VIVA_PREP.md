# Viva Defense & Technical Questions Cheat Sheet
**Course: Deep Learning (Sem V) | Project 35: Warehouse Package Detection & Damage Assessment**

### 1. Conceptual & Mathematics
- **Q: Why is Anchor-Free detection better for warehouse cardboard packages than Anchor-Based (e.g. Faster R-CNN)?**  
  *A:* Anchor boxes require predefined aspect ratio priors that fail when packages are irregularly stacked, crushed, or seen under steep perspective angles. Anchor-free architectures (like YOLOv8) directly predict bounding box center offsets and boundary distance vectors (Distribution Focal Loss), reducing hyperparameter tuning and handling arbitrary carton aspect ratios.

- **Q: Explain how you validated backpropagation in your C++ tensor core.**  
  *A:* We used symmetric numerical gradient checking:
  $$\nabla_{\text{num}} = \frac{L(w + \epsilon) - L(w - \epsilon)}{2\epsilon}$$
  We computed analytical gradients via chain rule on the MLP forward pass, comparing them to numerical finite differences with $\epsilon = 10^{-5}$. The relative error was strictly $< 10^{-4}$ (measured $0.0000$), certifying mathematical correctness.

- **Q: What is the difference between Hebbian learning and Oja's rule?**  
  *A:* Standard Hebbian learning ($\Delta w_i = \eta y x_i$) is unstable because positive feedback leads to unbounded weight growth. Oja's rule adds a weight decay normalization term proportional to the square of the output: $\Delta w_i = \eta y (x_i - y w_i)$, forcing weights to converge to the principal eigenvector of the input data covariance matrix (performing online PCA).

- **Q: Explain the Damage Area Ratio (DAR %) formula.**  
  *A:* $\text{DAR (\%)} = \frac{\sum \text{Area}(D_i \cap P)}{\text{Area}(P)} \times 100$. A defect $D_i$ is mapped to parent package $P$ only if the spatial containment $\frac{\text{Area}(D_i \cap P)}{\text{Area}(D_i)} \ge 0.50$ (50%). If $\text{DAR} \ge 5\%$ or the defect is structural (`torn`, `crushed_corner`), the package is diverted.

### 2. Implementation & Code Navigation
- **`java_core/src/main/java/com/warehouse/dl/`**: Complete Java 21 / Maven implementation of tensors, SVD, McCulloch-Pitts & Sigmoid neurons, Hebbian/Oja/Boltzmann learning, MLP backprop, and numerical gradient checking.
- **`cpp_core/include/tensor.hpp`**: Demonstrates multi-dimensional strides, broadcasting, inner products, and one-sided Jacobi SVD in C++.
- **`cpp_core/include/mlp_engine.hpp`**: Implements layer forward/backward, cross-entropy loss, and Batch GD, SGD, Polyak Momentum, and Nesterov optimizers.
- **`advanced_models/advanced_architectures.py`**: Contains the PyTorch LSTM handling event model, VAE defect augmenter, and 2D/3D convolution visualizers.
- **`evaluate_benchmark.py`**: Benchmarks Faster R-CNN vs. RetinaNet vs. ResNet vs. GoogLeNet vs. YOLOv8s.
- **`utils/severity.py`**: Contains DAR calculations, spatial containment, HSV cardboard surface validation, and anti-agglomeration NMS.
- **`assess.py`**: Real-time CLI inference engine with live HUD overlay.

### 3. Quick Reference Metric Numbers
- Real-World Dataset: 378 images (293 train, 50 val, 35 test)
- YOLOv8s + Crop Verifier: **88.9% mAP@50**, **94.9% Precision**, **91.2% F1**
- Conveyor Real-Time Throughput: **28.7 FPS** ($34.8$ ms/frame latency on standard hardware)
- Divert Threshold: $\ge 5.0\%$ DAR or structural defect flag.
