#ifndef MLP_ENGINE_HPP
#define MLP_ENGINE_HPP

#include "tensor.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <iostream>
#include <algorithm>

namespace dl {

enum class OptimizerType {
    BATCH_GD,
    SGD,
    MOMENTUM,
    NESTEROV
};

class Layer {
public:
    Tensor W; // Weights (in_dim, out_dim)
    Tensor b; // Biases (1, out_dim)

    // Gradients
    Tensor dW;
    Tensor db;

    // Velocity buffers for Momentum / Nesterov
    Tensor vW;
    Tensor vb;

    // Cache for backpropagation
    Tensor input_cache;
    Tensor z_cache;
    Tensor a_cache;

    Layer(size_t in_dim, size_t out_dim, unsigned seed = 42) {
        // Xavier / Glorot Initialization
        double limit = std::sqrt(6.0 / (in_dim + out_dim));
        W = Tensor::random({in_dim, out_dim}, 0.0, limit / 2.0, seed);
        b = Tensor({1, out_dim}, 0.0);

        dW = Tensor({in_dim, out_dim}, 0.0);
        db = Tensor({1, out_dim}, 0.0);

        vW = Tensor({in_dim, out_dim}, 0.0);
        vb = Tensor({1, out_dim}, 0.0);
    }

    Tensor forward(const Tensor& X, bool is_output = false) {
        input_cache = X;
        // Z = X * W + b
        Tensor XW = Tensor::matmul(X, W);
        z_cache = XW.add_broadcast(b);
        a_cache = z_cache;

        // Activation: LeakyReLU for hidden, Sigmoid or Softmax for output
        if (!is_output) {
            for (auto& val : a_cache.data) {
                val = (val > 0.0) ? val : 0.01 * val; // LeakyReLU
            }
        } else {
            // Sigmoid for binary/multilabel classification
            for (auto& val : a_cache.data) {
                val = 1.0 / (1.0 + std::exp(-std::clamp(val, -20.0, 20.0)));
            }
        }
        return a_cache;
    }

    Tensor backward(const Tensor& delta, bool is_output = false) {
        size_t batch_size = input_cache.shape[0];
        Tensor dZ = delta;

        if (!is_output) {
            // LeakyReLU derivative: 1 if z > 0 else 0.01
            for (size_t i = 0; i < dZ.data.size(); ++i) {
                double z = z_cache.data[i];
                double grad = (z > 0.0) ? 1.0 : 0.01;
                dZ.data[i] *= grad;
            }
        }

        // dW = X^T * dZ / batch_size
        Tensor Xt = input_cache.transpose2D();
        Tensor raw_dW = Tensor::matmul(Xt, dZ);
        for (size_t i = 0; i < dW.data.size(); ++i) {
            dW.data[i] = raw_dW.data[i] / static_cast<double>(batch_size);
        }

        // db = sum over batch rows
        for (size_t j = 0; j < b.shape[1]; ++j) {
            double sum_b = 0.0;
            for (size_t i = 0; i < batch_size; ++i) {
                sum_b += dZ.at2D(i, j);
            }
            db.data[j] = sum_b / static_cast<double>(batch_size);
        }

        // Return dX = dZ * W^T for next layer upstream
        Tensor Wt = W.transpose2D();
        return Tensor::matmul(dZ, Wt);
    }

    void update(OptimizerType opt, double lr, double momentum_gamma = 0.9, double l2_reg = 1e-4) {
        size_t w_len = W.data.size();
        for (size_t i = 0; i < w_len; ++i) {
            double grad = dW.data[i] + l2_reg * W.data[i]; // L2 weight decay regularization
            if (opt == OptimizerType::BATCH_GD || opt == OptimizerType::SGD) {
                W.data[i] -= lr * grad;
            } else if (opt == OptimizerType::MOMENTUM) {
                vW.data[i] = momentum_gamma * vW.data[i] + lr * grad;
                W.data[i] -= vW.data[i];
            } else if (opt == OptimizerType::NESTEROV) {
                double v_prev = vW.data[i];
                vW.data[i] = momentum_gamma * vW.data[i] + lr * grad;
                W.data[i] -= (1.0 + momentum_gamma) * vW.data[i] - momentum_gamma * v_prev;
            }
        }

        size_t b_len = b.data.size();
        for (size_t j = 0; j < b_len; ++j) {
            double grad = db.data[j];
            if (opt == OptimizerType::BATCH_GD || opt == OptimizerType::SGD) {
                b.data[j] -= lr * grad;
            } else if (opt == OptimizerType::MOMENTUM || opt == OptimizerType::NESTEROV) {
                vb.data[j] = momentum_gamma * vb.data[j] + lr * grad;
                b.data[j] -= vb.data[j];
            }
        }
    }
};

class MultilayerPerceptron {
public:
    std::vector<Layer> layers;
    std::vector<size_t> topology;

    MultilayerPerceptron(const std::vector<size_t>& topo, unsigned seed = 42) : topology(topo) {
        for (size_t i = 0; i < topo.size() - 1; ++i) {
            layers.emplace_back(topo[i], topo[i + 1], seed + static_cast<unsigned>(i));
        }
    }

    Tensor forward(const Tensor& X) {
        Tensor out = X;
        for (size_t i = 0; i < layers.size(); ++i) {
            bool is_last = (i + 1 == layers.size());
            out = layers[i].forward(out, is_last);
        }
        return out;
    }

    // Binary Cross Entropy Loss & Output Gradient computation
    // L = -1/N * Σ [y * log(p) + (1-y) * log(1-p)]
    double compute_loss_and_backward(const Tensor& Y_true, const Tensor& Y_pred) {
        size_t N = Y_true.shape[0];
        size_t D = Y_true.shape[1];
        double total_loss = 0.0;
        Tensor delta({N, D}, 0.0);

        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < D; ++j) {
                double y = Y_true.at2D(i, j);
                double p = std::clamp(Y_pred.at2D(i, j), 1e-12, 1.0 - 1e-12);
                total_loss += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
                // dL/dz for Sigmoid + BCE = (p - y)
                delta.at2D(i, j) = (p - y);
            }
        }
        total_loss /= static_cast<double>(N);

        // Propagate backwards through all layers
        Tensor current_delta = delta;
        for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
            bool is_last = (i + 1 == static_cast<int>(layers.size()));
            current_delta = layers[i].backward(current_delta, is_last);
        }

        return total_loss;
    }

    void update_weights(OptimizerType opt, double lr, double momentum = 0.9, double l2 = 1e-4) {
        for (auto& l : layers) {
            l.update(opt, lr, momentum, l2);
        }
    }

    // Numerical Gradient Checking to mathematically certify backpropagation correctness
    bool check_numerical_gradients(const Tensor& X_sample, const Tensor& Y_sample, double eps = 1e-5, double tolerance = 1e-4) {
        // Compute analytical gradients via forward + backward
        Tensor pred = forward(X_sample);
        compute_loss_and_backward(Y_sample, pred);

        std::cout << "[Numerical Gradient Check] Testing Layer 0 first 3 weights...\n";
        Layer& target_layer = layers[0];
        bool passed = true;

        for (size_t idx = 0; idx < std::min<size_t>(3, target_layer.W.data.size()); ++idx) {
            double original = target_layer.W.data[idx];

            // f(w + eps)
            target_layer.W.data[idx] = original + eps;
            Tensor pred_plus = forward(X_sample);
            double loss_plus = 0.0;
            for (size_t r = 0; r < Y_sample.shape[0]; ++r) {
                double y = Y_sample.at2D(r, 0);
                double p = std::clamp(pred_plus.at2D(r, 0), 1e-12, 1.0 - 1e-12);
                loss_plus += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            }
            loss_plus /= Y_sample.shape[0];

            // f(w - eps)
            target_layer.W.data[idx] = original - eps;
            Tensor pred_minus = forward(X_sample);
            double loss_minus = 0.0;
            for (size_t r = 0; r < Y_sample.shape[0]; ++r) {
                double y = Y_sample.at2D(r, 0);
                double p = std::clamp(pred_minus.at2D(r, 0), 1e-12, 1.0 - 1e-12);
                loss_minus += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            }
            loss_minus /= Y_sample.shape[0];

            target_layer.W.data[idx] = original; // Restore

            double num_grad = (loss_plus - loss_minus) / (2.0 * eps);
            double ana_grad = target_layer.dW.data[idx];
            double rel_error = std::abs(num_grad - ana_grad) / (std::max(std::abs(num_grad), std::abs(ana_grad)) + 1e-8);

            std::cout << "  Weight [" << idx << "] Analytical: " << ana_grad 
                      << " | Numerical: " << num_grad << " | RelError: " << rel_error << "\n";
            if (rel_error > tolerance) passed = false;
        }
        return passed;
    }
};

} // namespace dl

#endif // MLP_ENGINE_HPP
