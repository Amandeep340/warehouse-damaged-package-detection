#ifndef NEURONS_AND_LEARNING_HPP
#define NEURONS_AND_LEARNING_HPP

#include "tensor.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <iostream>
#include <functional>

namespace dl {

// 1. McCulloch-Pitts Neuron (Binary threshold logic)
class McCullochPittsNeuron {
public:
    double threshold;
    std::vector<int> weights; // Typically +1 (excitatory) or -1 (inhibitory)

    McCullochPittsNeuron(const std::vector<int>& w, double theta) 
        : weights(w), threshold(theta) {}

    int activate(const std::vector<int>& inputs) const {
        if (inputs.size() != weights.size()) throw std::invalid_argument("Input dimension mismatch");
        double sum = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            sum += inputs[i] * weights[i];
        }
        return (sum >= threshold) ? 1 : 0;
    }
};

// 2. Sigmoid Neuron with continuous differentiable activation
class SigmoidNeuron {
public:
    std::vector<double> weights;
    double bias;

    SigmoidNeuron(size_t in_dim) : weights(in_dim, 0.1), bias(0.0) {}

    static double sigmoid(double z) {
        return 1.0 / (1.0 + std::exp(-z));
    }

    static double sigmoid_derivative(double a) {
        // a = sigmoid(z)
        return a * (1.0 - a);
    }

    double forward(const std::vector<double>& x) const {
        double z = bias;
        for (size_t i = 0; i < x.size(); ++i) z += x[i] * weights[i];
        return sigmoid(z);
    }
};

// 3. Alternative Learning Paradigms: Hebbian, Modified Hebbian (Oja's rule), Competitive, Boltzmann
class LearningParadigmDemos {
public:
    // Basic Hebbian: Δw_i = η * y * x_i  ("Neurons that fire together, wire together")
    static void demo_hebbian(const std::vector<std::vector<double>>& patterns, double lr = 0.05) {
        size_t dim = patterns[0].size();
        std::vector<double> weights(dim, 0.0);
        std::cout << "[Hebbian Learning Demo] Initial weights: 0.0\n";
        for (const auto& pat : patterns) {
            // Activation y = w^T * x
            double y = 0.0;
            for (size_t i = 0; i < dim; ++i) y += weights[i] * pat[i];
            if (y == 0.0) y = 1.0; // Bootstrap initial activation
            for (size_t i = 0; i < dim; ++i) {
                weights[i] += lr * y * pat[i];
            }
        }
        std::cout << "  -> Final Hebbian weights: [ ";
        for (auto w : weights) std::cout << w << " ";
        std::cout << "]\n";
    }

    // Modified Hebbian (Oja's Rule): Δw_i = η * y * (x_i - y * w_i) prevents unbounded weight explosion
    static void demo_oja_modified_hebbian(const std::vector<std::vector<double>>& patterns, double lr = 0.05) {
        size_t dim = patterns[0].size();
        std::vector<double> weights(dim, 1.0 / std::sqrt(dim));
        std::cout << "[Modified Hebbian (Oja's Rule)] Initial normalized weights.\n";
        for (int epoch = 0; epoch < 10; ++epoch) {
            for (const auto& pat : patterns) {
                double y = 0.0;
                for (size_t i = 0; i < dim; ++i) y += weights[i] * pat[i];
                for (size_t i = 0; i < dim; ++i) {
                    weights[i] += lr * y * (pat[i] - y * weights[i]);
                }
            }
        }
        std::cout << "  -> Oja's extracted principal eigenvector weights: [ ";
        for (auto w : weights) std::cout << w << " ";
        std::cout << "]\n";
    }

    // Competitive Learning (Winner-Take-All / Self-Organizing prototype vectors)
    static void demo_competitive_learning(const std::vector<std::vector<double>>& patterns, size_t num_clusters = 2, double lr = 0.1) {
        size_t dim = patterns[0].size();
        std::vector<std::vector<double>> prototypes(num_clusters, std::vector<double>(dim, 0.5));
        prototypes[0][0] = 0.1; prototypes[1][0] = 0.9; // Perturb seeds

        for (int iter = 0; iter < 15; ++iter) {
            for (const auto& x : patterns) {
                // Find winner prototype with minimum Euclidean distance
                int winner = 0;
                double min_dist = 1e9;
                for (size_t k = 0; k < num_clusters; ++k) {
                    double dist = 0.0;
                    for (size_t d = 0; d < dim; ++d) {
                        double diff = x[d] - prototypes[k][d];
                        dist += diff * diff;
                    }
                    if (dist < min_dist) {
                        min_dist = dist;
                        winner = k;
                    }
                }
                // Update winner toward pattern
                for (size_t d = 0; d < dim; ++d) {
                    prototypes[winner][d] += lr * (x[d] - prototypes[winner][d]);
                }
            }
        }
        std::cout << "[Competitive Learning WTA] Cluster Prototypes converged:\n";
        for (size_t k = 0; k < num_clusters; ++k) {
            std::cout << "  Prototype #" << k << ": [ ";
            for (auto v : prototypes[k]) std::cout << v << " ";
            std::cout << "]\n";
        }
    }

    // Boltzmann / Energy-based Learning Demonstration
    // Energy E(v, h) = - Σ v_i h_j w_ij - Σ a_i v_i - Σ b_j h_j
    static void demo_boltzmann_energy(double w11 = 0.5, double a1 = 0.2, double b1 = -0.1) {
        std::cout << "[Energy-Based / Boltzmann Learning]\n";
        // Compute Boltzmann probabilities for state (v=1, h=1) vs (v=1, h=0)
        double E_11 = -(1.0 * 1.0 * w11 + 1.0 * a1 + 1.0 * b1);
        double E_10 = -(1.0 * 0.0 * w11 + 1.0 * a1 + 0.0 * b1);
        double T = 1.0; // Temperature
        double P_11 = std::exp(-E_11 / T);
        double P_10 = std::exp(-E_10 / T);
        double Z = P_11 + P_10; // Partition function slice
        std::cout << "  Energy E(v=1,h=1): " << E_11 << " | Probability: " << (P_11 / Z) << "\n";
        std::cout << "  Energy E(v=1,h=0): " << E_10 << " | Probability: " << (P_10 / Z) << "\n";
    }
};

} // namespace dl

#endif // NEURONS_AND_LEARNING_HPP
