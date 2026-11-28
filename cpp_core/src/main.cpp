#include "tensor.hpp"
#include "neurons_and_learning.hpp"
#include "mlp_engine.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <chrono>

using namespace dl;

void run_section_1_2_tensors() {
    std::cout << "\n======================================================================\n";
    std::cout << "  PART 1: MATHEMATICAL TENSOR SANDBOX (BROADCASTING, SVD, INNER PRODUCT)\n";
    std::cout << "======================================================================\n";

    Tensor A({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    A.print("Matrix A (3x3)");

    Tensor B({3, 2}, {1, 0, 0, 1, 1, 1});
    B.print("Matrix B (3x2)");

    Tensor C = Tensor::matmul(A, B);
    C.print("Matmul C = A x B (3x2)");

    Tensor bias({1, 2}, {10.0, 20.0});
    Tensor C_biased = C.add_broadcast(bias);
    C_biased.print("C + Broadcast Bias (3x2)");

    Tensor u({3}, {1.0, 2.0, 3.0});
    Tensor v({3}, {4.0, -1.0, 2.0});
    double dot = Tensor::inner_product(u, v);
    std::cout << "[+] Inner Product u . v = " << dot << " (Expected: 1*4 + 2*-1 + 3*2 = 8.0)\n";

    std::cout << "\n[*] Computing One-Sided Jacobi SVD on 3x3 Cardboard Feature Covariance Matrix...\n";
    Tensor Cov({3, 3}, {4.0, 2.0, 0.5, 2.0, 5.0, 1.0, 0.5, 1.0, 3.0});
    auto svd = Tensor::svd_2x2_or_jacobi(Cov);
    std::cout << "Singular Values (Sigma): [ ";
    for (auto val : svd.S) std::cout << val << " ";
    std::cout << "]\n";
}

void run_section_3_neurons() {
    std::cout << "\n======================================================================\n";
    std::cout << "  PART 2: MCCULLOCH-PITTS & SIGMOID NEURONS, HEBBIAN & BOLTZMANN\n";
    std::cout << "======================================================================\n";

    std::cout << "[*] McCulloch-Pitts AND Gate (Threshold = 2, Weights = [1, 1]):\n";
    McCullochPittsNeuron mp_and({1, 1}, 2.0);
    std::vector<std::vector<int>> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (const auto& in : inputs) {
        std::cout << "  Input: (" << in[0] << ", " << in[1] << ") -> Output: " << mp_and.activate(in) << "\n";
    }

    std::cout << "\n[*] Sigmoid Continuous Differentiable Neuron Test:\n";
    SigmoidNeuron s_neuron(2);
    s_neuron.weights = {0.8, -0.5};
    s_neuron.bias = 0.1;
    double sig_out = s_neuron.forward({1.0, 2.0});
    std::cout << "  z = 0.1 + 0.8*1.0 - 0.5*2.0 = -0.1 -> Sigmoid(z) = " << sig_out << "\n";

    std::cout << "\n[*] Alternative Learning Paradigms:\n";
    std::vector<std::vector<double>> sample_patterns = {
        {1.0, 0.8, 0.2},
        {0.9, 0.7, 0.1},
        {0.1, 0.2, 0.9},
        {0.2, 0.1, 0.8}
    };
    LearningParadigmDemos::demo_hebbian(sample_patterns, 0.05);
    LearningParadigmDemos::demo_oja_modified_hebbian(sample_patterns, 0.05);
    LearningParadigmDemos::demo_competitive_learning(sample_patterns, 2, 0.1);
    LearningParadigmDemos::demo_boltzmann_energy(0.7, 0.3, -0.2);
}

void run_section_4_optimizers_and_gradcheck() {
    std::cout << "\n======================================================================\n";
    std::cout << "  PART 3: ABLATION OF OPTIMIZERS (BATCH GD, SGD, MOMENTUM, NESTEROV)\n";
    std::cout << "======================================================================\n";

    // Synthetic Package Quality Dataset (Input: [DAR%, AspectRatio, MeanHSV_V, MeanHSV_S], Output: [IsDivert?])
    // 6 sample warehouse parcels
    Tensor X({6, 4}, {
        0.00, 1.2, 85.0, 30.0, // Clean pass box
        0.02, 1.1, 80.0, 35.0, // Minor wrinkle
        0.15, 1.3, 75.0, 40.0, // Crushed corner divert
        0.00, 1.0, 90.0, 25.0, // Clean pass box
        0.28, 1.4, 70.0, 45.0, // Torn edge divert
        0.03, 1.0, 82.0, 32.0  // Minor scuff
    });
    // Target: 1 for divert, 0 for pass/minor
    Tensor Y({6, 1}, {
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0
    });

    std::vector<std::pair<OptimizerType, std::string>> optimizers = {
        {OptimizerType::BATCH_GD, "Batch Gradient Descent"},
        {OptimizerType::SGD, "Stochastic Gradient Descent"},
        {OptimizerType::MOMENTUM, "Polyak Classical Momentum (gamma=0.9)"},
        {OptimizerType::NESTEROV, "Nesterov Accelerated Gradient (NAG)"}
    };

    for (const auto& [opt_type, name] : optimizers) {
        MultilayerPerceptron mlp({4, 6, 1}, 100);
        double initial_loss = 0.0;
        double final_loss = 0.0;

        for (int epoch = 0; epoch < 100; ++epoch) {
            Tensor pred = mlp.forward(X);
            double loss = mlp.compute_loss_and_backward(Y, pred);
            if (epoch == 0) initial_loss = loss;
            mlp.update_weights(opt_type, 0.05, 0.85, 1e-4);
            if (epoch == 99) final_loss = loss;
        }

        std::cout << "  [Optimizer: " << name << "]\n"
                  << "     Initial BCE Loss: " << initial_loss 
                  << " -> Final Epoch 100 Loss: " << final_loss << "\n";
    }

    std::cout << "\n[*] Running Numerical Gradient Check to verify Backpropagation Chain Rule:\n";
    MultilayerPerceptron test_mlp({4, 3, 1}, 42);
    bool check_ok = test_mlp.check_numerical_gradients(X, Y);
    std::cout << "  -> Gradient Check Status: " << (check_ok ? "[PASS: Analytical == Numerical]" : "[FAIL]") << "\n";
}

int main(int argc, char** argv) {
    std::cout << "======================================================================\n";
    std::cout << "   DEEP LEARNING SEMESTER V: PROJECT 35 C++ FOUNDATIONS & TENSOR CORE\n";
    std::cout << "======================================================================\n";
    run_section_1_2_tensors();
    run_section_3_neurons();
    run_section_4_optimizers_and_gradcheck();
    std::cout << "\n[SUCCESS] All Mathematical Sandbox & Fundamental Neural Unit Tests Completed.\n";
    return 0;
}
