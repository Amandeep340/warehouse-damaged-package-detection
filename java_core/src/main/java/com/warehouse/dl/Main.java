package com.warehouse.dl;

import java.util.LinkedHashMap;
import java.util.Map;

public class Main {

    public static void runSection1Tensors() {
        System.out.println("\n======================================================================");
        System.out.println("  PART 1: MATHEMATICAL TENSOR SANDBOX (BROADCASTING, SVD, INNER PRODUCT)");
        System.out.println("======================================================================");

        Tensor A = new Tensor(new int[]{3, 3}, new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9});
        A.print("Matrix A (3x3)");

        Tensor B = new Tensor(new int[]{3, 2}, new double[]{1, 0, 0, 1, 1, 1});
        B.print("Matrix B (3x2)");

        Tensor C = Tensor.matmul(A, B);
        C.print("Matmul C = A x B (3x2)");

        Tensor bias = new Tensor(new int[]{1, 2}, new double[]{10.0, 20.0});
        Tensor C_biased = C.addBroadcast(bias);
        C_biased.print("C + Broadcast Bias (3x2)");

        Tensor u = new Tensor(new int[]{3}, new double[]{1.0, 2.0, 3.0});
        Tensor v = new Tensor(new int[]{3}, new double[]{4.0, -1.0, 2.0});
        double dot = Tensor.innerProduct(u, v);
        System.out.printf("[+] Inner Product u . v = %.4f (Expected: 1*4 + 2*-1 + 3*2 = 8.0)\n", dot);

        System.out.println("\n[*] Computing One-Sided Jacobi SVD on 3x3 Cardboard Feature Covariance Matrix...");
        Tensor Cov = new Tensor(new int[]{3, 3}, new double[]{
                4.0, 2.0, 0.5,
                2.0, 5.0, 1.0,
                0.5, 1.0, 3.0
        });
        Tensor.SVDResult svd = Tensor.svdJacobi(Cov, 100);
        System.out.print("Singular Values (Sigma): [ ");
        for (double val : svd.S) System.out.printf("%.4f ", val);
        System.out.println("]");
    }

    public static void runSection2Neurons() {
        System.out.println("\n======================================================================");
        System.out.println("  PART 2: MCCULLOCH-PITTS & SIGMOID NEURONS, HEBBIAN & BOLTZMANN");
        System.out.println("======================================================================");

        System.out.println("[*] McCulloch-Pitts AND Gate (Threshold = 2, Weights = [1, 1]):");
        NeuronsAndLearning.McCullochPittsNeuron mpAnd = new NeuronsAndLearning.McCullochPittsNeuron(new int[]{1, 1}, 2.0);
        int[][] inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        for (int[] in : inputs) {
            System.out.printf("  Input: (%d, %d) -> Output: %d\n", in[0], in[1], mpAnd.activate(in));
        }

        System.out.println("\n[*] Sigmoid Continuous Differentiable Neuron Test:");
        NeuronsAndLearning.SigmoidNeuron sNeuron = new NeuronsAndLearning.SigmoidNeuron(2);
        sNeuron.weights = new double[]{0.8, -0.5};
        sNeuron.bias = 0.1;
        double sigOut = sNeuron.forward(new double[]{1.0, 2.0});
        System.out.printf("  z = 0.1 + 0.8*1.0 - 0.5*2.0 = -0.1 -> Sigmoid(z) = %.4f\n", sigOut);

        System.out.println("\n[*] Alternative Learning Paradigms:");
        double[][] samplePatterns = {
                {1.0, 0.8, 0.2},
                {0.9, 0.7, 0.1},
                {0.1, 0.2, 0.9},
                {0.2, 0.1, 0.8}
        };
        NeuronsAndLearning.LearningParadigmDemos.demoHebbian(samplePatterns, 0.05);
        NeuronsAndLearning.LearningParadigmDemos.demoOjaModifiedHebbian(samplePatterns, 0.05);
        NeuronsAndLearning.LearningParadigmDemos.demoCompetitiveLearning(samplePatterns, 2, 0.1);
        NeuronsAndLearning.LearningParadigmDemos.demoBoltzmannEnergy(0.7, 0.3, -0.2);
    }

    public static void runSection3Optimizers() {
        System.out.println("\n======================================================================");
        System.out.println("  PART 3: ABLATION OF OPTIMIZERS (BATCH GD, SGD, MOMENTUM, NESTEROV)");
        System.out.println("======================================================================");

        Tensor X = new Tensor(new int[]{6, 4}, new double[]{
                0.00, 1.2, 85.0, 30.0, // Clean pass box
                0.02, 1.1, 80.0, 35.0, // Minor wrinkle
                0.15, 1.3, 75.0, 40.0, // Crushed corner divert
                0.00, 1.0, 90.0, 25.0, // Clean pass box
                0.28, 1.4, 70.0, 45.0, // Torn edge divert
                0.03, 1.0, 82.0, 32.0  // Minor scuff
        });

        Tensor Y = new Tensor(new int[]{6, 1}, new double[]{
                0.0,
                0.0,
                1.0,
                0.0,
                1.0,
                0.0
        });

        Map<MLPEngine.OptimizerType, String> optimizers = new LinkedHashMap<>();
        optimizers.put(MLPEngine.OptimizerType.BATCH_GD, "Batch Gradient Descent");
        optimizers.put(MLPEngine.OptimizerType.SGD, "Stochastic Gradient Descent");
        optimizers.put(MLPEngine.OptimizerType.MOMENTUM, "Polyak Classical Momentum (gamma=0.9)");
        optimizers.put(MLPEngine.OptimizerType.NESTEROV, "Nesterov Accelerated Gradient (NAG)");

        for (Map.Entry<MLPEngine.OptimizerType, String> entry : optimizers.entrySet()) {
            MLPEngine.MultilayerPerceptron mlp = new MLPEngine.MultilayerPerceptron(new int[]{4, 6, 1}, 100);
            double initialLoss = 0.0;
            double finalLoss = 0.0;

            for (int epoch = 0; epoch < 100; ++epoch) {
                Tensor pred = mlp.forward(X);
                double loss = mlp.computeLossAndBackward(Y, pred);
                if (epoch == 0) initialLoss = loss;
                mlp.updateWeights(entry.getKey(), 0.05, 0.85, 1e-4);
                if (epoch == 99) finalLoss = loss;
            }

            System.out.printf("  [Optimizer: %s]\n     Initial BCE Loss: %.4f -> Final Epoch 100 Loss: %.4f\n",
                    entry.getValue(), initialLoss, finalLoss);
        }

        System.out.println("\n[*] Running Numerical Gradient Check to verify Backpropagation Chain Rule:");
        MLPEngine.MultilayerPerceptron testMlp = new MLPEngine.MultilayerPerceptron(new int[]{4, 3, 1}, 42);
        boolean checkOk = testMlp.checkNumericalGradients(X, Y, 1e-5, 1e-4);
        System.out.println("  -> Gradient Check Status: " + (checkOk ? "[PASS: Analytical == Numerical]" : "[FAIL]"));
    }

    public static void main(String[] args) {
        System.out.println("======================================================================");
        System.out.println("   DEEP LEARNING SEMESTER V: PROJECT 35 JAVA FOUNDATIONS & TENSOR CORE");
        System.out.println("======================================================================");
        runSection1Tensors();
        runSection2Neurons();
        runSection3Optimizers();
        System.out.println("\n[SUCCESS] All Mathematical Sandbox & Fundamental Neural Unit Tests Completed.");
    }
}
