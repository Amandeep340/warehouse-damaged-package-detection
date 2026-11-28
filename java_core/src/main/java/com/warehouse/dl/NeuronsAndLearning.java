package com.warehouse.dl;

public class NeuronsAndLearning {

    // 1. McCulloch-Pitts Neuron (Binary threshold logic)
    public static class McCullochPittsNeuron {
        public double threshold;
        public int[] weights;

        public McCullochPittsNeuron(int[] weights, double threshold) {
            this.weights = weights;
            this.threshold = threshold;
        }

        public int activate(int[] inputs) {
            if (inputs.length != weights.length) {
                throw new IllegalArgumentException("Input dimension mismatch");
            }
            double sum = 0;
            for (int i = 0; i < inputs.length; ++i) {
                sum += inputs[i] * weights[i];
            }
            return (sum >= threshold) ? 1 : 0;
        }
    }

    // 2. Sigmoid Neuron with continuous differentiable activation
    public static class SigmoidNeuron {
        public double[] weights;
        public double bias;

        public SigmoidNeuron(int inDim) {
            weights = new double[inDim];
            for (int i = 0; i < inDim; ++i) weights[i] = 0.1;
            bias = 0.0;
        }

        public static double sigmoid(double z) {
            return 1.0 / (1.0 + Math.exp(-z));
        }

        public static double sigmoidDerivative(double a) {
            return a * (1.0 - a);
        }

        public double forward(double[] x) {
            double z = bias;
            for (int i = 0; i < x.length; ++i) z += x[i] * weights[i];
            return sigmoid(z);
        }
    }

    // 3. Alternative Learning Paradigms: Hebbian, Modified Hebbian (Oja's rule), Competitive, Boltzmann
    public static class LearningParadigmDemos {

        // Basic Hebbian: Δw_i = η * y * x_i ("Neurons that fire together, wire together")
        public static void demoHebbian(double[][] patterns, double lr) {
            int dim = patterns[0].length;
            double[] weights = new double[dim];
            System.out.println("[Hebbian Learning Demo] Initial weights: 0.0");
            for (double[] pat : patterns) {
                double y = 0.0;
                for (int i = 0; i < dim; ++i) y += weights[i] * pat[i];
                if (y == 0.0) y = 1.0; // Bootstrap initial activation
                for (int i = 0; i < dim; ++i) {
                    weights[i] += lr * y * pat[i];
                }
            }
            System.out.print("  -> Final Hebbian weights: [ ");
            for (double w : weights) System.out.printf("%.4f ", w);
            System.out.println("]");
        }

        // Modified Hebbian (Oja's Rule): Δw_i = η * y * (x_i - y * w_i)
        public static void demoOjaModifiedHebbian(double[][] patterns, double lr) {
            int dim = patterns[0].length;
            double[] weights = new double[dim];
            double initVal = 1.0 / Math.sqrt(dim);
            for (int i = 0; i < dim; ++i) weights[i] = initVal;

            System.out.println("[Modified Hebbian (Oja's Rule)] Initial normalized weights.");
            for (int epoch = 0; epoch < 10; ++epoch) {
                for (double[] pat : patterns) {
                    double y = 0.0;
                    for (int i = 0; i < dim; ++i) y += weights[i] * pat[i];
                    for (int i = 0; i < dim; ++i) {
                        weights[i] += lr * y * (pat[i] - y * weights[i]);
                    }
                }
            }
            System.out.print("  -> Oja's extracted principal eigenvector weights: [ ");
            for (double w : weights) System.out.printf("%.4f ", w);
            System.out.println("]");
        }

        // Competitive Learning (Winner-Take-All / Self-Organizing prototypes)
        public static void demoCompetitiveLearning(double[][] patterns, int numClusters, double lr) {
            int dim = patterns[0].length;
            double[][] prototypes = new double[numClusters][dim];
            for (int k = 0; k < numClusters; ++k) {
                for (int d = 0; d < dim; ++d) prototypes[k][d] = 0.5;
            }
            prototypes[0][0] = 0.1;
            prototypes[1][0] = 0.9;

            for (int iter = 0; iter < 15; ++iter) {
                for (double[] x : patterns) {
                    int winner = 0;
                    double minDist = 1e9;
                    for (int k = 0; k < numClusters; ++k) {
                        double dist = 0.0;
                        for (int d = 0; d < dim; ++d) {
                            double diff = x[d] - prototypes[k][d];
                            dist += diff * diff;
                        }
                        if (dist < minDist) {
                            minDist = dist;
                            winner = k;
                        }
                    }
                    for (int d = 0; d < dim; ++d) {
                        prototypes[winner][d] += lr * (x[d] - prototypes[winner][d]);
                    }
                }
            }
            System.out.println("[Competitive Learning WTA] Cluster Prototypes converged:");
            for (int k = 0; k < numClusters; ++k) {
                System.out.print("  Prototype #" + k + ": [ ");
                for (double v : prototypes[k]) System.out.printf("%.4f ", v);
                System.out.println("]");
            }
        }

        // Boltzmann / Energy-based Learning Demonstration
        public static void demoBoltzmannEnergy(double w11, double a1, double b1) {
            System.out.println("[Energy-Based / Boltzmann Learning]");
            double E_11 = -(1.0 * 1.0 * w11 + 1.0 * a1 + 1.0 * b1);
            double E_10 = -(1.0 * 0.0 * w11 + 1.0 * a1 + 0.0 * b1);
            double T = 1.0;
            double P_11 = Math.exp(-E_11 / T);
            double P_10 = Math.exp(-E_10 / T);
            double Z = P_11 + P_10;
            System.out.printf("  Energy E(v=1,h=1): %.4f | Probability: %.4f\n", E_11, (P_11 / Z));
            System.out.printf("  Energy E(v=1,h=0): %.4f | Probability: %.4f\n", E_10, (P_10 / Z));
        }
    }
}
