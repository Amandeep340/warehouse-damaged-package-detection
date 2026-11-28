package com.warehouse.dl;

import java.util.ArrayList;
import java.util.List;

public class MLPEngine {

    public enum OptimizerType {
        BATCH_GD,
        SGD,
        MOMENTUM,
        NESTEROV
    }

    public static class Layer {
        public Tensor W;
        public Tensor b;
        public Tensor dW;
        public Tensor db;
        public Tensor vW;
        public Tensor vb;

        public Tensor inputCache;
        public Tensor zCache;
        public Tensor aCache;

        public Layer(int inDim, int outDim, long seed) {
            double limit = Math.sqrt(6.0 / (inDim + outDim));
            W = Tensor.random(new int[]{inDim, outDim}, 0.0, limit / 2.0, seed);
            b = new Tensor(new int[]{1, outDim}, 0.0);

            dW = new Tensor(new int[]{inDim, outDim}, 0.0);
            db = new Tensor(new int[]{1, outDim}, 0.0);

            vW = new Tensor(new int[]{inDim, outDim}, 0.0);
            vb = new Tensor(new int[]{1, outDim}, 0.0);
        }

        public Tensor forward(Tensor X, boolean isOutput) {
            inputCache = X;
            Tensor XW = Tensor.matmul(X, W);
            zCache = XW.addBroadcast(b);
            aCache = new Tensor(zCache.shape, zCache.data);

            if (!isOutput) {
                // LeakyReLU for hidden layers
                for (int i = 0; i < aCache.data.length; ++i) {
                    double val = aCache.data[i];
                    aCache.data[i] = (val > 0.0) ? val : 0.01 * val;
                }
            } else {
                // Sigmoid for output
                for (int i = 0; i < aCache.data.length; ++i) {
                    double val = aCache.data[i];
                    val = Math.max(-20.0, Math.min(20.0, val));
                    aCache.data[i] = 1.0 / (1.0 + Math.exp(-val));
                }
            }
            return aCache;
        }

        public Tensor backward(Tensor delta, boolean isOutput) {
            int batchSize = inputCache.shape[0];
            Tensor dZ = new Tensor(delta.shape, delta.data);

            if (!isOutput) {
                for (int i = 0; i < dZ.data.length; ++i) {
                    double z = zCache.data[i];
                    double grad = (z > 0.0) ? 1.0 : 0.01;
                    dZ.data[i] *= grad;
                }
            }

            Tensor Xt = inputCache.transpose2D();
            Tensor rawDW = Tensor.matmul(Xt, dZ);
            for (int i = 0; i < dW.data.length; ++i) {
                dW.data[i] = rawDW.data[i] / (double) batchSize;
            }

            for (int j = 0; j < b.shape[1]; ++j) {
                double sumB = 0.0;
                for (int i = 0; i < batchSize; ++i) {
                    sumB += dZ.at2D(i, j);
                }
                db.data[j] = sumB / (double) batchSize;
            }

            Tensor Wt = W.transpose2D();
            return Tensor.matmul(dZ, Wt);
        }

        public void update(OptimizerType opt, double lr, double momentumGamma, double l2Reg) {
            int wLen = W.data.length;
            for (int i = 0; i < wLen; ++i) {
                double grad = dW.data[i] + l2Reg * W.data[i];
                if (opt == OptimizerType.BATCH_GD || opt == OptimizerType.SGD) {
                    W.data[i] -= lr * grad;
                } else if (opt == OptimizerType.MOMENTUM) {
                    vW.data[i] = momentumGamma * vW.data[i] + lr * grad;
                    W.data[i] -= vW.data[i];
                } else if (opt == OptimizerType.NESTEROV) {
                    double vPrev = vW.data[i];
                    vW.data[i] = momentumGamma * vW.data[i] + lr * grad;
                    W.data[i] -= (1.0 + momentumGamma) * vW.data[i] - momentumGamma * vPrev;
                }
            }

            int bLen = b.data.length;
            for (int j = 0; j < bLen; ++j) {
                double grad = db.data[j];
                if (opt == OptimizerType.BATCH_GD || opt == OptimizerType.SGD) {
                    b.data[j] -= lr * grad;
                } else if (opt == OptimizerType.MOMENTUM || opt == OptimizerType.NESTEROV) {
                    vb.data[j] = momentumGamma * vb.data[j] + lr * grad;
                    b.data[j] -= vb.data[j];
                }
            }
        }
    }

    public static class MultilayerPerceptron {
        public List<Layer> layers = new ArrayList<>();
        public int[] topology;

        public MultilayerPerceptron(int[] topo, long seed) {
            this.topology = topo;
            for (int i = 0; i < topo.length - 1; ++i) {
                layers.add(new Layer(topo[i], topo[i + 1], seed + i));
            }
        }

        public Tensor forward(Tensor X) {
            Tensor out = X;
            for (int i = 0; i < layers.size(); ++i) {
                boolean isLast = (i + 1 == layers.size());
                out = layers.get(i).forward(out, isLast);
            }
            return out;
        }

        public double computeLossAndBackward(Tensor Y_true, Tensor Y_pred) {
            int N = Y_true.shape[0];
            int D = Y_true.shape[1];
            double totalLoss = 0.0;
            Tensor delta = new Tensor(new int[]{N, D}, 0.0);

            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < D; ++j) {
                    double y = Y_true.at2D(i, j);
                    double p = Math.max(1e-12, Math.min(1.0 - 1e-12, Y_pred.at2D(i, j)));
                    totalLoss += -(y * Math.log(p) + (1.0 - y) * Math.log(1.0 - p));
                    delta.set2D(i, j, p - y);
                }
            }
            totalLoss /= (double) N;

            Tensor currentDelta = delta;
            for (int i = layers.size() - 1; i >= 0; --i) {
                boolean isLast = (i + 1 == layers.size());
                currentDelta = layers.get(i).backward(currentDelta, isLast);
            }

            return totalLoss;
        }

        public void updateWeights(OptimizerType opt, double lr, double momentum, double l2) {
            for (Layer l : layers) {
                l.update(opt, lr, momentum, l2);
            }
        }

        public boolean checkNumericalGradients(Tensor X_sample, Tensor Y_sample, double eps, double tolerance) {
            Tensor pred = forward(X_sample);
            computeLossAndBackward(Y_sample, pred);

            System.out.println("[Numerical Gradient Check] Testing Layer 0 first 3 weights...");
            Layer targetLayer = layers.get(0);
            boolean passed = true;

            int checkCount = Math.min(3, targetLayer.W.data.length);
            for (int idx = 0; idx < checkCount; ++idx) {
                double original = targetLayer.W.data[idx];

                targetLayer.W.data[idx] = original + eps;
                Tensor predPlus = forward(X_sample);
                double lossPlus = 0.0;
                for (int r = 0; r < Y_sample.shape[0]; ++r) {
                    double y = Y_sample.at2D(r, 0);
                    double p = Math.max(1e-12, Math.min(1.0 - 1e-12, predPlus.at2D(r, 0)));
                    lossPlus += -(y * Math.log(p) + (1.0 - y) * Math.log(1.0 - p));
                }
                lossPlus /= Y_sample.shape[0];

                targetLayer.W.data[idx] = original - eps;
                Tensor predMinus = forward(X_sample);
                double lossMinus = 0.0;
                for (int r = 0; r < Y_sample.shape[0]; ++r) {
                    double y = Y_sample.at2D(r, 0);
                    double p = Math.max(1e-12, Math.min(1.0 - 1e-12, predMinus.at2D(r, 0)));
                    lossMinus += -(y * Math.log(p) + (1.0 - y) * Math.log(1.0 - p));
                }
                lossMinus /= Y_sample.shape[0];

                targetLayer.W.data[idx] = original;

                double numGrad = (lossPlus - lossMinus) / (2.0 * eps);
                double anaGrad = targetLayer.dW.data[idx];
                double relError = Math.abs(numGrad - anaGrad) / (Math.max(Math.abs(numGrad), Math.abs(anaGrad)) + 1e-8);

                System.out.printf("  Weight [%d] Analytical: %.4f | Numerical: %.4f | RelError: %.4f\n",
                        idx, anaGrad, numGrad, relError);
                if (relError > tolerance) passed = false;
            }
            return passed;
        }
    }
}
