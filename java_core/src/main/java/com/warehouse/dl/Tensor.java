package com.warehouse.dl;

import java.util.Arrays;
import java.util.Random;

public class Tensor {
    public int[] shape;
    public int[] strides;
    public double[] data;

    public static class SVDResult {
        public double[][] U;
        public double[] S;
        public double[][] V;

        public SVDResult(double[][] U, double[] S, double[][] V) {
            this.U = U;
            this.S = S;
            this.V = V;
        }
    }

    public Tensor(int[] shape, double initVal) {
        this.shape = Arrays.copyOf(shape, shape.length);
        computeStrides();
        int total = totalElements();
        this.data = new double[total];
        Arrays.fill(this.data, initVal);
    }

    public Tensor(int[] shape) {
        this(shape, 0.0);
    }

    public Tensor(int[] shape, double[] data) {
        this.shape = Arrays.copyOf(shape, shape.length);
        computeStrides();
        if (data.length != totalElements()) {
            throw new IllegalArgumentException("Data size does not match shape total elements");
        }
        this.data = Arrays.copyOf(data, data.length);
    }

    public static Tensor random(int[] shape, double mean, double stddev, long seed) {
        Tensor t = new Tensor(shape);
        Random rng = new Random(seed);
        for (int i = 0; i < t.data.length; ++i) {
            t.data[i] = mean + rng.nextGaussian() * stddev;
        }
        return t;
    }

    public int totalElements() {
        if (shape.length == 0) return 0;
        int total = 1;
        for (int s : shape) total *= s;
        return total;
    }

    private void computeStrides() {
        strides = new int[shape.length];
        if (shape.length == 0) return;
        int stride = 1;
        for (int i = shape.length - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }
    }

    public double at2D(int r, int c) {
        return data[r * strides[0] + c * strides[1]];
    }

    public void set2D(int r, int c, double val) {
        data[r * strides[0] + c * strides[1]] = val;
    }

    public Tensor transpose2D() {
        if (shape.length != 2) throw new IllegalArgumentException("Transpose2D requires 2D tensor");
        Tensor res = new Tensor(new int[]{shape[1], shape[0]});
        for (int r = 0; r < shape[0]; ++r) {
            for (int c = 0; c < shape[1]; ++c) {
                res.set2D(c, r, at2D(r, c));
            }
        }
        return res;
    }

    public static Tensor matmul(Tensor A, Tensor B) {
        if (A.shape.length != 2 || B.shape.length != 2) {
            throw new IllegalArgumentException("Matmul requires 2D tensors");
        }
        if (A.shape[1] != B.shape[0]) {
            throw new IllegalArgumentException("Dimension mismatch for matmul: A(" +
                    A.shape[0] + "," + A.shape[1] + ") x B(" +
                    B.shape[0] + "," + B.shape[1] + ")");
        }
        int M = A.shape[0];
        int K = A.shape[1];
        int N = B.shape[1];
        Tensor C = new Tensor(new int[]{M, N}, 0.0);
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                double a_ik = A.at2D(i, k);
                for (int j = 0; j < N; ++j) {
                    C.set2D(i, j, C.at2D(i, j) + a_ik * B.at2D(k, j));
                }
            }
        }
        return C;
    }

    public Tensor addBroadcast(Tensor bias) {
        if (shape.length != 2) throw new IllegalArgumentException("Broadcast add expects 2D parent tensor");
        int M = shape[0];
        int N = shape[1];
        if (bias.totalElements() != N) {
            throw new IllegalArgumentException("Bias size must match tensor columns for row-wise broadcast");
        }
        Tensor res = new Tensor(new int[]{M, N});
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                res.set2D(i, j, at2D(i, j) + bias.data[j]);
            }
        }
        return res;
    }

    public static double innerProduct(Tensor u, Tensor v) {
        if (u.totalElements() != v.totalElements()) {
            throw new IllegalArgumentException("Inner product requires equal dimension vectors");
        }
        double sum = 0.0;
        for (int i = 0; i < u.data.length; ++i) {
            sum += u.data[i] * v.data[i];
        }
        return sum;
    }

    public static SVDResult svdJacobi(Tensor A_in, int maxIter) {
        if (A_in.shape.length != 2) throw new IllegalArgumentException("SVD requires 2D matrix");
        int m = A_in.shape[0];
        int n = A_in.shape[1];

        Tensor V = new Tensor(new int[]{n, n}, 0.0);
        for (int i = 0; i < n; ++i) V.set2D(i, i, 1.0);

        Tensor B = new Tensor(A_in.shape, A_in.data);

        for (int iter = 0; iter < maxIter; ++iter) {
            double maxOff = 0.0;
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    double alpha = 0.0, beta = 0.0, gamma = 0.0;
                    for (int k = 0; k < m; ++k) {
                        alpha += B.at2D(k, i) * B.at2D(k, i);
                        beta  += B.at2D(k, j) * B.at2D(k, j);
                        gamma += B.at2D(k, i) * B.at2D(k, j);
                    }
                    maxOff = Math.max(maxOff, Math.abs(gamma));
                    if (Math.abs(gamma) < 1e-12) continue;

                    double zeta = (beta - alpha) / (2.0 * gamma);
                    double t = (zeta >= 0.0 ? 1.0 : -1.0) / (Math.abs(zeta) + Math.sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / Math.sqrt(1.0 + t * t);
                    double s = t * c;

                    for (int k = 0; k < m; ++k) {
                        double bi = B.at2D(k, i);
                        double bj = B.at2D(k, j);
                        B.set2D(k, i, c * bi - s * bj);
                        B.set2D(k, j, s * bi + c * bj);
                    }

                    for (int k = 0; k < n; ++k) {
                        double vi = V.at2D(k, i);
                        double vj = V.at2D(k, j);
                        V.set2D(k, i, c * vi - s * vj);
                        V.set2D(k, j, s * vi + c * vj);
                    }
                }
            }
            if (maxOff < 1e-9) break;
        }

        double[] S = new double[n];
        double[][] U = new double[m][n];
        double[][] V_out = new double[n][n];

        for (int j = 0; j < n; ++j) {
            double norm = 0.0;
            for (int k = 0; k < m; ++k) norm += B.at2D(k, j) * B.at2D(k, j);
            norm = Math.sqrt(norm);
            S[j] = norm;
            if (norm > 1e-12) {
                for (int k = 0; k < m; ++k) U[k][j] = B.at2D(k, j) / norm;
            }
            for (int k = 0; k < n; ++k) V_out[k][j] = V.at2D(k, j);
        }

        return new SVDResult(U, S, V_out);
    }

    public void print(String name) {
        if (name != null && !name.isEmpty()) {
            System.out.print("Tensor [" + name + "] shape: (");
        } else {
            System.out.print("Tensor shape: (");
        }
        for (int i = 0; i < shape.length; ++i) {
            System.out.print(shape[i] + (i + 1 < shape.length ? ", " : ""));
        }
        System.out.println(")");

        if (shape.length == 1) {
            System.out.print("  [ ");
            for (int i = 0; i < shape[0]; ++i) {
                System.out.printf("%.4f ", data[i]);
            }
            System.out.println("]");
        } else if (shape.length == 2) {
            for (int r = 0; r < shape[0]; ++r) {
                System.out.print("  [ ");
                for (int c = 0; c < shape[1]; ++c) {
                    System.out.printf("%.4f ", at2D(r, c));
                }
                System.out.println("]");
            }
        }
    }
}
