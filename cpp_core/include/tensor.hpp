#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <iomanip>
#include <string>
#include <random>

namespace dl {

class Tensor;

struct SVDResult {
    std::vector<std::vector<double>> U;
    std::vector<double> S; // singular values 1D
    std::vector<std::vector<double>> V;
};

class Tensor {
public:
    std::vector<size_t> shape;
    std::vector<size_t> strides;
    std::vector<double> data;

    Tensor() : shape({0}), strides({0}) {}

    Tensor(const std::vector<size_t>& sh, double init_val = 0.0) : shape(sh) {
        compute_strides();
        size_t total = total_elements();
        data.assign(total, init_val);
    }

    Tensor(const std::vector<size_t>& sh, const std::vector<double>& d) : shape(sh), data(d) {
        compute_strides();
        if (data.size() != total_elements()) {
            throw std::invalid_argument("Data size does not match shape total elements");
        }
    }

    static Tensor random(const std::vector<size_t>& sh, double mean = 0.0, double stddev = 1.0, unsigned seed = 42) {
        Tensor t(sh);
        std::mt19937 gen(seed);
        std::normal_distribution<double> dist(mean, stddev);
        for (auto& val : t.data) {
            val = dist(gen);
        }
        return t;
    }

    size_t total_elements() const {
        if (shape.empty()) return 0;
        size_t total = 1;
        for (auto s : shape) total *= s;
        return total;
    }

    void compute_strides() {
        strides.resize(shape.size());
        if (shape.empty()) return;
        size_t stride = 1;
        for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }
    }

    size_t get_flat_index(const std::vector<size_t>& idx) const {
        if (idx.size() != shape.size()) throw std::invalid_argument("Index rank mismatch");
        size_t flat = 0;
        for (size_t i = 0; i < idx.size(); ++i) {
            if (idx[i] >= shape[i]) throw std::out_of_range("Index out of bounds");
            flat += idx[i] * strides[i];
        }
        return flat;
    }

    double at(const std::vector<size_t>& idx) const {
        return data[get_flat_index(idx)];
    }

    double& at(const std::vector<size_t>& idx) {
        return data[get_flat_index(idx)];
    }

    double at2D(size_t r, size_t c) const {
        return data[r * strides[0] + c * strides[1]];
    }

    double& at2D(size_t r, size_t c) {
        return data[r * strides[0] + c * strides[1]];
    }

    Tensor reshape(const std::vector<size_t>& new_shape) const {
        size_t new_total = 1;
        for (auto s : new_shape) new_total *= s;
        if (new_total != total_elements()) {
            throw std::invalid_argument("Total elements mismatch in reshape");
        }
        Tensor res(new_shape);
        res.data = this->data;
        return res;
    }

    Tensor transpose2D() const {
        if (shape.size() != 2) throw std::invalid_argument("Transpose2D requires 2D tensor");
        Tensor res({shape[1], shape[0]});
        for (size_t r = 0; r < shape[0]; ++r) {
            for (size_t c = 0; c < shape[1]; ++c) {
                res.at2D(c, r) = at2D(r, c);
            }
        }
        return res;
    }

    // Matrix Multiplication (2D)
    static Tensor matmul(const Tensor& A, const Tensor& B) {
        if (A.shape.size() != 2 || B.shape.size() != 2) {
            throw std::invalid_argument("Matmul requires 2D tensors");
        }
        if (A.shape[1] != B.shape[0]) {
            throw std::invalid_argument("Dimension mismatch for matmul: A(" + 
                std::to_string(A.shape[0]) + "," + std::to_string(A.shape[1]) + ") x B(" +
                std::to_string(B.shape[0]) + "," + std::to_string(B.shape[1]) + ")");
        }
        size_t M = A.shape[0];
        size_t K = A.shape[1];
        size_t N = B.shape[1];
        Tensor C({M, N}, 0.0);
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < K; ++k) {
                double a_ik = A.at2D(i, k);
                for (size_t j = 0; j < N; ++j) {
                    C.at2D(i, j) += a_ik * B.at2D(k, j);
                }
            }
        }
        return C;
    }

    // Element-wise operations with Broadcasting (1D bias to 2D matrix)
    Tensor add_broadcast(const Tensor& bias) const {
        if (shape.size() != 2) throw std::invalid_argument("Broadcast add expects 2D parent tensor");
        // bias can be (1, N) or (N)
        size_t M = shape[0];
        size_t N = shape[1];
        if (bias.total_elements() != N) {
            throw std::invalid_argument("Bias size must match tensor columns for row-wise broadcast");
        }
        Tensor res({M, N});
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                res.at2D(i, j) = at2D(i, j) + bias.data[j];
            }
        }
        return res;
    }

    // Inner product / Dot product for 1D vectors
    static double inner_product(const Tensor& u, const Tensor& v) {
        if (u.total_elements() != v.total_elements()) {
            throw std::invalid_argument("Inner product requires equal dimension vectors");
        }
        double sum = 0.0;
        for (size_t i = 0; i < u.data.size(); ++i) {
            sum += u.data[i] * v.data[i];
        }
        return sum;
    }

    static SVDResult svd_2x2_or_jacobi(const Tensor& A_in, int max_iter = 100) {
        if (A_in.shape.size() != 2) throw std::invalid_argument("SVD requires 2D matrix");
        size_t m = A_in.shape[0];
        size_t n = A_in.shape[1];

        Tensor V({n, n}, 0.0);
        for (size_t i = 0; i < n; ++i) V.at2D(i, i) = 1.0;

        Tensor B = A_in;

        for (int iter = 0; iter < max_iter; ++iter) {
            double max_off = 0.0;
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = i + 1; j < n; ++j) {
                    double alpha = 0.0, beta = 0.0, gamma = 0.0;
                    for (size_t k = 0; k < m; ++k) {
                        alpha += B.at2D(k, i) * B.at2D(k, i);
                        beta  += B.at2D(k, j) * B.at2D(k, j);
                        gamma += B.at2D(k, i) * B.at2D(k, j);
                    }
                    max_off = std::max(max_off, std::abs(gamma));
                    if (std::abs(gamma) < 1e-12) continue;

                    double zeta = (beta - alpha) / (2.0 * gamma);
                    double t = (zeta >= 0.0 ? 1.0 : -1.0) / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;

                    for (size_t k = 0; k < m; ++k) {
                        double bi = B.at2D(k, i);
                        double bj = B.at2D(k, j);
                        B.at2D(k, i) = c * bi - s * bj;
                        B.at2D(k, j) = s * bi + c * bj;
                    }

                    for (size_t k = 0; k < n; ++k) {
                        double vi = V.at2D(k, i);
                        double vj = V.at2D(k, j);
                        V.at2D(k, i) = c * vi - s * vj;
                        V.at2D(k, j) = s * vi + c * vj;
                    }
                }
            }
            if (max_off < 1e-9) break;
        }

        SVDResult res;
        res.S.resize(n, 0.0);
        res.U.resize(m, std::vector<double>(n, 0.0));
        res.V.resize(n, std::vector<double>(n, 0.0));

        for (size_t j = 0; j < n; ++j) {
            double norm = 0.0;
            for (size_t k = 0; k < m; ++k) norm += B.at2D(k, j) * B.at2D(k, j);
            norm = std::sqrt(norm);
            res.S[j] = norm;
            if (norm > 1e-12) {
                for (size_t k = 0; k < m; ++k) res.U[k][j] = B.at2D(k, j) / norm;
            }
            for (size_t k = 0; k < n; ++k) res.V[k][j] = V.at2D(k, j);
        }

        return res;
    }

    void print(const std::string& name = "") const {
        if (!name.empty()) std::cout << "Tensor [" << name << "] shape: (";
        else std::cout << "Tensor shape: (";
        for (size_t i = 0; i < shape.size(); ++i) {
            std::cout << shape[i] << (i + 1 < shape.size() ? ", " : "");
        }
        std::cout << ")\n";

        if (shape.size() == 1) {
            std::cout << "  [ ";
            for (size_t i = 0; i < shape[0]; ++i) {
                std::cout << std::fixed << std::setprecision(4) << data[i] << " ";
            }
            std::cout << "]\n";
        } else if (shape.size() == 2) {
            for (size_t r = 0; r < shape[0]; ++r) {
                std::cout << "  [ ";
                for (size_t c = 0; c < shape[1]; ++c) {
                    std::cout << std::fixed << std::setprecision(4) << at2D(r, c) << " ";
                }
                std::cout << "]\n";
            }
        }
    }
};

} // namespace dl

#endif // TENSOR_HPP
