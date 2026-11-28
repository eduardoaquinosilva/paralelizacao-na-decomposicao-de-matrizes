#ifndef LINEAR_ALGEBRA_HPP
#define LINEAR_ALGEBRA_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using Vector = std::vector<double>;

// Matriz quadrada densa armazenada de forma contigua em memoria (row-major)
class Matrix {
private:
    int n_;
    std::vector<double> data_;

public:
    explicit Matrix(int n = 0)
        : n_(n), data_(n >= 0 ? static_cast<size_t>(n) * static_cast<size_t>(n) : 0, 0.0) {
        if (n < 0) {
            throw std::invalid_argument("A dimensao da matriz nao pode ser negativa.");
        }
    }

    Matrix(int n, std::vector<double> values)
        : n_(n), data_(std::move(values)) {
        if (n < 0 || data_.size() != static_cast<size_t>(n) * static_cast<size_t>(n)) {
            throw std::invalid_argument("Dimensao incompativel com o numero de elementos fornecidos.");
        }
    }

    int size() const { return n_; }

    // Acesso por (linha, coluna) utilizando size_t para evitar overflow em matrizes grandes
    double& operator()(int row, int col) {
        assert(row >= 0 && row < n_ && col >= 0 && col < n_);
        return data_[static_cast<size_t>(row) * static_cast<size_t>(n_) + static_cast<size_t>(col)];
    }

    double operator()(int row, int col) const {
        assert(row >= 0 && row < n_ && col >= 0 && col < n_);
        return data_[static_cast<size_t>(row) * static_cast<size_t>(n_) + static_cast<size_t>(col)];
    }

    // Ponteiros diretos para o inicio de uma linha (otimizacao de cache e vetorizacao)
    double* rowPtr(int row) {
        assert(row >= 0 && row < n_);
        return data_.data() + static_cast<size_t>(row) * static_cast<size_t>(n_);
    }

    const double* rowPtr(int row) const {
        assert(row >= 0 && row < n_);
        return data_.data() + static_cast<size_t>(row) * static_cast<size_t>(n_);
    }

    // Ponteiro bruto para o buffer interno (necessario para comunicacao MPI)
    double* raw() { return data_.data(); }
    const double* raw() const { return data_.data(); }

    // Troca integral de duas linhas na matriz (usado no pivoteamento parcial)
    void swapRows(int rowA, int rowB) {
        if (rowA == rowB) {
            return;
        }
        double* ptrA = rowPtr(rowA);
        double* ptrB = rowPtr(rowB);
        std::swap_ranges(ptrA, ptrA + n_, ptrB);
    }
};

inline void printVector(const Vector& v, int maxElements = 10) {
    // Salva configuracao atual do fluxo antes de altera-lo
    auto oldFlags = std::cout.flags();
    auto oldPrecision = std::cout.precision();
    
    int limit = std::min(static_cast<int>(v.size()), maxElements);
    std::cout << "[ " << std::fixed << std::setprecision(4);
    for (int i = 0; i < limit; ++i) {
        std::cout << v[i];
        if (i < limit - 1) {
            std::cout << ", ";
        }
    }
    if (static_cast<int>(v.size()) > maxElements) {
        std::cout << ", ...";
    }
    std::cout << " ]";

    std::cout.flags(oldFlags);
    std::cout.precision(oldPrecision);
}

#endif // LINEAR_ALGEBRA_HPP
