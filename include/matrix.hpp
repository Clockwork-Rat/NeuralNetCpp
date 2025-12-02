#ifndef MTRX_HH
#define MTRX_HH

#include <vector>
#include <cstdlib>

class Matrix {
public:
    std::size_t rows,cols;
    std::vector<double> data;

    Matrix(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c) {}

    double& operator()(std::size_t r, std::size_t c) {
        return data[r * cols + c];
    }

    const double& operator()(std::size_t r, std::size_t c) const {
        return data[r * cols + c];
    }
};

#endif