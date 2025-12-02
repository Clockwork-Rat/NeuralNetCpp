#ifndef NETWORK_HH
#define NETWORK_HH

#include <cstddef>
#include "matrix.hpp"

class Network {
public:
    std::size_t input_size;
    std::size_t hidden_size;
    std::size_t output_size;

    Matrix hidden_x_input;
    std::vector<double> hidden;
    Matrix output_x_hidden;
    std::vector<double> output;

    std::vector<double> pre_hidden;
    std::vector<double> active_hidden;
    std::vector<double> pre_output;
    std::vector<double> y_hat;

    //Gradients
    Matrix d_hidden_x_input;
    std::vector<double> d_hidden;
    Matrix d_output_x_hidden;
    std::vector<double> d_output;

    void init_params();
    const std::vector<double>& forward(const std::vector<double>& x);
    double compute_loss(const std::vector<double>& y_true);
    void backward(const std::vector<double>& x, const std::vector<double>& y_true);
    void update_params(double learning_rate);
    void train(const std::vector<std::vector<double>>& x,
               const std::vector<std::vector<double>>& y,
               std::size_t epochs,
               double learning_rate);

    Network(std::size_t _input, std::size_t _hidden, std::size_t _output);
          

};

#endif