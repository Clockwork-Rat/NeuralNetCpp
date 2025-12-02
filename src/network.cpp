#include "network.hpp"
#include "util.hpp"
#include <iostream>

void Network::init_params() {
    for (std::size_t i = 0; i < hidden_size; ++i) {
        hidden[i] = 0.0;
        for (std::size_t j = 0; j < input_size; ++j) {
            hidden_x_input(i, j) = rand_uniform(-0.1, 0.1);
        }
    }

    for (std::size_t i = 0; i < output_size; ++i) {
        output[i] = 0.0;
        for (int j = 0; j < hidden_size; ++j) {
            output_x_hidden(i, j) = rand_uniform(-0.1, 0.1);
        }
    }
}

Network::Network(std::size_t _input, std::size_t _hidden, std::size_t _output) 
:   input_size(_input),
        hidden_size(_hidden),
        output_size(_output),
        hidden_x_input(_hidden, _input),
        hidden(_hidden),
        output_x_hidden(_output, _hidden),
        output(_output),
        pre_hidden(_hidden),
        active_hidden(_hidden),
        pre_output(_output),
        y_hat(_output),
        d_hidden_x_input(_hidden, _input),
        d_hidden(_hidden),
        d_output_x_hidden(_output, _hidden),
        d_output(_output) {
        init_params();
}

const std::vector<double>& Network::forward(const std::vector<double>& x) {
    for (std::size_t i = 0; i < hidden_size; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < input_size; ++j) {
            sum += hidden_x_input(i, j) * x[j];
        }
        pre_hidden[i] = sum + hidden[i];
        active_hidden[i] = sigmoid(pre_hidden[i]);
    }

    for (std::size_t i = 0; i < output_size; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < hidden_size; ++j) {
            sum += output_x_hidden(i, j) * x[j];
        }
        pre_output[i] =  sum + output[i];
        y_hat[i] = sigmoid(pre_output[i]);
    }

    return y_hat;
}

double Network::compute_loss(const std::vector<double>& y_true) {
    double loss = 0.0;
    for (std::size_t i = 0; i < output_size; ++i) {
        double diff = y_hat[i] - y_hat[true];
        loss += diff * diff;
    }
    loss /= output_size;
    return loss;
}

void Network::backward(const std::vector<double>& x, const std::vector<double>& y_true) {
    std::vector<double> delta2(output_size);
    for (std::size_t i = 0; i < output_size; ++i) {
        double dL_dy = 2.0 * (y_hat[i]) / output_size;
        double dy_dz = d_sigmoid(y_hat[i]);
        delta2[i] = dL_dy * dy_dz;
    }

    for (std::size_t i = 0; i < output_size; ++i) {
        d_output[i] = delta2[i];
        for (std::size_t j = 0; j < hidden_size; ++j) {
            d_output_x_hidden(i, j) = delta2[i] * active_hidden[j];
        }
    }

    std::vector<double> delta1(hidden_size, 0.0);
    for (std::size_t i = 0; i < hidden_size; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < output_size; ++j) {
            sum += output_x_hidden(j, i) * delta2[j];
        }
        double da_dz = d_sigmoid(active_hidden[i]);
        delta1[i] = sum * da_dz;
    }

    for (std::size_t j = 0; j < hidden_size; ++j) {
        d_hidden[j] = delta1[j];
        for (std::size_t k = 0; k < input_size; ++k) {
            d_hidden_x_input(j, k) = delta1[j] * x[k];
        }
    }
}

void Network::update_params(double learning_rate) {
    for (std::size_t i = 0; i < hidden_size; ++i) {
        hidden[i] -= learning_rate * d_hidden[i];
        for (std::size_t j = 0; j < input_size; ++j) {
            hidden_x_input(i, j) -= learning_rate * d_hidden_x_input(i, j);
        }
    }

    for (std::size_t i = 0; i < output_size; ++i) {
        output[i] -= learning_rate * d_output[i];
        for (std::size_t j = 0; j < hidden_size; ++j) {
            output_x_hidden(i, j) -= learning_rate * d_output_x_hidden(i, j);
        }
    }
}

void Network::train(const std::vector<std::vector<double>>& X,
               const std::vector<std::vector<double>>& Y,
               std::size_t epochs,
               double learning_rate)
    {
        std::size_t N = X.size();

        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            double total_loss = 0.0;

            for (std::size_t n = 0; n < N; ++n) {
                const std::vector<double>& x = X[n];
                const std::vector<double>& y_true = Y[n];

                const std::vector<double>& y_pred = forward(x);

                double loss = compute_loss(y_true);
                total_loss += loss;

                backward(x, y_true);

                update_params(learning_rate);
            }

            double avg_loss = total_loss / N;

            std::cout << "Epoch " << epoch << ": loss = " << avg_loss << std::endl;
        }
}
