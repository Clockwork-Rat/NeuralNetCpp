#include "network.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

std::vector<std::vector<double>> load_x_file(std::size_t word_size, std::string filename) {
    std::ifstream file(filename);
    std::vector<std::string> words;

    std::string line;
    while(std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;

        while(std::getline(ss, cell, ',')) {
            std::cout << cell << std::endl;
            words.push_back(cell);
        }
    }

    std::vector<std::vector<double>> encoded;

    for (std::size_t i = 0; i < words.size(); ++i) {
        std::vector<double> word(word_size, 0.0);

        for (std::size_t j = 0; j < word.size() and j < words[i].length(); ++j) {
            word[j] = words[i][j];
        }

        encoded.push_back(word);
    }

    return encoded;
}

std::vector<std::vector<double>> load_y_truth_file(std::size_t output_size, std::string filename) {
    std::ifstream file(filename);
    std::vector<std::string> outputs;

    std::string line;
    while(std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;

        while(std::getline(ss, cell, ',')) {
            std::cout << cell << std::endl;
            outputs.push_back(cell);
        }
    }

    std::vector<std::vector<double>> outputs_p;

    for(std::size_t i; i < outputs.size(); ++i) {
        std::istringstream iss(outputs[i]);
        std::vector<double> res;
        double value;
        while (iss >> value) {
            res.push_back(value);
        }
        outputs_p.push_back(res);
    }

    return outputs_p;
}

int print_predictions(std::vector<double>& d) {
    std::cout << "Germanic " << d[0] << std::endl;
    std::cout << "Latin " << d[1] << std::endl;
    std::cout << "French " << d[2] << std::endl;
    std::cout << "Other " << d[3] << std::endl;

    return 0;
}

int main(int argc, char **argv) {
    Network network(15, 30, 4);

    for(;;) {
        std::string command;
        std::cin >> command;

        if (command == "train") {

            std::string x_filename;
            std::string y_truth_filename;

            std::cout << "Enter x filename: " << std::endl;
            std::cin >> x_filename;
            std::cout << "Enter y_truth filename: " << std::endl;
            std::cin >> y_truth_filename;

            std::vector<std::vector<double>> X = load_x_file(15, x_filename);
            std::vector<std::vector<double>> Y_truth = load_y_truth_file(4, y_truth_filename);

            network.train(X, Y_truth, 1000, 0.5);


        } else if (command == "predict") {
            std::string s;
            std::cout << "Enter the word you'd like a prediction for: " << std::endl;
            std::cin >> s;

            std::vector<double> s_db(15);
            for(std::size_t i = 0; i < s.length(); ++i) {
                s_db[i] = s[i];
            }

            std::vector<double> output = network.forward(s_db);

            print_predictions(output);
            
        } else if (command == "exit") {
            break;
        } else {
            std::cout << "Invalid Command: " << command << std::endl;
        }
    }

    return 0;
}