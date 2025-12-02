#include "util.hpp"
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <ctime>

boost::mt19937 rng{ static_cast<unsigned int>(std::time(nullptr)) };

double rand_uniform(double min, double max){
    boost::random::uniform_real_distribution dist(min, max);
    return dist(rng);
}

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double d_sigmoid(double y) {
    return y * (1.0 - y);
}