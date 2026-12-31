//
// Created by cartercpp on 12/30/26.
//

#include "neural_network.hpp"
#include <vector>
#include <mdspan>
#include <utility>
#include <ranges>
#include <algorithm>
#include <random>
#include <cstddef>
#include <cmath>
#include <istream>
#include <ostream>
#include <iomanip>
#include <limits>
#include <exception>
#include <stdexcept>

namespace
{
    std::vector<ACTIVATION_FUNCTION> defaultActivations(std::size_t layerCount)
    {
        if (layerCount < 3)
            throw std::invalid_argument("Expected input, hidden and output layers");
        std::vector<ACTIVATION_FUNCTION> functions(layerCount - 1, ACTIVATION_FUNCTION::RELU);
        functions.back() = ACTIVATION_FUNCTION::LINEAR;
        return functions;
    }
}

float neural_network::Activate(float x, ACTIVATION_FUNCTION function) noexcept
{
    switch (function)
    {
        case ACTIVATION_FUNCTION::RELU: return x > 0.0f ? x : 0.0f;
        case ACTIVATION_FUNCTION::SIGMOID:
        {
            const float z = std::exp(-std::abs(x));
            return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
        }
        case ACTIVATION_FUNCTION::TANH: return std::tanh(x);
        case ACTIVATION_FUNCTION::LINEAR: return x;
    }
    std::terminate();
}

// The forward pass stores post-activation values, including the output layer.
float neural_network::ActivationDerivative(float output, ACTIVATION_FUNCTION function) noexcept
{
    switch (function)
    {
        case ACTIVATION_FUNCTION::RELU: return output > 0.0f ? 1.0f : 0.0f;
        case ACTIVATION_FUNCTION::SIGMOID: return output * (1.0f - output);
        case ACTIVATION_FUNCTION::TANH: return 1.0f - output * output;
        case ACTIVATION_FUNCTION::LINEAR: return 1.0f;
    }
    std::terminate();
}

std::vector<float> neural_network::OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg)
{
    std::vector<float> output(lArg.size() * rArg.size(), 0.0f);

    for (std::size_t i = 0; i < lArg.size(); ++i)
        for (std::size_t i2 = 0; i2 < rArg.size(); ++i2)
            std::mdspan(output.data(), lArg.size(), rArg.size())[i, i2] = lArg[i] * rArg[i2];

    return output;
}

std::vector<float> neural_network::MatrixMatrix(Matrix lArg, Matrix rArg)
{
    const std::size_t rows = lArg.extent(0),
                      columns = rArg.extent(1),
                      iterCount = lArg.extent(1);

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            for (std::size_t iter = 0; iter < iterCount; ++iter)
                std::mdspan(output.data(), rows, columns)[row, column] += lArg[row, iter] * rArg[iter, column];

    return output;
}

std::vector<float> neural_network::MatrixVector(Matrix mat, const std::vector<float>& vec)
{
    const std::size_t rows = mat.extent(0),
                      iterCount = vec.size();

    std::vector<float> output(rows, 0.0f);
    // Most board pixels are empty. Find occupied columns once per matrix.
    if (iterCount >= 1024 && rows >= 16)
    {
        std::vector<std::size_t> occupied;
        occupied.reserve(iterCount);
        for (std::size_t i = 0; i < iterCount; ++i)
            if (vec[i] != 0.0f)
                occupied.push_back(i);
        if (occupied.size() < iterCount / 2)
        {
            for (std::size_t row = 0; row < rows; ++row)
            {
                float sum = 0.0f;
                for (auto i : occupied)
                    sum += mat[row, i] * vec[i];
                output[row] = sum;
            }
            return output;
        }
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        float sum = 0.0f;
        for (std::size_t i = 0; i < iterCount; ++i)
            sum += mat[row, i] * vec[i];
        output[row] = sum;
    }
    return output;
}

std::vector<float> neural_network::VectorMatrix(const std::vector<float>& vec, Matrix mat)
{
    const std::size_t columns = mat.extent(1),
                      iterCount = vec.size();

    std::vector<float> output(columns, 0.0f);
    for (std::size_t iter = 0; iter < iterCount; ++iter)
        for (std::size_t column = 0; column < columns; ++column)
            output[column] += vec[iter] * mat[iter, column];

    return output;
}

std::vector<std::vector<float>> neural_network::forward(const std::vector<float>& input) const
{
    std::vector<std::vector<float>> activations;
    activations.reserve(m_layerSizes.size());
    activations.push_back(input);

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::vector<float> layerActivations = MatrixVector(
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]},
            activations[weightIndex]
        );

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
        {
            layerActivations[neuron] += m_biases[weightIndex][neuron];

            layerActivations[neuron] = Activate(layerActivations[neuron], m_activationFunctions[weightIndex]);
        }

        activations.emplace_back(std::move(layerActivations));
    }

    return activations;
}

std::vector<float> neural_network::backward(
    const std::vector<std::vector<float>>& activations,
    std::vector<float> gradient
)
{
    return backward_impl(activations, std::move(gradient), true);
}

void neural_network::accumulate_gradients(const std::vector<std::vector<float>>& activations,
                                           std::vector<float> gradient)
{
    backward_impl(activations, std::move(gradient), false);
}

std::vector<float> neural_network::backward_impl(
    const std::vector<std::vector<float>>& activations, std::vector<float> gradient,
    bool needInputGradient)
{
    for (std::size_t layer = m_weights.size(); layer-- > 0;)
    {
        const auto& input = activations[layer];
        for (std::size_t row = 0; row < gradient.size(); ++row)
        {
            gradient[row] *= ActivationDerivative(activations[layer + 1][row], m_activationFunctions[layer]);
            const float g = gradient[row];
            if (g == 0.0f)
                continue;

            m_biasGradients[layer][row] += g;
            // Accumulate directly, without allocating an outer-product matrix.
            float* dest = m_weightGradients[layer].data() + row * input.size();
            for (std::size_t col = 0; col < input.size(); ++col)
                dest[col] += g * input[col];
        }
        if (layer == 0 && !needInputGradient)
            return {};
        gradient = VectorMatrix(gradient,
            Matrix{m_weights[layer].data(), m_layerSizes[layer + 1], m_layerSizes[layer]});
    }
    return gradient;
}

std::vector<float> neural_network::action_gradient(
    const std::vector<std::vector<float>>& activations, std::size_t actionCount) const
{
    if (m_layerSizes.back() != 1 || actionCount > m_layerSizes.front())
        throw std::invalid_argument("Invalid critic dimensions");

    std::vector<float> gradient{-1.0f}; // derivative of -Q
    for (std::size_t layer = m_weights.size(); layer-- > 0;)
    {
        for (std::size_t i = 0; i < gradient.size(); ++i)
            gradient[i] *= ActivationDerivative(activations[layer + 1][i], m_activationFunctions[layer]);

        const std::size_t width = m_layerSizes[layer];
        if (layer == 0)
        {
            std::vector<float> result(actionCount, 0.0f);
            for (std::size_t row = 0; row < gradient.size(); ++row)
                for (std::size_t a = 0; a < actionCount; ++a)
                    result[a] += gradient[row] * m_weights[0][row * width + width - actionCount + a];
            return result;
        }
        gradient = VectorMatrix(gradient,
            Matrix{m_weights[layer].data(), m_layerSizes[layer + 1], width});
    }
    return {};
}

void neural_network::scale_gradients(float scale)
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
        std::ranges::for_each(m_biasGradients[weightIndex], [scale](float& gradientRef){gradientRef *= scale;});
    }
}

void neural_network::update_weights_and_biases()
{
    for (std::size_t i = 0; i < m_weights.size(); ++i)
    {
        m_weightAdam[i].update(m_weights[i], m_weightGradients[i], m_learningRate);
        m_biasAdam[i].update(m_biases[i], m_biasGradients[i], m_learningRate);
    }
}

neural_network::neural_network(
    const std::vector<std::size_t>& layerSizes,
    float learningRate
)
    : neural_network{layerSizes, defaultActivations(layerSizes.size()), learningRate}
{}

neural_network::neural_network(
    const std::vector<std::size_t>& layerSizes,
    const std::vector<ACTIVATION_FUNCTION>& activationFunctions,
    float learningRate
)
    : m_layerSizes{layerSizes},
      m_activationFunctions{activationFunctions},
      m_learningRate{learningRate}
{
    if (layerSizes.size() < 3 || std::ranges::find(layerSizes, 0u) != layerSizes.end())
        throw std::invalid_argument("Expected nonempty input, hidden and output layers");
    if (activationFunctions.size() != layerSizes.size() - 1)
        throw std::invalid_argument("Expected one activation per non-input layer");

    m_weights.reserve(layerSizes.size() - 1);
    m_weightGradients.reserve(layerSizes.size() - 1);
    m_biases.reserve(layerSizes.size() - 1);
    m_biasGradients.reserve(layerSizes.size() - 1);

    std::mt19937_64 rng{std::random_device{}()};

    for (std::size_t layer = 1; layer < m_layerSizes.size(); ++layer)
    {
        const std::size_t layerSize = m_layerSizes[layer],
                          prevLayerSize = m_layerSizes[layer - 1];

        const float limit = layer+1 == m_layerSizes.size() ? 0.003f : std::sqrt(6.0f / static_cast<float>(prevLayerSize));
        std::uniform_real_distribution<float> dist(-limit, limit);

        std::vector<float> layerWeights(layerSize * prevLayerSize, 0.0f);
        std::ranges::for_each(layerWeights, [&](float& weightRef){weightRef = dist(rng);});

        m_weights.emplace_back(std::move(layerWeights));
        m_weightGradients.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_biases.emplace_back(layerSize, 0.0f);
        m_biasGradients.emplace_back(layerSize, 0.0f);
        m_weightAdam.emplace_back(layerSize * prevLayerSize);
        m_biasAdam.emplace_back(layerSize);
    }
}

void neural_network::soft_update(const neural_network& online, float tau)
{
    for (std::size_t i = 0; i < m_weights.size(); ++i)
    {
        for (std::size_t j = 0; j < m_weights[i].size(); ++j)
            m_weights[i][j] = (1.0f - tau) * m_weights[i][j]
                            + tau * online.m_weights[i][j];

        for (std::size_t j = 0; j < m_biases[i].size(); ++j)
            m_biases[i][j] = (1.0f - tau) * m_biases[i][j]
                           + tau * online.m_biases[i][j];
    }
}
// Inference checkpoint for a dense network. Replay and Adam moments are excluded.
void neural_network::save_parameters(std::ostream& out) const
{
    out << "dense-v1 " << m_layerSizes.size() << '\n';
    for (auto size : m_layerSizes) out << size << ' ';
    for (auto function : m_activationFunctions) out << static_cast<int>(function) << ' ';
    out << '\n' << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (const auto* group : {&m_weights, &m_biases})
        for (const auto& layer : *group)
        {
            for (float value : layer) out << value << ' ';
            out << '\n';
        }
    if (!out) throw std::runtime_error("Could not write actor parameters");
}

void neural_network::load_parameters(std::istream& in)
{
    std::string version;
    std::size_t n;
    if (!(in >> version >> n) || version != "dense-v1" || n != m_layerSizes.size())
        throw std::runtime_error("Missing or invalid actor file");
    for (auto size : m_layerSizes)
        if (!(in >> n) || n != size) throw std::runtime_error("Wrong network shape");
    for (auto function : m_activationFunctions)
        if (!(in >> n) || n != static_cast<std::size_t>(function)) throw std::runtime_error("Wrong activation");
    auto weights = m_weights, biases = m_biases;
    for (auto* group : {&weights, &biases})
        for (auto& layer : *group)
            for (float& value : layer)
                if (!(in >> value) || !std::isfinite(value)) throw std::runtime_error("Invalid parameter");
    m_weights.swap(weights);
    m_biases.swap(biases);
}
