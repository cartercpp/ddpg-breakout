//
// Created by cartercpp on 12/30/26.
//

#include "convolutional_layer.hpp"
#include <vector>
#include <mdspan>
#include <stdexcept>
#include <utility>
#include <cmath>
#include <random>
#include <ranges>
#include <algorithm>
#include <cstddef>
#include "feature_map.hpp"

float convolutional_layer::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float convolutional_layer::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

feature_map convolutional_layer::forward(const feature_map& input)
{
    if (input.m_inputChannels != m_inputChannels || input.m_rows + 2 * m_padding < m_filterSize
        || input.m_columns + 2 * m_padding < m_filterSize)
        throw std::invalid_argument("Invalid input dimensions");

    m_cachedInput = input;
    const std::size_t inputRows = input.m_rows,
                      inputColumns = input.m_columns,
                      outputRows = (inputRows + 2 * m_padding - m_filterSize) / m_stride + 1,
                      outputColumns = (inputColumns + 2 * m_padding - m_filterSize) / m_stride + 1;

    // Stride one: one contiguous scan per kernel tap. Keep the same
    // accumulation order for each pixel as in the general implementation.
    if (m_stride == 1 && m_filterSize == 3 && m_padding == 1)
    {
        const auto area = inputRows * inputColumns;
        m_cachedOutput.m_data.resize(m_filters * area);
        m_cachedOutput.m_inputChannels = m_filters;
        m_cachedOutput.m_rows = inputRows;
        m_cachedOutput.m_columns = inputColumns;
        for (std::size_t filter = 0; filter < m_filters; ++filter)
        {
            float* out = m_cachedOutput.m_data.data() + filter * area;
            std::fill_n(out, area, m_biases[filter]);
            for (std::size_t ky = 0; ky < 3; ++ky)
                for (std::size_t kx = 0; kx < 3; ++kx)
                    for (std::size_t c = 0; c < m_inputChannels; ++c)
                    {
                        const float w = m_weights[(filter * m_inputChannels + c) * 9 + ky * 3 + kx];
                        const auto width = inputColumns - (kx != 1);
                        const auto height = inputRows - (ky != 1);
                        for (std::size_t y = 0; y < height; ++y)
                        {
                            const float* src = input.m_data.data() + c * area
                                + (y + (ky == 2)) * inputColumns + (kx == 2);
                            float* dst = out + (y + (ky == 0)) * inputColumns + (kx == 0);
                            for (std::size_t x = 0; x < width; ++x)
                                dst[x] += src[x] * w;
                        }
                    }
            for (std::size_t i = 0; i < area; ++i)
                out[i] = Relu(out[i]);
        }
        return m_cachedOutput;
    }

    std::vector<float> output;
    output.reserve(m_filters * outputRows * outputColumns);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t outputRow = 0; outputRow < outputRows; ++outputRow)
            for (std::size_t outputColumn = 0; outputColumn < outputColumns; ++outputColumn)
            {
                float preactivation = m_biases[filter];

                for (std::size_t i = 0; i < m_filterSize * m_filterSize; ++i)
                {
                    const std::ptrdiff_t inputRow = static_cast<std::ptrdiff_t>(outputRow * m_stride)
                                                    - static_cast<std::ptrdiff_t>(m_padding)
                                                    + static_cast<std::ptrdiff_t>(i / m_filterSize);

                    const std::ptrdiff_t inputColumn = static_cast<std::ptrdiff_t>(outputColumn * m_stride)
                                                       - static_cast<std::ptrdiff_t>(m_padding)
                                                       + static_cast<std::ptrdiff_t>(i % m_filterSize);

                    if ((inputRow < 0) || (inputRow >= inputRows) || (inputColumn < 0) || (inputColumn >= inputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(
                            input.m_data.data(),
                            m_inputChannels,
                            inputRows,
                            inputColumns
                        )[inputChannel, inputRow, inputColumn];

                        const float weight = std::mdspan(
                            m_weights.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, i / m_filterSize, i % m_filterSize];

                        preactivation += pixel * weight;
                    }
                }

                output.emplace_back(Relu(preactivation));
            }

    m_cachedOutput = feature_map{
        .m_data = std::move(output),
        .m_inputChannels = m_filters,
        .m_rows = outputRows,
        .m_columns = outputColumns
    };

    return m_cachedOutput;
}

feature_map convolutional_layer::backward(const feature_map& outputGradient)
{
    const std::size_t inputRows = m_cachedInput.m_rows,
                      inputColumns = m_cachedInput.m_columns,
                      outputRows = outputGradient.m_rows,
                      outputColumns = outputGradient.m_columns;

    std::vector<float> inputGradients(m_inputChannels * inputRows * inputColumns, 0.0f);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t outputRow = 0; outputRow < outputRows; ++outputRow)
            for (std::size_t outputColumn = 0; outputColumn < outputColumns; ++outputColumn)
            {
                const float activation = std::mdspan(
                    m_cachedOutput.m_data.data(),
                    m_filters,
                    outputRows,
                    outputColumns
                )[filter, outputRow, outputColumn];

                const float preactivationGradient = std::mdspan(
                    outputGradient.m_data.data(),
                    m_filters,
                    outputRows,
                    outputColumns
                )[filter, outputRow, outputColumn] * ReluDerivative(activation);

                if (preactivationGradient == 0.0f)
                    continue;
                m_biasGradients[filter] += preactivationGradient;

                for (std::size_t i = 0; i < m_filterSize * m_filterSize; ++i)
                {
                    const std::ptrdiff_t inputRow = static_cast<std::ptrdiff_t>(outputRow * m_stride)
                                                    - static_cast<std::ptrdiff_t>(m_padding)
                                                    + static_cast<std::ptrdiff_t>(i / m_filterSize);

                    const std::ptrdiff_t inputColumn = static_cast<std::ptrdiff_t>(outputColumn * m_stride)
                                                       - static_cast<std::ptrdiff_t>(m_padding)
                                                       + static_cast<std::ptrdiff_t>(i % m_filterSize);

                    if ((inputRow < 0) || (inputRow >= inputRows) || (inputColumn < 0) || (inputColumn >= inputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(
                            m_cachedInput.m_data.data(),
                            m_inputChannels,
                            inputRows,
                            inputColumns
                        )[inputChannel, inputRow, inputColumn];

                        const float weight = std::mdspan(
                            m_weights.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, i / m_filterSize, i % m_filterSize];

                        std::mdspan(
                            m_weightGradients.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, i / m_filterSize, i % m_filterSize] += preactivationGradient * pixel;

                        std::mdspan(
                            inputGradients.data(),
                            m_inputChannels,
                            inputRows,
                            inputColumns
                        )[inputChannel, inputRow, inputColumn] += preactivationGradient * weight;
                    }
                }
            }

    return feature_map{
                .m_data = std::move(inputGradients),
                .m_inputChannels = m_inputChannels,
                .m_rows = inputRows,
                .m_columns = inputColumns
            };
}

void convolutional_layer::scale_gradients(float scale)
{
    std::ranges::for_each(m_weightGradients, [scale](float& gradientRef){gradientRef *= scale;});
    std::ranges::for_each(m_biasGradients, [scale](float& gradientRef){gradientRef *= scale;});
}

void convolutional_layer::update_weights_and_biases()
{
    m_weightAdam.update(m_weights, m_weightGradients, m_learningRate);
    m_biasAdam.update(m_biases, m_biasGradients, m_learningRate);
}

convolutional_layer::convolutional_layer(
    std::size_t inputChannels,
    std::size_t filters,
    std::size_t filterSize,
    std::size_t padding,
    std::size_t stride,
    float learningRate
)
    : m_weights(filters * inputChannels * filterSize * filterSize),
      m_weightGradients(m_weights.size(), 0.0f),
      m_biases(filters, 0.0f), m_biasGradients(filters, 0.0f),
      m_weightAdam(m_weights.size()), m_biasAdam(filters),
      m_cachedInput{}, m_cachedOutput{}, m_learningRate{learningRate},
      m_filters{filters}, m_filterSize{filterSize}, m_inputChannels{inputChannels},
      m_padding{padding}, m_stride{stride}
{
    if (!inputChannels || !filters || !filterSize || !stride || !(learningRate > 0.0f))
        throw std::invalid_argument("Invalid convolution dimensions or learning rate");

    std::mt19937_64 rng{std::random_device{}()};
    const float limit = std::sqrt(6.0f / static_cast<float>(inputChannels * filterSize * filterSize));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (float& weight : m_weights)
        weight = dist(rng);
}

void convolutional_layer::soft_update(const convolutional_layer& online, float tau)
{
    for (std::size_t i = 0; i < m_weights.size(); ++i)
        m_weights[i] = (1.0f - tau) * m_weights[i] + tau * online.m_weights[i];

    for (std::size_t i = 0; i < m_biases.size(); ++i)
        m_biases[i] = (1.0f - tau) * m_biases[i] + tau * online.m_biases[i];
}