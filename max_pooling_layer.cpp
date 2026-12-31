//
// Created by cartercpp on 12/30/26.
//

#include "max_pooling_layer.hpp"
#include <mdspan>
#include <stdexcept>
#include <utility>
#include <limits>
#include <cstddef>
#include "feature_map.hpp"

feature_map max_pooling_layer::forward(const feature_map& input)
{
    if (input.m_inputChannels != m_inputChannels || input.m_rows + 2 * m_padding < m_poolSize
        || input.m_columns + 2 * m_padding < m_poolSize)
        throw std::invalid_argument("Invalid input dimensions");

    m_maxIndices.clear();
    m_cachedInput = input;
    m_cachedOutputRows = (input.m_rows + 2 * m_padding - m_poolSize) / m_stride + 1;
    m_cachedOutputColumns = (input.m_columns + 2 * m_padding - m_poolSize) / m_stride + 1;

    std::vector<float> output;
    output.reserve(m_inputChannels * m_cachedOutputRows * m_cachedOutputColumns);

    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
        for (std::size_t outputRow = 0; outputRow < m_cachedOutputRows; ++outputRow)
            for (std::size_t outputColumn = 0; outputColumn < m_cachedOutputColumns; ++outputColumn)
            {
                float maxValue = std::numeric_limits<float>::lowest();
                std::size_t maxIndex = 0;

                for (std::size_t i = 0; i < m_poolSize * m_poolSize; ++i)
                {
                    const std::ptrdiff_t inputRow = static_cast<std::ptrdiff_t>(outputRow * m_stride)
                                                    - static_cast<std::ptrdiff_t>(m_padding)
                                                    + static_cast<std::ptrdiff_t>(i / m_poolSize);

                    const std::ptrdiff_t inputColumn = static_cast<std::ptrdiff_t>(outputColumn * m_stride)
                                                        - static_cast<std::ptrdiff_t>(m_padding)
                                                        + static_cast<std::ptrdiff_t>(i % m_poolSize);

                    if ((inputRow < 0) || (inputRow >= input.m_rows) || (inputColumn < 0)
                        || (inputColumn >= input.m_columns))
                        continue;

                    const float value = std::mdspan(
                        input.m_data.data(),
                        m_inputChannels,
                        input.m_rows,
                        input.m_columns
                    )[inputChannel, inputRow, inputColumn];

                    if (value > maxValue)
                    {
                        maxValue = value;
                        maxIndex = inputChannel * input.m_rows * input.m_columns
                                    + inputRow * input.m_columns
                                    + inputColumn;
                    }
                }

                output.push_back(maxValue);
                m_maxIndices.push_back(maxIndex);
            }

    return feature_map{
                .m_data = std::move(output),
                .m_inputChannels = m_inputChannels,
                .m_rows = m_cachedOutputRows,
                .m_columns = m_cachedOutputColumns
            };
}

feature_map max_pooling_layer::backward(const feature_map& outputGradient)
{
    std::vector<float> inputGradient(m_inputChannels * m_cachedInput.m_rows * m_cachedInput.m_columns, 0.0f);
    for (std::size_t i = 0; i < m_maxIndices.size(); ++i)
        inputGradient[m_maxIndices[i]] += outputGradient.m_data[i];

    return feature_map{
        .m_data = std::move(inputGradient),
        .m_inputChannels = m_inputChannels,
        .m_rows = m_cachedInput.m_rows,
        .m_columns = m_cachedInput.m_columns
    };
}

max_pooling_layer::max_pooling_layer(
    std::size_t inputChannels,
    std::size_t poolSize,
    std::size_t padding,
    std::size_t stride
)
    : m_cachedInput{}, m_inputChannels{inputChannels}, m_padding{padding},
      m_stride{stride}, m_poolSize{poolSize}, m_cachedOutputRows{0}, m_cachedOutputColumns{0}
{
    if (!inputChannels || !poolSize || !stride || padding >= poolSize)
        throw std::invalid_argument("Invalid pooling dimensions");
}