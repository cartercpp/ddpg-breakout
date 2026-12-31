//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "feature_map.hpp"

class max_pooling_layer
{
public:

    // CONSTRUCTORS

    explicit max_pooling_layer(
        std::size_t inputChannels,
        std::size_t poolSize,
        std::size_t padding,
        std::size_t stride
    );

    // METHODS

    feature_map forward(const feature_map& input);
    //pre(input.m_inputChannels == m_inputChannels);

    feature_map backward(const feature_map& outputGradient);
    //pre(outputGradient.m_inputChannels == m_inputChannels)
    //pre(outputGradient.m_rows == m_cachedOutputRows)
    //pre(outputGradient.m_columns == m_cachedOutputColumns)
    //post(output : output.m_inputChannels == m_inputChannels)
    //post(output : output.m_rows == m_cachedInput.m_rows)
    //post(output : output.m_columns == m_cachedInput.m_columns);

private:

    feature_map m_cachedInput;
    std::vector<std::size_t> m_maxIndices;
    std::size_t m_inputChannels,
                m_padding,
                m_stride,
                m_poolSize,
                m_cachedOutputRows,
                m_cachedOutputColumns;
};