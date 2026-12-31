//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <vector>
#include "adam.hpp"
#include <cstddef>
#include "feature_map.hpp"

class convolutional_layer
{
public:

    // CONSTRUCTORS

    explicit convolutional_layer(
        std::size_t inputChannels,
        std::size_t filters,
        std::size_t filterSize,
        std::size_t padding,
        std::size_t stride,
        float learningRate
    );

    // METHODS

    feature_map forward(const feature_map& input);
    //pre(input.m_inputChannels == m_inputChannels)
    //post(output : output.m_inputChannels == m_filters);

    feature_map backward(const feature_map& outputGradient);
    //pre(outputGradient.m_inputChannels == m_filters)
    //pre(outputGradient.m_rows == m_cachedOutput.m_rows)
    //pre(outputGradient.m_columns == m_cachedOutput.m_columns)
    //post(output : output.m_inputChannels == m_inputChannels)
    //post(output : output.m_rows == m_cachedInput.m_rows)
    //post(output : output.m_columns == m_cachedInput.m_columns);

    void scale_gradients(float scale);
    void update_weights_and_biases();
    void soft_update(const convolutional_layer& online, float tau);

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;

    std::vector<float> m_weights,
                       m_weightGradients,
                       m_biases,
                       m_biasGradients;
    adam_state m_weightAdam, m_biasAdam;
    feature_map m_cachedInput,
                m_cachedOutput;
    float m_learningRate;
    std::size_t m_filters,
                m_filterSize,
                m_inputChannels,
                m_padding,
                m_stride;
};