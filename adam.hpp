//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

class adam_state
{
public:
    explicit adam_state(std::size_t size)
        : m_firstMoment(size, 0.0f), m_secondMoment(size, 0.0f)
    {}

    void update(std::vector<float>& parameters, std::vector<float>& gradients, float learningRate)
    {
        constexpr float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f;
        m_beta1Power *= beta1;
        m_beta2Power *= beta2;

        for (std::size_t i = 0; i < parameters.size(); ++i)
        {
            const float gradient = gradients[i];
            m_firstMoment[i] = beta1 * m_firstMoment[i] + (1.0f - beta1) * gradient;
            m_secondMoment[i] = beta2 * m_secondMoment[i] + (1.0f - beta2) * gradient * gradient;

            const float correctedFirst = m_firstMoment[i] / (1.0f - m_beta1Power);
            const float correctedSecond = m_secondMoment[i] / (1.0f - m_beta2Power);
            parameters[i] -= learningRate * correctedFirst / (std::sqrt(correctedSecond) + epsilon);
            gradients[i] = 0.0f;
        }
    }

private:
    std::vector<float> m_firstMoment, m_secondMoment;
    float m_beta1Power = 1.0f, m_beta2Power = 1.0f;
};