//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <deque>
#include <optional>
#include <vector>
#include <random>
#include <cstddef>
#include "convolutional_neural_network.hpp"
#include "neural_network.hpp"
#include "feature_map.hpp"
#include "experience.hpp"

class ddpg
{
public:

    // CONSTRUCTORS

    // actorLayerSizes describes the dense layers after any convolution and pooling.
    explicit ddpg(
        const std::vector<std::size_t>& actorLayerSizes,
        const std::vector<std::size_t>& criticLayerSizes,
        float actorLearningRate,
        float criticLearningRate,
        std::size_t inputChannels,
        std::size_t rows,
        std::size_t columns,
        std::size_t bufferCapacity,
        std::size_t batchSize,
        float gamma,
        float tau,
        float noiseStdDev,
        std::vector<convolutional_layer> convLayers = {},
        std::vector<std::optional<max_pooling_layer>> poolLayers = {},
        const std::vector<ACTIVATION_FUNCTION>& actorActivations = {},
        const std::vector<ACTIVATION_FUNCTION>& criticActivations = {}
    );

    // METHODS

    std::vector<float> forward(const feature_map& state, bool explore);
    //pre(state.m_inputChannels == m_inputChannels)
    //pre(state.m_rows == m_rows)
    //pre(state.m_columns == m_columns);

    void store_experience(const experience& ex);
    void train();
    const neural_network& actor_predictor() const { return m_onlineActor.predictor(); }

private:

    convolutional_neural_network m_onlineActor,
                                 m_targetActor;
    neural_network m_onlineCritic,
                   m_targetCritic;
    std::deque<experience> m_experiences;
    std::mt19937_64 m_rng;
    std::normal_distribution<float> m_dist;
    float m_gamma,
          m_tau;
    std::size_t m_inputChannels,
                m_rows,
                m_columns,
                m_bufferCapacity,
                m_batchSize;
};