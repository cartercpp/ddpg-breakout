//
// Created by cartercpp on 12/30/26.
//

#include "ddpg.hpp"
#include <deque>
#include <stdexcept>
#include <utility>
#include <cmath>
#include <algorithm>
#include <random>
#include <cstddef>
#include "convolutional_neural_network.hpp"
#include "neural_network.hpp"
#include "feature_map.hpp"
#include "experience.hpp"

namespace
{
    neural_network createNetwork(const std::vector<std::size_t>& sizes, float learningRate,
                                 const std::vector<ACTIVATION_FUNCTION>& activations)
    {
        if (sizes.size() < 3 || std::ranges::find(sizes, 0u) != sizes.end() ||
            !(learningRate > 0.0f && learningRate < 1.0f))
            throw std::invalid_argument("Invalid layer sizes or learning rate");
        if (activations.empty())
            return neural_network{sizes, learningRate};
        return neural_network{sizes, activations, learningRate};
    }
}

ddpg::ddpg(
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
    std::vector<convolutional_layer> convLayers,
    std::vector<std::optional<max_pooling_layer>> poolLayers,
    const std::vector<ACTIVATION_FUNCTION>& actorActivations,
    const std::vector<ACTIVATION_FUNCTION>& criticActivations
)
    : m_onlineActor{std::move(convLayers), std::move(poolLayers),
                    createNetwork(actorLayerSizes, actorLearningRate, actorActivations)},
      m_targetActor{m_onlineActor},
      m_onlineCritic{createNetwork(criticLayerSizes, criticLearningRate, criticActivations)},
      m_targetCritic{m_onlineCritic},
      m_rng{std::random_device{}()},
      m_gamma{gamma}, m_tau{tau},
      m_inputChannels{inputChannels}, m_rows{rows}, m_columns{columns},
      m_bufferCapacity{bufferCapacity}, m_batchSize{batchSize}
{
    if (!inputChannels || !rows || !columns || !bufferCapacity || !batchSize)
        throw std::invalid_argument("Empty state, replay buffer or batch");
    if (criticLayerSizes.front() != inputChannels * rows * columns + actorLayerSizes.back()
        || criticLayerSizes.back() != 1)
        throw std::invalid_argument("Critic must map state plus action to one Q value");
    if (!(noiseStdDev > 0.0f) || !std::isfinite(noiseStdDev))
        throw std::invalid_argument("Noise standard deviation must be positive");
    m_dist = std::normal_distribution<float>{0.0f, noiseStdDev};
}

std::vector<float> ddpg::forward(const feature_map& state, bool explore)
{
    std::vector<float> actions{m_onlineActor.forward(state)};

    if (explore)
        for (std::size_t i = 0; i < actions.size(); ++i)
        {
            actions[i] += m_dist(m_rng);
            actions[i] = std::clamp(actions[i], -1.0f, 1.0f);
        }

    return actions;
}

void ddpg::store_experience(const experience& ex)
{
    if (m_experiences.size() == m_bufferCapacity)
        m_experiences.pop_front();

    m_experiences.push_back(ex);
}

void ddpg::train()
{
    if (m_experiences.size() != m_bufferCapacity)
        return;

    
    std::uniform_int_distribution<std::size_t> experienceIndexDist(0, m_bufferCapacity - 1);
    std::vector<std::size_t> experienceIndices(m_batchSize, 0);

    for (std::size_t i = 0; i < m_batchSize; ++i)
        experienceIndices[i] = experienceIndexDist(m_rng);

    // train the online critic:
    for (std::size_t i = 0; i < m_batchSize; ++i)
    {
        const experience& ex{m_experiences[experienceIndices[i]]};

        float discountedReturn = ex.m_reward;
        if (!ex.m_terminal)
        {
            const std::vector<float> nextStateTargetActions = m_targetActor.forward(feature_map{
                .m_data = ex.m_nextState,
                .m_inputChannels = m_inputChannels,
                .m_rows = m_rows,
                .m_columns = m_columns
            });

            std::vector<float> criticInput;
            criticInput.reserve(ex.m_nextState.size() + nextStateTargetActions.size());
            criticInput.insert(criticInput.end(), ex.m_nextState.begin(), ex.m_nextState.end());
            criticInput.insert(criticInput.end(), nextStateTargetActions.begin(), nextStateTargetActions.end());

            discountedReturn += m_gamma * m_targetCritic.forward(criticInput).back()[0];
        }

        std::vector<float> criticInput;
        criticInput.reserve(ex.m_state.size() + ex.m_actionTaken.size());
        criticInput.insert(criticInput.end(), ex.m_state.begin(), ex.m_state.end());
        criticInput.insert(criticInput.end(), ex.m_actionTaken.begin(), ex.m_actionTaken.end());

        const auto criticActivations = m_onlineCritic.forward(criticInput);
        std::vector<float> criticGradient{criticActivations.back()};
        criticGradient[0] -= discountedReturn; // predictedDiscountedReturn - discountedReturn

        m_onlineCritic.accumulate_gradients(criticActivations, criticGradient);
    }
    m_onlineCritic.scale_gradients(1.0f / static_cast<float>(m_batchSize));
    m_onlineCritic.update_weights_and_biases();
    m_targetCritic.soft_update(m_onlineCritic, m_tau);

    // train the online actor:
    for (std::size_t i = 0; i < m_batchSize; ++i)
    {
        const experience& ex{m_experiences[experienceIndices[i]]};

        const std::vector<float> actions = m_onlineActor.forward(feature_map{
            .m_data = ex.m_state,
            .m_inputChannels = m_inputChannels,
            .m_rows = m_rows,
            .m_columns = m_columns
        });

        std::vector<float> criticInput;
        criticInput.reserve(ex.m_state.size() + actions.size());
        criticInput.insert(criticInput.end(), ex.m_state.begin(), ex.m_state.end());
        criticInput.insert(criticInput.end(), actions.begin(), actions.end());

        const std::vector<std::vector<float>> criticActivations{m_onlineCritic.forward(criticInput)};
        m_onlineActor.backward(m_onlineCritic.action_gradient(criticActivations, actions.size()));
    }
    m_onlineActor.scale_gradients(1.0f / static_cast<float>(m_batchSize));
    m_onlineActor.update_weights_and_biases();
    m_targetActor.soft_update(m_onlineActor, m_tau);
}