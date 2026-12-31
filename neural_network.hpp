//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <vector>
#include <iosfwd>
#include "adam.hpp"
#include <mdspan>
#include <cstddef>

enum class ACTIVATION_FUNCTION{RELU, SIGMOID, TANH, LINEAR};

class neural_network
{
public:

    // CONSTRUCTORS

    explicit neural_network(
        const std::vector<std::size_t>& layerSizes,
        const std::vector<ACTIVATION_FUNCTION>& activationFunctions,
        float learningRate
    );
        // One activation per non-input layer.

    // Default to ReLU hidden layers and a linear output.
    explicit neural_network(
        const std::vector<std::size_t>& layerSizes,
        float learningRate
    );
        //pre(layerSizes.size() >= 3)
        //pre((learningRate > 0.0f) && (learningRate < 1.0f));

    // METHODS

    std::vector<std::vector<float>> forward(const std::vector<float>& input) const;
        //pre(input.size() == m_layerSizes[0])
        //post(output : output.size() == m_layerSizes.size());

    std::vector<float> backward(
        const std::vector<std::vector<float>>& activations,
        std::vector<float> gradient
    );
        //pre(activations.size() == m_layerSizes.size())
        //pre(gradient.size() == m_layerSizes.back())
        //post(output : output.size() == m_layerSizes[0]);

    // Critic training needs only parameter gradients. Actor training needs
    // only the derivative with respect to the action suffix of the input.
    void accumulate_gradients(const std::vector<std::vector<float>>& activations,
                              std::vector<float> gradient);
    std::vector<float> action_gradient(const std::vector<std::vector<float>>& activations,
                                       std::size_t actionCount) const;

    void scale_gradients(float scale);
    void update_weights_and_biases();
    void save_parameters(std::ostream& out) const;
    void load_parameters(std::istream& in);
    void soft_update(const neural_network& online, float tau);

private:

    std::vector<float> backward_impl(const std::vector<std::vector<float>>& activations,
                                     std::vector<float> gradient, bool needInputGradient);
    static float Activate(float x, ACTIVATION_FUNCTION function) noexcept;
    static float ActivationDerivative(float output, ACTIVATION_FUNCTION function) noexcept;
    static std::vector<float> OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg);

    using Matrix = std::mdspan<const float, std::dextents<std::size_t, 2>>;

    static std::vector<float> MatrixMatrix(Matrix lArg, Matrix rArg);
        //pre(lArg.extent(1) == rArg.extent(0))
        //post(output : output.size() == lArg.extent(0) * rArg.extent(1));

    static std::vector<float> MatrixVector(Matrix mat, const std::vector<float>& vec);
        //pre(mat.extent(1) == vec.size())
        //post(output : output.size() == mat.extent(0));

    static std::vector<float> VectorMatrix(const std::vector<float>& vec, Matrix mat);
        //pre(vec.size() == mat.extent(0))
        //post(output : output.size() == mat.extent(1));

    std::vector<std::vector<float>> m_weights,
                                    m_weightGradients,
                                    m_biases,
                                    m_biasGradients;
    std::vector<adam_state> m_weightAdam, m_biasAdam;
    std::vector<std::size_t> m_layerSizes;
    std::vector<ACTIVATION_FUNCTION> m_activationFunctions;
    float m_learningRate;
};