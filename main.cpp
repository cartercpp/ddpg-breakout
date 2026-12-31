#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <random>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>
#include <utility>
#include "experience.hpp"
#include "feature_map.hpp"
#include "ddpg.hpp"

namespace
{
    constexpr std::size_t frameHeight = 42,
                          frameWidth = 42,
                          frameSize = frameHeight * frameWidth;

    constexpr int blockRows = 5,
                  blockColumns = 7,
                  blockWidth = 5,
                  blockHeight = 2,
                  firstBlockY = 4,
                  blockCount = blockRows * blockColumns;

    constexpr float paddleWidth = 9.0f,
                    paddleY = frameHeight - 1.0f,
                    maxPaddleSpeed = 3.0f;

    constexpr float blockPixel = 0.25f, paddlePixel = 0.5f, ballPixel = 1.0f;

    struct events
    {
        bool paddleHit = false, wallHit = false, missed = false, cleared = false;
        int blocksBroken = 0;
    };

    struct game
    {
        float ballX = frameWidth / 2.0f, ballY = paddleY - 2.0f;
        float ballVelocityX, ballVelocityY = -1.0f;
        float xPosition = (frameWidth - paddleWidth) / 2.0f, xVelocity = 0.0f;
        std::array<bool, blockCount> blocks{};
        int blocksLeft = blockCount;

        explicit game(float initialVelocityX) : ballVelocityX{initialVelocityX}
        {
            blocks.fill(true);
        }

        // One empty column and row between neighboring blocks.
        int blockAt(int x, int y) const
        {
            y -= firstBlockY;
            if (y < 0 || y >= blockRows * (blockHeight + 1) ||
                y % (blockHeight + 1) == blockHeight || x % (blockWidth + 1) == blockWidth)
                return -1;

            const int index = y / (blockHeight + 1) * blockColumns + x / (blockWidth + 1);
            return blocks[index] ? index : -1;
        }

        void createFrame(float* frame) const
        {
            std::fill_n(frame, frameSize, 0.0f);
            for (int y = firstBlockY; y < firstBlockY + blockRows * (blockHeight + 1); ++y)
                for (int x = 0; x < static_cast<int>(frameWidth); ++x)
                    if (blockAt(x, y) != -1)
                        frame[y * frameWidth + x] = blockPixel;

            std::fill_n(frame + (frameHeight - 1) * frameWidth + static_cast<int>(std::round(xPosition)),
                        static_cast<int>(paddleWidth), paddlePixel);
            if (ballY < frameHeight)
                frame[static_cast<int>(ballY) * frameWidth + static_cast<int>(ballX)] = ballPixel;
        }

        events step(float action)
        {
            events result;
            xVelocity = std::clamp(action, -1.0f, 1.0f) * maxPaddleSpeed;

            auto breakBlock = [&](float x, float y) {
                const int index = blockAt(static_cast<int>(x), static_cast<int>(y));
                if (index == -1)
                    return false;

                blocks[index] = false;
                ++result.blocksBroken;
                result.cleared = (--blocksLeft == 0);
                return true;
            };

            // Move at most half a cell per axis, testing each face separately.
            constexpr int steps = 6;
            const float dt = 1.0f / steps;

            for (int i = 0; i < steps && !result.cleared; ++i)
            {
                xPosition = std::clamp(xPosition + xVelocity * dt, 0.0f, frameWidth - paddleWidth);

                const float nextX = ballX + ballVelocityX * dt;
                if (nextX < 0.0f || nextX >= frameWidth)
                {
                    result.wallHit = true;
                    ballVelocityX = -ballVelocityX;
                }
                else if (breakBlock(nextX, ballY))
                    ballVelocityX = -ballVelocityX;
                else
                    ballX = nextX;

                if (result.cleared)
                    break;

                const float nextY = ballY + ballVelocityY * dt;
                if (nextY < 0.0f)
                {
                    result.wallHit = true;
                    ballVelocityY = -ballVelocityY;
                }
                else if (nextY >= paddleY)
                {
                    const float left = std::round(xPosition);
                    if (ballX < left || ballX >= left + paddleWidth)
                    {
                        result.missed = true;
                        ballY = nextY;
                        break;
                    }

                    result.paddleHit = true;
                    ballVelocityY = -ballVelocityY;
                }
                else if (breakBlock(ballX, nextY))
                    ballVelocityY = -ballVelocityY;
                else
                    ballY = nextY;
            }
            return result;
        }
    };

    constexpr std::size_t stateSize = 3;
    feature_map observe(const game& env)
    {
        const float dx = env.ballX - (env.xPosition + paddleWidth * 0.5f);
        return {{dx / paddleWidth, env.ballVelocityX, (paddleY - env.ballY) / paddleY * env.ballVelocityY},
                1, 1, stateSize};
    }

    void visualize(const game& env, std::size_t hits)
    {
        std::array<float, frameSize> frame{};
        env.createFrame(frame.data());
        constexpr int colors[]{203, 215, 227, 120, 81};
        auto color = [&](std::size_t row, std::size_t column) {
            const float pixel = frame[row * frameWidth + column];
            if (pixel == ballPixel) return 231;
            if (pixel == paddlePixel) return 87;
            if (pixel == blockPixel) return colors[(row - firstBlockY) / (blockHeight + 1)];
            return 234;
        };

        // Two vertical pixels per terminal cell.
        std::string output = std::format("\033[H Blocks {:2}/{}    Hits {}    Enter to quit\033[K\n",
                                         blockCount - env.blocksLeft, blockCount, hits);
        for (std::size_t row = 0; row < frameHeight; row += 2)
        {
            output += "│";
            int lastTop = -1, lastBottom = -1;
            for (std::size_t column = 0; column < frameWidth; ++column)
            {
                const int top = color(row, column), bottom = color(row + 1, column);
                if (top != lastTop || bottom != lastBottom)
                    output += std::format("\033[38;5;{};48;5;{}m", top, bottom);
                output += "▀";
                lastTop = top;
                lastBottom = bottom;
            }
            output += "\033[0m│";
            if (row + 2 < frameHeight)
                output += '\n';
        }
        std::cout << output << std::flush;
    }
    using A = ACTIVATION_FUNCTION;
    constexpr int maxSteps = 2000;
    constexpr std::size_t bufferCapacity = 4096;

    float launch(std::mt19937_64& rng)
    {
        return std::uniform_real_distribution<float>(0.4f, 0.95f)(rng)
            * (std::bernoulli_distribution{}(rng) ? 1.0f : -1.0f);
    }

    float choose(const neural_network& policy, const game& env)
    {
        return policy.forward(observe(env).m_data).back()[0];
    }

    // The same launch speeds and no exploration at each checkpoint.
    struct stats
    {
        int blocks = 0, hits = 0, wins = 0;
    };

    stats evaluate(const neural_network& policy, int games, bool validation)
    {
        stats totals;
        for (int n = 0; n < games; ++n)
        {
            const float fraction = (n / 2 + (validation ? 0.25f : 0.5f)) / (games / 2);
            game env{(0.4f + 0.55f * fraction) * (n % 2 ? 1 : -1)};
            for (int step = 0; step < maxSteps; ++step)
            {
                const auto result = env.step(choose(policy, env));
                totals.blocks += result.blocksBroken;
                totals.hits += result.paddleHit;
                totals.wins += result.cleared;
                if (result.missed || result.cleared) break;
            }
        }
        return totals;
    }

    void report(stats value, int games)
    {
        std::cout << std::format("{:.2f} hits/game | {:.2f} blocks/game | {} of {} cleared\n",
            double(value.hits) / games, double(value.blocks) / games, value.wins, games) << std::flush;
    }

    void train(std::stop_token st, neural_network& best, std::mt19937_64& rng)
    {
        ddpg agent{
            {stateSize, 16, 1}, {stateSize + 1, 32, 32, 1},
            0.0003f, 0.001f, 1, 1, stateSize,
            bufferCapacity, 32, 0.97f, 0.005f, 0.35f,
            {}, {}, {A::RELU, A::TANH}, {A::RELU, A::RELU, A::LINEAR}
        };
        std::uniform_real_distribution<float> randomAction(-1.0f, 1.0f);
        int bestBlocks = -1, bestWins = -1;
        auto checkpoint = [&](int updates) {
            const auto& policy = agent.actor_predictor();
            const auto scores = evaluate(policy, 32, true);
            std::cout << std::format("Update {:5} | ", updates);
            report(scores, 32);
            if (scores.blocks > bestBlocks || (scores.blocks == bestBlocks && scores.wins > bestWins))
            {
                bestBlocks = scores.blocks;
                bestWins = scores.wins;
                best = policy;
                std::ofstream out("best.actor.tmp");
                best.save_parameters(out);
                out.close();
                if (!out) throw std::runtime_error("Could not save best.actor");
                std::filesystem::rename("best.actor.tmp", "best.actor");
            }
        };

        checkpoint(0);
        int steps = 0, updates = 0;
        while (!st.stop_requested() && updates < 30000)
        {
            game env{launch(rng)};
            auto state = observe(env);
            auto underBall = [&env](float x) {
                return env.ballX > x && env.ballX < x + paddleWidth;
            };

            // The time limit truncates a rollout. Only misses and clears are terminal.
            for (int t = 0; t < maxSteps && !st.stop_requested() && updates < 30000; ++t)
            {
                const auto action = steps < int(bufferCapacity)
                    ? std::vector<float>{randomAction(rng)} : agent.forward(state, true);
                const float previousPaddleX = env.xPosition;
                const auto result = env.step(action[0]);
                auto nextState = observe(env);

                const float paddleX = env.xPosition;
                float reward = 0.0f;
                if (paddleX != previousPaddleX && underBall(paddleX) && !underBall(previousPaddleX))
                    reward += 0.05f;
                if (result.paddleHit) reward += 1.0f;
                if (result.missed) reward -= 2.0f;
                if (result.cleared) reward += 10.0f;
                reward += 1.0f * result.blocksBroken;

                const bool terminal = result.missed || result.cleared;
                agent.store_experience({state.m_data, nextState.m_data, action, reward, terminal});
                if (++steps >= int(bufferCapacity))
                {
                    agent.train();
                    if (++updates % 1000 == 0) checkpoint(updates);
                }
                if (terminal) break;
                state = std::move(nextState);
            }
        }
        if (updates % 1000) checkpoint(updates);
        std::cout << "Best saved to best.actor\n" << std::flush;
    }
}

int main(int argc, char** argv) try
{
    const std::string mode = argc > 1 ? argv[1] : "--interactive";
    std::mt19937_64 rng{std::random_device{}()};
    neural_network policy{{stateSize, 16, 1}, {A::RELU, A::TANH}, 0.0003f};

    if (mode == "--watch" || mode == "--eval")
    {
        std::ifstream file(argc > 2 ? argv[2] : "trained.actor");
        policy.load_parameters(file);
    }
    else if (mode == "--train")
        train({}, policy, rng);
    else if (mode == "--interactive")
    {
        std::cout << "Training | Enter to watch the best checkpoint\n" << std::flush;
        std::exception_ptr error;
        {
            std::jthread worker{[&](std::stop_token st) {
                try { train(st, policy, rng); }
                catch (...) { error = std::current_exception(); std::cerr << "Training failed. Press Enter.\n"; }
            }};
            std::cin.get();
        }
        if (error) std::rethrow_exception(error);
    }
    else throw std::runtime_error("Usage: ./breakout [--train | --watch [file] | --eval [file]]");

    if (mode == "--train" || mode == "--eval")
    {
        report(evaluate(policy, 64, false), 64);
        return 0;
    }

    std::cout << "\033[2J\033[?25l";
    {
        std::jthread viewer{[&](std::stop_token st) {
            while (!st.stop_requested())
            {
                game env{launch(rng)};
                int hits = 0;
                for (int t = 0; t < maxSteps && !st.stop_requested(); ++t)
                {
                    const auto result = env.step(choose(policy, env));
                    hits += result.paddleHit;
                    visualize(env, hits);
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    if (result.missed || result.cleared) break;
                }
            }
        }};
        std::cin.get();
    }
    std::cout << "\033[0m\033[?25h\n" << std::flush;
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
