//
// Created by cartercpp on 12/30/26.
//

#pragma once

#include <vector>
#include <cstddef>

struct experience
{
    std::vector<float> m_state,
                       m_nextState,
                       m_actionTaken;
    float m_reward;
    bool m_terminal;
};