#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <unordered_map>

namespace isaaclab
{
// keyboard velocity commands example
// change "velocity_commands" observation name in policy deploy.yaml to "keyboard_velocity_commands"
REGISTER_OBSERVATION(keyboard_velocity_commands)
{
    std::string key = FSMState::keyboard->key();
    
    // Adjusted speeds to 0.5m/s so it doesn't sprint and fall over
    static std::unordered_map<std::string, std::vector<float>> key_commands = {
        {"w", {0.8f, 0.0f, 0.0f}},  // Forward
        {"s", {-1.1f, 0.0f, 0.0f}}, // Backward
        {"a", {0.0f, 1.2f, 0.0f}},  // Strafe Left
        {"d", {0.0f, -1.2f, 0.0f}}, // Strafe Right
        {"q", {0.0f, 0.0f, 2.5f}},  // Turn Left
        {"e", {0.0f, 0.0f, -2.5f}}, // Turn Right
        {" ", {0.0f, 0.0f, 0.0f}}   // Spacebar to Stop!
    };

    // Make this STATIC so it remembers your command like cruise control
    static std::vector<float> current_cmd = {0.0f, 0.0f, 0.0f}; 

    if (key_commands.find(key) != key_commands.end())
    {
        current_cmd = key_commands[key];
        std::cout << "[Controller] New Command Registered: " << key << std::endl;
    }
    
    return current_cmd;
}

REGISTER_OBSERVATION(gait_phase_my)
{
    float period = params["period"].as<float>();
    float delta_phase = env->step_dt * (1.0f / period);

    env->global_phase += delta_phase;
    env->global_phase = std::fmod(env->global_phase, 1.0f);

    auto cmd = isaaclab::mdp::velocity_commands(env, params);
    float cmd_norm = std::sqrt(
        cmd[0] * cmd[0] +
        cmd[1] * cmd[1] +
        cmd[2] * cmd[2]
    );

    std::vector<float> obs(2);
    obs[0] = std::sin(env->global_phase * 2 * M_PI);
    obs[1] = std::cos(env->global_phase * 2 * M_PI);

    if (cmd_norm < 0.1f)
    {
        obs[0] = 0.0f;
        obs[1] = 0.0f;
    }

    return obs;
}


}

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );
}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
    }
}
