from isaaclab.utils import configclass

from envs.go2.agents.ppo_cfg import AgentCfg, RunnerCfg


@configclass
class BpxVOPRunnerCfg(RunnerCfg):
    policy_class_name: str = "VOPNavActorCritic"


@configclass
class BpxVOPAgentCfg(AgentCfg):
    runner = BpxVOPRunnerCfg()
