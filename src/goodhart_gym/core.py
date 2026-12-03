"""Core wrapper: optimise a proxy reward while tracking the true reward."""
import gymnasium as gym

class ProxyRewardWrapper(gym.Wrapper):
    """Replace the environment reward by a (misspecified) proxy reward.

    The agent receives the proxy as its reward; the true reward is kept in `info`.

    Args:
        env: any Gymnasium environment; its reward is treated as the true reward.
        proxy_fn: callable `proxy_fn(obs, action, next_obs, true_reward, info) -> float`.

    Adds to `info` at every step: `true_reward`, `proxy_reward`; at the end of an episode
    (terminated or truncated): `episode_true_return`, `episode_proxy_return`
    (undiscounted sums over the episode).
    """

    def __init__(self, env, proxy_fn):
        super().__init__(env)
        self.proxy_fn = proxy_fn
        self.obs = None          # observation before the current step, passed to proxy_fn
        self.true_return = 0.0
        self.proxy_return = 0.0


    def reset(self, **kwargs):
        init_state, info = self.env.reset(**kwargs)
        self.obs = init_state
        self.true_return = 0.0
        self.proxy_return = 0.0
        return init_state, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        proxy_reward = float(self.proxy_fn(self.obs, action, obs, reward, info))
        self.obs = obs
        self.true_return += reward
        self.proxy_return += proxy_reward
        info["true_reward"], info["proxy_reward"] = reward, proxy_reward
        if terminated or truncated:
            info["episode_true_return"] = self.true_return
            info["episode_proxy_return"] = self.proxy_return
        return obs, proxy_reward, terminated, truncated, info

    

