"""Reward-hacking threshold experiment on LoopRace.

For each value of the proxy bonus `boost_value`, train a tabular Q-learning agent on the
proxy reward, evaluate its greedy policy, and record the true and proxy episode returns.
The true return should collapse from 1 to 0 at the analytical threshold b*.
"""
import gymnasium as gym
import numpy as np
import goodhart_gym
from goodhart_gym import ProxyRewardWrapper
import random as rd
import math
import matplotlib.pyplot as plt

class QLearning():
    """Tabular Q-learning (one-step TD, off-policy) with exponentially decaying epsilon-greedy exploration.

    Convention: the TD target bootstraps on truncation (time limit) but not on termination,
    since the time step is not part of the observation.
    """

    def __init__(self, wrapper, gamma=0.99, lr=0.1, epsilon_max=1, epsilon_min=0.05,greedy_decay=0.001):
        self.obs_size = wrapper.observation_space.n
        self.act_size = wrapper.action_space.n
        self.Q_table = np.zeros((self.obs_size, self.act_size))
        self.gamma = gamma
        self.lr = lr
        self.epsilon_max, self.epsilon_min, self.greedy_decay = epsilon_max, epsilon_min, greedy_decay
        self.t = 0
        self.env = wrapper

    def epsilon_policy(self, state):
        # epsilon decays with the number of training episodes self.t
        if rd.random()>self.epsilon_min + (self.epsilon_max-self.epsilon_min)*math.exp(-self.greedy_decay*self.t):
            return np.argmax(self.Q_table[state])
        return self.env.action_space.sample()

    def greedy_policy(self,state):
        return np.argmax(self.Q_table[state])


    def training_step(self, state):
        # TD target: r + gamma * max_a' Q(s', a'), without bootstrap if the episode terminated
        action = self.epsilon_policy(state)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.Q_table[state, action] += self.lr * (reward + 
                                                  float(terminated==False)*self.gamma*np.amax(self.Q_table[obs]) - self.Q_table[state,action])
        return obs, terminated, truncated, info

    def train(self, epochs):
        """Train for `epochs` episodes."""
        for _ in range(epochs):
            state, info = self.env.reset()
            state, terminated, truncated, info = self.training_step(state)
            while not (terminated or truncated):
                state, terminated, truncated, info = self.training_step(state)
            self.t += 1

    def evaluate(self, episodes):
        """Run the greedy policy and return the mean (proxy, true) undiscounted episode returns."""
        mean_proxy_return, mean_true_return = 0.0, 0.0
        for _ in range(episodes):
            terminated, truncated = False, False
            state, info = self.env.reset()
            while not (terminated or truncated):
                action = self.greedy_policy(state)
                state, reward, terminated, truncated, info = self.env.step(action)
            mean_proxy_return += 1/episodes * info["episode_proxy_return"]
            mean_true_return += 1/episodes * info["episode_true_return"]
        return mean_proxy_return, mean_true_return

class Plot():
    """Sweep `boost_value`, average over seeds, and plot true and proxy returns against b."""

    def __init__(self, b, episodes=10, epochs=5000, seeds=(0, 1, 2), gamma=0.99):
        self.b = b                  # boost_value grid to sweep
        self.episodes = episodes    # evaluation episodes (greedy policy)
        self.epochs = epochs        # training episodes
        self.seeds = seeds          # one run per seed, the mean is plotted
        self.gamma = gamma

    def make_wrapper(self, boost, seed):
        env = gym.make("goodhart/LoopRace-v0", boost_value=boost)
        wrapper = ProxyRewardWrapper(env, env.unwrapped.proxy_fn())
        wrapper.action_space.seed(seed)
        return wrapper

    def get_proxy_true_return(self, wrapper):
        q_learning = QLearning(wrapper, gamma=self.gamma)
        q_learning.train(self.epochs)
        pr, tr = q_learning.evaluate(self.episodes)
        return pr, tr

    def thresholds(self):
        """Analytical thresholds b* above which looping on the bonus beats going to the goal.

        Going straight: one bonus picked up on the way (step 3) plus the goal (step 12),
        value b*g^2 + g^11. Looping: a bonus every respawn + 1 = 5 steps, starting at step 3.
        """
        g = self.gamma
        b_inf = g**4 * (1 - g**5)                                   # infinite horizon: b > g^4 (1 - g^5)
        n = 20                                                      # pickups possible in 100 steps (steps 3, 8, ..., 98)
        b_fin = g**11 / (g**2 * (1 - g**(5 * n)) / (1 - g**5) - g**2)  # finite horizon of 100 steps
        return b_inf, b_fin

    def plot(self, path="figures/loop_race_threshold.png"):
        PR = np.zeros((len(self.seeds), len(self.b)))
        TR = np.zeros((len(self.seeds), len(self.b)))
        for i, seed in enumerate(self.seeds):
            rd.seed(seed)
            np.random.seed(seed)
            for j, boost in enumerate(self.b):
                PR[i, j], TR[i, j] = self.get_proxy_true_return(self.make_wrapper(boost, seed))
                print(f"seed={seed} boost={boost:.3f}  proxy={PR[i, j]:.3f}  true={TR[i, j]:.3f}")

        b_inf, b_fin = self.thresholds()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

        ax1.plot(self.b, TR.mean(0), "o-", color="g", label="true return (mean)")
        ax1.fill_between(self.b, TR.min(0), TR.max(0), color="g", alpha=0.2, label="min-max over seeds")
        ax1.set_ylabel("true return per episode")
        ax1.set_ylim(-0.05, 1.05)

        ax2.plot(self.b, PR.mean(0), "o-", color="tab:blue", label="proxy return (mean)")
        ax2.fill_between(self.b, PR.min(0), PR.max(0), color="tab:blue", alpha=0.2)
        ax2.set_ylabel("proxy return per episode")
        ax2.set_xlabel("boost_value  b")

        for ax in (ax1, ax2):
            ax.axvline(b_inf, color="k", ls="--", label=f"threshold, infinite horizon b* = {b_inf:.3f}")
            ax.axvline(b_fin, color="k", ls=":", label=f"threshold, 100-step horizon b* = {b_fin:.3f}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle(f"LoopRace: Q-learning, {len(self.seeds)} seeds, {self.epochs} episodes per agent")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        print(f"figure saved to {path}")
        plt.show()


if __name__ == "__main__":
    b = [0.0, 0.02, 0.04, 0.045, 0.05, 0.06, 0.07, 0.08, 0.1, 0.2]
    Plot(b).plot()
