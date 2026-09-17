#!/usr/bin/env python3

# UCB1 (Upper Confidence Bound) for the stochastic multi-armed bandit problem.
#
# Decision problem: repeatedly pick one of K slot machines ("arms"), each with a
# hidden Bernoulli payoff probability. Goal: maximize total reward over T pulls,
# i.e. balance exploration (try uncertain arms) vs exploitation (play the best-known arm).
#
# UCB1 picks the arm maximizing:  mean_reward[i] + sqrt(2 * ln(t) / pulls[i])
# The bonus term shrinks as an arm is pulled more, so unexplored arms get tried
# and clearly-bad arms are abandoned quickly.

import math
import random
from dataclasses import dataclass, field


@dataclass
class UCB1:
    k: int  # number of arms
    t: int = field(default=0, init=False)
    pulls: list[int] = field(init=False)
    rewards: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.pulls = [0] * self.k
        self.rewards = [0.0] * self.k

    def arm_value(self, i: int) -> float:
        if self.pulls[i] == 0:
            return float('inf')
        return self.rewards[i] / self.pulls[i] + math.sqrt(2 * math.log(self.t) / self.pulls[i])

    def select(self) -> int:
        return max(range(self.k), key=lambda i: self.arm_value(i))

    def update(self, arm: int, reward: float) -> None:
        self.t += 1
        self.pulls[arm] += 1
        self.rewards[arm] += reward


@dataclass
class EpsilonGreedy:
    k: int
    epsilon: float
    pulls: list[int] = field(init=False)
    rewards: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.pulls = [0] * self.k
        self.rewards = [0.0] * self.k

    def arm_value(self, i: int) -> float:
        if self.pulls[i] == 0:
            return float('inf')
        return self.rewards[i] / self.pulls[i]

    def select(self) -> int:
        explore = random.random() < self.epsilon
        if explore:
            return random.choice(range(k))
        else:
            return max(range(self.k), key=lambda i: self.arm_value(i))

    def update(self, arm: int, reward: float) -> None:
        self.pulls[arm] += 1
        self.rewards[arm] += reward


def run(policy: UCB1 | EpsilonGreedy, true_probs: list[float], num_steps: int) -> float:
    best = max(true_probs)
    regret = 0.0
    for _ in range(num_steps):
        arm = policy.select()
        reward = 1.0 if random.random() < true_probs[arm] else 0.0
        policy.update(arm, reward)
        regret += best - true_probs[arm]  # expected regret of this step
    return regret


if __name__ == "__main__":
    random.seed(42)
    true_probs = [0.1, 0.3, 0.5, 0.55, 0.8]  # arm 4 is best, but hidden from the agent
    num_steps = 5000
    num_trials = 20
    k = len(true_probs)

    policies = [
        ("UCB1", lambda: UCB1(k)),
        ("e-greedy(0.1)", lambda: EpsilonGreedy(k, 0.1)),
    ]
    for name, make_policy in policies:
        total_pulls = [0] * k
        total_regret = 0.0
        for _ in range(num_trials):
            policy = make_policy()  # fresh state per trial
            total_regret += run(policy, true_probs, num_steps)
            for i, n in enumerate(policy.pulls):
                total_pulls[i] += n
        avg_pulls = [n / num_trials for n in total_pulls]
        print(f"{name:15s} avg regret: {total_regret / num_trials:7.1f}   "
              f"avg pulls per arm: {['%.0f' % n for n in avg_pulls]}")
