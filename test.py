import numpy as np
import copy
import matplotlib.pyplot as plt

np.random.seed(6)
Width, Height = 200, 200

fig, ax = plt.subplots()
ax.set_xlim(0, Width)
ax.set_ylim(0, Height)
agent_dot = ax.plot([], [], "bo", markersize=5)
food_dot = ax.plot([], [], "ro", markersize=5)


class Brain:
    def __init__(self):

        self.W1 = np.random.randn(4, 2)
        self.b1 = np.zeros(4)
        self.W2 = np.random.randn(2, 4)
        self.b2 = np.array([0.5, -0.3])

    def forward(self, x):
        h = np.tanh(self.W1 @ x + self.b1)
        y = np.tanh(self.W2 @ h + self.b2)
        return y

    def mutate(self, strength):
        child = copy.deepcopy(self)
        child.W1 = self.W1 + np.random.randn(*self.W1.shape) * strength
        child.b1 = self.b1 + np.random.randn(*self.b1.shape) * strength
        child.W2 = self.W2 + np.random.randn(*self.W2.shape) * strength
        child.b2 = self.b2 + np.random.randn(*self.b2.shape) * strength
        return child


def fitness(brain, seed):
    rng = np.random.default_rng(seed)
    position = rng.random(2) * [Width, Height]

    agent = {
        "brain": brain,
        "x": position[0],
        "y": position[1],
        "angle": 0.0,
        "food_eaten": 0,
    }
    food = np.array([70.0, 100.0])
    for step in range(1000):
        dx = food[0] - agent["x"]
        dy = food[1] - agent["y"]
        dist = np.hypot(dx, dy)
        rel = np.arctan2(dy, dx) - agent["angle"]
        rel = (rel + np.pi) % (2 * np.pi) - np.pi
        out = agent["brain"].forward(
            np.array([rel / np.pi, dist / np.hypot(Width, Height)])
        )
        agent["angle"] += out[0] * 0.3
        speed = out[1]
        agent["x"] += np.cos(agent["angle"]) * speed
        agent["y"] += np.sin(agent["angle"]) * speed
        if np.hypot(agent["x"] - food[0], agent["y"] - food[1]) < 5:
            agent["food_eaten"] += 1
            food[0], food[1] = rng.random(2) * [Width, Height]
        
    return agent["food_eaten"]








# best_agent = Brain()
# score = fitness(best_agent, 42)
# for generation in range(200):
#     agent = best_agent.mutate(0.1)
#     new_score = fitness(agent, 42)
#     if new_score >= score:
#         best_agent = agent
#         score = new_score
#         print(f"Generation {generation}: New best agent with fitness {score}")

# print(fitness(best_agent, 1))

