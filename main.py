import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import copy

Width, Heigth = 200, 200
food = np.array([70.0, 100.0])
np.random.seed(67)
rng = np.random.default_rng(67)


fig, ax = plt.subplots()
ax.set_xlim(0, Width)
ax.set_ylim(0, Heigth)
(agent_dot,) = ax.plot([], [], "bo", markersize=5)
(food_dot,) = ax.plot([], [], "ro", markersize=5)


class Brain:
    def __init__(self):

        self.W1 = np.random.randn(4, 2)
        self.b1 = np.zeros(4)
        self.W2 = np.random.randn(2, 4)
        self.b2 = np.array([0.5, 0.3])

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


brain = Brain()
agent = {
    "brain": brain,
    "x": np.random.rand() * Width,
    "y": np.random.rand() * Heigth,
    "angle": 0.0,
    "food_eaten": 0,
}


def get_input(agent, food):
    dx = food[0] - agent["x"]
    dy = food[1] - agent["y"]
    rel = np.arctan2(dy, dx) - agent["angle"]
    rel = (rel + np.pi) % (2 * np.pi) - np.pi
    dist = np.hypot(dx, dy)
    return np.array([rel / np.pi, dist / np.hypot(Width, Heigth)])


def step(agent, food, out, rng):
    agent["angle"] += out[0] * 0.3
    speed = out[1] * 2.0
    agent["x"] += np.cos(agent["angle"]) * speed
    agent["y"] += np.sin(agent["angle"]) * speed
    if np.hypot(agent["x"] - food[0], agent["y"] - food[1]) < 5:
        agent["food_eaten"] += 1
        food[0], food[1] = rng.random(2) * [Width, Heigth]


def run_episode(brain, seed):
    rng = np.random.default_rng(seed)
    position = rng.random(2) * [Width, Heigth]
    agent = {
        "brain": brain,
        "x": position[0],
        "y": position[1],
        "angle": 0.0,
        "food_eaten": 0,
    }
    food = np.array([70.0, 100.0])
    for steps in range(1000):
        out = agent["brain"].forward(get_input(agent, food))
        step(agent, food, out, rng)

    return agent["food_eaten"]


def update(frame):
    out = agent["brain"].forward(get_input(agent, food))
    step(agent, food, out, rng)
    agent_dot.set_data([agent["x"]], [agent["y"]])
    food_dot.set_data([food[0]], [food[1]])
    return agent_dot, food_dot

best_agent = None
mean_score = []
max_score = []
population = [Brain() for _ in range(50)]
for _ in range(30):
    scores = [run_episode(i, 42) for i in population]
    mean_score.append(sum(scores) / len(scores))
    max_score.append(max(scores))
    top = [int(i) for i in np.argsort(scores)]
    best_agent = population[top[-1]]
    new_population = [population[i] for i in top[-3:]]
    while len(new_population) < 50:
        new_population.append(population[rng.choice(top[-10:])].mutate(0.1))
    population = new_population
print(mean_score)
print(max_score)
agent["brain"] = best_agent

print(run_episode(best_agent, 3))
print(run_episode(best_agent, 78))

# anim = animation.FuncAnimation(fig, update, frames=1000, interval=20, blit=True)
# plt.show()
