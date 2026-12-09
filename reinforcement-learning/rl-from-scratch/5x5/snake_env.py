"""A tiny Snake environment for DQN.

Grid is `size` x `size` cells. The snake starts at length 1 on a random cell
away from the walls (`start_margin`), facing a random direction, and grows by
one cell per food. Filling the board
ends the episode as a win (terminated); hitting a wall, the body, or the step
budget ends it the other way.

Observation: Box(3, size, size), float32 in {0, 1}
    channel 0 - the head
    channel 1 - the body (head excluded)
    channel 2 - the food

Actions are relative, so the network never has to know the heading:
    0 - go straight
    1 - turn left
    2 - turn right

Every random choice goes through self.np_random, which reset(seed=...) seeds,
so a run is reproducible from (seed, action sequence).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

UP, RIGHT, DOWN, LEFT = range(4)
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # (row, col)


class SnakeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, size=4, max_steps=100, reward_food=1.0,
                 reward_death=-2.0, reward_step=-0.01, render_mode=None,
                 start_margin=1):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.reward_food = reward_food
        self.reward_death = reward_death
        self.reward_step = reward_step
        self.render_mode = render_mode
        self.start_margin = start_margin

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(3, size, size), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self.snake = []
        self.heading = RIGHT
        self.food = None
        self.steps = 0
        self.foods_eaten = 0
        self._window = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Start away from the walls. With relative actions the heading is
        # invisible at t=0, so a start on the rim made a bad first action a
        # forced death for ~25% of seeds. On a 4x4 this is the central 2x2.
        margin = min(self.start_margin, (self.size - 1) // 2)
        cells = [(r, c) for r in range(margin, self.size - margin)
                 for c in range(margin, self.size - margin)]
        start = cells[int(self.np_random.integers(len(cells)))]

        self.snake = [start]
        self.heading = int(self.np_random.integers(4))
        self.steps = 0
        self.foods_eaten = 0
        self.food = self._spawn_food()

        return self._observation(), self._info()

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        if action == 1:
            self.heading = (self.heading - 1) % 4
        elif action == 2:
            self.heading = (self.heading + 1) % 4

        dr, dc = DIRECTIONS[self.heading]
        row, col = self.snake[0]
        ahead = (row + dr, col + dc)
        self.steps += 1

        hit_wall = not (0 <= ahead[0] < self.size and 0 <= ahead[1] < self.size)
        hit_body = ahead in set(self.snake[:-1])

        if hit_wall or hit_body:
            return (self._observation(), self.reward_death, True, False,
                    self._info(dead=True))

        ate = ahead == self.food
        self.snake.insert(0, ahead)

        if ate:
            self.foods_eaten += 1
            self.food = self._spawn_food()
            reward = self.reward_food + self.reward_step
            if self.food is None:
                return (self._observation(), reward, True, False,
                        self._info(win=True))
        else:
            self.snake.pop()
            reward = self.reward_step

        if self.steps >= self.max_steps:
            return (self._observation(), reward, False, True, self._info())

        return self._observation(), reward, False, False, self._info()

    def _spawn_food(self):
        free = [(r, c) for r in range(self.size) for c in range(self.size)
                if (r, c) not in self.snake]
        if not free:
            return None
        return free[int(self.np_random.integers(len(free)))]

    def _observation(self):
        obs = np.zeros((3, self.size, self.size), dtype=np.float32)
        for r, c in self.snake[1:]:
            obs[1, r, c] = 1.0
        head_r, head_c = self.snake[0]
        obs[0, head_r, head_c] = 1.0
        if self.food is not None:
            food_r, food_c = self.food
            obs[2, food_r, food_c] = 1.0
        return obs

    def _info(self, dead=False, win=False):
        return {"foods": self.foods_eaten, "length": len(self.snake),
                "steps": self.steps, "dead": dead, "win": win}

    def _frame(self):
        cell = 120
        pad = cell // 12
        n = self.size
        img = np.full((n * cell, n * cell, 3), (232, 232, 232), dtype=np.uint8)

        def paint(rc, colour):
            r, c = rc
            img[r * cell + pad:(r + 1) * cell - pad,
                c * cell + pad:(c + 1) * cell - pad] = colour

        # Head darkest, tail lightest; the middle body is in between.
        # Length 1 is all head, length 2 is head + tail, 3+ uses all three.
        head_colour = (20, 90, 40)
        body_colour = (80, 170, 100)
        tail_colour = (160, 215, 170)
        paint(self.snake[0], head_colour)
        if len(self.snake) >= 3:
            for r, c in self.snake[1:-1]:
                paint((r, c), body_colour)
        if len(self.snake) >= 2:
            paint(self.snake[-1], tail_colour)
        if self.food is not None:
            paint(self.food, (200, 60, 50))
        return img

    def render(self):
        img = self._frame()
        if self.render_mode == "rgb_array":
            return img
        if self.render_mode != "human":
            return None

        import pygame
        if self._window is None:
            pygame.init()
            pygame.display.init()
            self._window = pygame.display.set_mode((img.shape[1], img.shape[0]))
            pygame.display.set_caption("Snake")
        surface = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        self._window.blit(surface, (0, 0))
        pygame.event.pump()
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
        return None

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
            self._window = None


gym.register(id="Snake-v0", entry_point="snake_env:SnakeEnv")
