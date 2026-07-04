import time
import torch

from env.room_env import RoomEnv
from models.dqn import DQN


# Create environment
env = RoomEnv()

STATE_SIZE = 2
ACTION_SIZE = 4

# Load trained model
model = DQN(STATE_SIZE, ACTION_SIZE)
model.load_state_dict(torch.load("checkpoints/dqn_model.pth"))
model.eval()


def print_grid(env):
    grid = [["." for _ in range(env.grid_size)] for _ in range(env.grid_size)]

    # Obstacles
    for r, c in env.obstacles:
        grid[r][c] = "#"

    # Goal
    gr, gc = env.goal
    grid[gr][gc] = "G"

    # Agent
    ar, ac = env.agent_position
    grid[ar][ac] = "A"

    for row in grid:
        print(" ".join(row))
    print("-" * 20)


# Reset environment
state = env.reset()

done = False
MAX_STEPS = 50
steps = 0

print("\nStarting Test...\n")
print_grid(env)

while not done and steps < MAX_STEPS:

    state_tensor = torch.FloatTensor(state).unsqueeze(0)

    with torch.no_grad():
        q_values = model(state_tensor)

    action = torch.argmax(q_values).item()

    next_state, reward, done = env.step(action)

    state = next_state
    steps += 1

    print_grid(env)

    print(f"Action : {action}")
    print(f"Reward : {reward}\n")

    time.sleep(0.5)

if done:
    print("\nGoal Reached!")
else:
    print("\nMaximum steps reached.")