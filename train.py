import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env.room_env import RoomEnv
from models.dqn import DQN


# ==========================
# Create Environment
# ==========================
env = RoomEnv()

STATE_SIZE = 2          # (row, col)
ACTION_SIZE = 4         # Up, Down, Left, Right

GAMMA = 0.99
LEARNING_RATE = 0.001

BATCH_SIZE = 128
MEMORY_SIZE = 10000
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
EPISODES = 500
MAX_STEPS = 100


# ==========================
# Neural Network
# ==========================
model = DQN(STATE_SIZE, ACTION_SIZE)

# Target Network
target_model = DQN(STATE_SIZE, ACTION_SIZE)
target_model.load_state_dict(model.state_dict())
target_model.eval()

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

memory = deque(maxlen=MEMORY_SIZE)


# ==========================
# Choose Action
# ==========================
def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, ACTION_SIZE - 1)
    state = torch.FloatTensor(state).unsqueeze(0)
    with torch.no_grad():
        q_values = model(state)
    return torch.argmax(q_values).item()
# ==========================
# Train From Replay Memory
# ==========================
def replay():
    if len(memory) < BATCH_SIZE:
        return
    batch = random.sample(memory, BATCH_SIZE)
    for state, action, reward, next_state, done in batch:
        state = torch.FloatTensor(state).unsqueeze(0)
        next_state = torch.FloatTensor(next_state).unsqueeze(0)
        target = reward
        if not done:
            with torch.no_grad():
                target += GAMMA * torch.max(target_model(next_state)).item()
        predicted = model(state)
        target_f = predicted.clone().detach()
        target_f[0][action] = target
        loss = criterion(predicted, target_f)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
# ==========================
# Training Loop
# ==========================
epsilon = EPSILON
for episode in range(EPISODES):
    state = np.array(env.reset(), dtype=np.float32)
    total_reward = 0
    for step in range(MAX_STEPS):
        action = choose_action(state, epsilon)
        next_state, reward, done = env.step(action)
        next_state = np.array(next_state, dtype=np.float32)
        memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )
        state = next_state
        total_reward += reward
        if len(memory) >= BATCH_SIZE and step % 4 == 0:
            replay()
        if done:
            break
    if epsilon > EPSILON_MIN:
        epsilon *= EPSILON_DECAY
        # Update target network every 20 episodes
    if (episode + 1) % 20 == 0:
        target_model.load_state_dict(model.state_dict())
    print(
        f"Episode {episode + 1}/{EPISODES} | "
        f"Reward: {total_reward} | "
        f"Epsilon: {epsilon:.3f}"
    )
# ==========================
# Save Model
# ==========================
torch.save(model.state_dict(), "checkpoints/dqn_model.pth")
print("\nTraining Completed!")
print("Model saved to checkpoints/dqn_model.pth")