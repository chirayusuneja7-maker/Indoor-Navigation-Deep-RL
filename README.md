# Indoor Navigation using Deep Reinforcement Learning (DQN)

## Overview

This project implements an autonomous indoor navigation agent using Deep Q-Networks (DQN). The agent learns to navigate through a custom grid-world environment containing obstacles while maximizing rewards and avoiding collisions.

## Features

- Deep Q-Network (DQN) implemented in PyTorch
- Experience Replay
- Target Network
- Epsilon-Greedy Exploration
- Reward Shaping
- Custom Indoor Grid Environment
- Obstacle Avoidance
- Model Saving and Testing

## Project Structure

```
Indoor-Navigation-Deep-RL/
│
├── checkpoints/
│   └── dqn_model.pth
├── env/
│   └── room_env.py
├── models/
│   └── dqn.py
├── train.py
├── test.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/yourusername/Indoor-Navigation-Deep-RL.git

cd Indoor-Navigation-Deep-RL

pip install -r requirements.txt
```

## Training

```bash
python train.py
```

## Testing

```bash
python test.py
```

## Technologies Used

- Python
- PyTorch
- NumPy
- Reinforcement Learning
- Deep Q-Network (DQN)

## Future Improvements

- Double DQN
- Dueling DQN
- Prioritized Experience Replay
- Larger Indoor Maps
- Dynamic Obstacles
- Real Robot Deployment using ROS2

## Author

Chirayu Suneja