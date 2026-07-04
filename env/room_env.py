import numpy as np


class RoomEnv:
    def __init__(self):
        """
        Initialize the Grid World environment.
        """

        # Grid dimensions (5x5)
        self.grid_size = 5

        # Starting position of the robot
        self.start = (0, 0)

        # Goal position
        self.goal = (4, 4)

        # Obstacles inside the room
        self.obstacles = [
            (1, 1),
            (2, 3),
            (3, 1)
        ]

        # Number of possible actions
        # 0 -> Up
        # 1 -> Down
        # 2 -> Left
        # 3 -> Right
        self.action_space = 4

        # Place the robot at the starting position
        self.reset()

    def reset(self):
        """
        Reset the environment to its initial state.
        """

        # Put the robot back at the starting position
        self.agent_position = self.start

        # Reset the number of steps taken
        self.steps = 0

        # Return the initial state
        return self.agent_position
    
    def step(self, action):
        """
        Execute one action in the environment.
        """

        # Current position
        row, col = self.agent_position

        # Move according to the chosen action
        if action == 0:      # UP
            row -= 1

        elif action == 1:    # DOWN
            row += 1

        elif action == 2:    # LEFT
            col -= 1

        elif action == 3:    # RIGHT
            col += 1
                # Check if the new position is outside the grid
        if (
            row < 0 or
            row >= self.grid_size or
            col < 0 or
            col >= self.grid_size
        ):
            reward = -10
            done = False
            return self.agent_position, reward, done
   
                # Check obstacle collision
                # Check obstacle collision
        if (row, col) in self.obstacles:
            reward = -100
            done = False
            return self.agent_position, reward, done

        # Move the robot
        self.agent_position = (row, col)

        # Count this step
        self.steps += 1

        # Check if goal reached
        if self.agent_position == self.goal:
            reward = 100
            done = True
        else:
            # Distance from current position to goal
            distance = abs(row - self.goal[0]) + abs(col - self.goal[1])

            # Small reward for moving closer
            reward = -1

            if distance <= 2:
                reward += 2

            done = False

        return self.agent_position, reward, done

