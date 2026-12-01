# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Develop a reinforcement learning model using Q-Learning that enables an agent to learn the optimal path from the starting position to the destination while avoiding dangerous cliff states.


## Software Requirements

Programming Language: Python 3



Libraries:
- Gymnasium – To create and manage the CliffWalking environment.
- NumPy – To perform numerical calculations and initialize the Q-table.
- Matplotlib – To visualize the learning curve.



IDE: Jupyter Notebook, Google Colab, VS Code or PyCharm.



Operating System: Windows, Linux or macOS.


## Environment Description

The CliffWalking environment is a grid-based reinforcement learning environment consisting of 4 rows and 12 columns, with a total of 48 states. The agent starts at the bottom-left corner and must reach the goal at the bottom-right corner while avoiding the cliff. The agent can perform four actions: Left, Down, Right and Up. Each normal movement gives a reward of -1, while falling into the cliff gives a penalty of -100. The environment helps demonstrate how an agent learns an optimal path using the Q-Learning algorithm through trial and error.

## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm

Import Gymnasium, NumPy and Matplotlib libraries.



Create the CliffWalking environment.



Initialize hyperparameters such as learning rate, discount factor and exploration rate.



Initialize the Q-table with zeros.



Select actions using the Epsilon-Greedy strategy.



Perform the selected action and observe the reward and next state.



Update the Q-table using the Q-Learning formula.



Repeat the process for 5000 episodes.



Calculate the state-value function and learned policy.



Display the average reward and learning curve.


## Python Program

```python

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt



env = gym.make("CliffWalking-v1")



# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

episodes = 5000
alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.999
min_epsilon = 0.01


# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------
Q = np.zeros((env.observation_space.n, env.action_space.n))

episode_rewards = []


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def choose_action(state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state])


# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

for episode in range(episodes):

    state, info = env.reset()
    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = choose_action(state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        # Q-learning update
        best_next_action = np.max(Q[next_state])

        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * best_next_action - Q[state, action]
        )

        state = next_state
        total_reward += reward

    episode_rewards.append(total_reward)

    # Reduce exploration
    epsilon = max(min_epsilon, epsilon * epsilon_decay)






# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 12), 2))


def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 12)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------
state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)
print("\nName: ROHITH S")
print("\nRef no: 212225240121")
print("\nFinal Q-table:")
print(np.round(Q, 2))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)
print("\nName: ROHITH S")
print("\nRef no: 212225240121")
plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - CliffWalking")
plt.grid(True)
plt.show()

env.close()






```
---

## Output


#### Final Q-table:


<img width="307" height="778" alt="image" src="https://github.com/user-attachments/assets/a67e2663-7beb-4b0a-9df1-5e80a770c6fa" />




#### Estimated State-Value Function:



<img width="495" height="142" alt="image" src="https://github.com/user-attachments/assets/45e126d5-8de1-4adc-be3f-82bdc887ec42" />




#### Learned Policy:


<img width="432" height="80" alt="image" src="https://github.com/user-attachments/assets/dfe99b69-6277-4e4f-bb87-6ee09d134bba" />



#### Average reward over last 1000 episodes:




<img width="347" height="17" alt="image" src="https://github.com/user-attachments/assets/41b7079a-6d57-4fea-882b-1791e793492c" />



#### Q-Learning Curve



<img width="612" height="457" alt="image" src="https://github.com/user-attachments/assets/1d38d7e0-31d2-4807-92ad-81d86e9e5fe3" />




---

## Result

```text
The Q-Learning algorithm successfully trains the agent in the CliffWalking environment.

The following outputs are obtained:
1. Final Q-table containing learned action values.
2. Estimated state-value function for all 48 states.
3. Learned policy showing the best direction for each state.
4. Average reward over the last 1000 episodes.
5. Learning curve showing the agent's performance during training.


```

---

## Inference

```text
The experiment demonstrates that the Q-Learning algorithm enables an agent to learn through trial and error. Initially, the agent explores the environment randomly. As training progresses, it learns to select better actions based on rewards and penalties. The learned policy helps the agent reach the destination while avoiding the cliff. The learning curve helps us understand the improvement in the agent's performance over multiple episodes.


```

---

