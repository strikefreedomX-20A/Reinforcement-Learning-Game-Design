#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import pickle
from collections import defaultdict, deque
import random

class SnakeEnvironment:
    """贪吃蛇游戏环境"""
    
    def __init__(self):
        self.width = 20
        self.height = 20
        self.actions = [0, 1, 2, 3]  # UP, DOWN, LEFT, RIGHT
        self.reset()
    
    def reset(self):
        """重置游戏状态"""
        center_x, center_y = self.width // 2, self.height // 2
        self.snake = deque([
            (center_x, center_y),
            (center_x, center_y + 1),
            (center_x, center_y + 2)
        ])
        self.direction = 0  # UP
        self._spawn_food()
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        return self._get_state()
    
    def _spawn_food(self):
        """在随机位置生成食物"""
        while True:
            food = (random.randint(0, self.width - 1), 
                   random.randint(0, self.height - 1))
            if food not in self.snake:
                self.food = food
                break
    
    def _get_state(self):
        """获取当前状态"""
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        # 危险检测（8个方向）
        dangers = []
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            next_pos = (head_x + dx, head_y + dy)
            is_danger = (
                next_pos[0] < 0 or next_pos[0] >= self.width or
                next_pos[1] < 0 or next_pos[1] >= self.height or
                next_pos in self.snake
            )
            dangers.append(1 if is_danger else 0)
        
        # 食物方向
        food_dir_x = 1 if food_x > head_x else (-1 if food_x < head_x else 0)
        food_dir_y = 1 if food_y > head_y else (-1 if food_y < head_y else 0)
        
        # 当前移动方向
        dir_up = 1 if self.direction == 0 else 0
        dir_down = 1 if self.direction == 1 else 0
        dir_left = 1 if self.direction == 2 else 0
        dir_right = 1 if self.direction == 3 else 0
        
        # 蛇的长度分类
        length_category = min(len(self.snake) // 5, 10)
        
        return (tuple(dangers), food_dir_x, food_dir_y, 
                dir_up, dir_down, dir_left, dir_right, length_category)
    
    def step(self, action):
        """执行一个动作"""
        self.steps += 1
        self.steps_since_food += 1
        
        # 防止反向移动
        if (action == 0 and self.direction == 1) or \
           (action == 1 and self.direction == 0) or \
           (action == 2 and self.direction == 3) or \
           (action == 3 and self.direction == 2):
            action = self.direction
        
        self.direction = action
        
        # 计算新的头部位置
        head_x, head_y = self.snake[0]
        if action == 0:  # UP
            new_head = (head_x, head_y - 1)
        elif action == 1:  # DOWN
            new_head = (head_x, head_y + 1)
        elif action == 2:  # LEFT
            new_head = (head_x - 1, head_y)
        else:  # RIGHT
            new_head = (head_x + 1, head_y)
        
        # 检查碰撞
        done = False
        reward = 0
        
        # 撞墙
        if (new_head[0] < 0 or new_head[0] >= self.width or
            new_head[1] < 0 or new_head[1] >= self.height):
            reward = -100
            done = True
            return self._get_state(), reward, done
        
        # 撞到自己
        if new_head in self.snake:
            reward = -100
            done = True
            return self._get_state(), reward, done
        
        # 移动蛇
        self.snake.appendleft(new_head)
        
        # 吃到食物
        if new_head == self.food:
            self.score += 1
            reward = 100
            self.steps_since_food = 0
            self._spawn_food()
        else:
            self.snake.pop()
            
            # 计算与食物的距离变化
            old_head = list(self.snake)[1]
            old_dist = abs(old_head[0] - self.food[0]) + abs(old_head[1] - self.food[1])
            new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            
            if new_dist < old_dist:
                reward = 1
            else:
                reward = -1
        
        # 超时判定
        if self.steps_since_food > 100 * len(self.snake):
            done = True
            reward = -50
        
        return self._get_state(), reward, done


class QLearningAgent:
    """Q-Learning智能体"""
    
    def __init__(self, actions, learning_rate=0.2, discount_factor=0.95,
                 epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01):
        self.actions = actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.episode_rewards = []
        self.episode_scores = []
        self.episode_lengths = []
    
    def get_action(self, state, training=True):
        """使用epsilon-greedy策略选择动作"""
        if training and random.random() < self.epsilon:
            return random.choice(self.actions)
        
        q_values = [self.q_table[state][a] for a in self.actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        return random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, done):
        """更新Q值"""
        current_q = self.q_table[state][action]
        
        if done:
            target_q = reward
        else:
            max_next_q = max([self.q_table[next_state][a] for a in self.actions])
            target_q = reward + self.gamma * max_next_q
        
        self.q_table[state][action] = current_q + self.lr * (target_q - current_q)
    
    def decay_epsilon(self):
        """衰减epsilon值"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filename='snake_q_table.pkl'):
        """保存模型到文件"""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load(self, filename='snake_q_table.pkl'):
        """从文件加载模型"""
        try:
            with open(filename, 'rb') as f:
                loaded = pickle.load(f)
                self.q_table = defaultdict(lambda: defaultdict(float), loaded)
            return True
        except:
            return False


def train_agent(episodes=10000):
    """训练智能体"""
    print("=" * 70)
    print("Snake Q-Learning Training")
    print("=" * 70)
    
    env = SnakeEnvironment()
    agent = QLearningAgent(
        actions=env.actions,
        learning_rate=0.2,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995,
        epsilon_min=0.01
    )
    
    print(f"\nStarting training for {episodes} episodes...")
    print("Parameters: lr=0.2, gamma=0.95, epsilon=1.0->0.01\n")
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.get_action(state, training=True)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
        
        agent.episode_rewards.append(total_reward)
        agent.episode_scores.append(env.score)
        agent.episode_lengths.append(len(env.snake))
        agent.decay_epsilon()
        
        if (episode + 1) % 500 == 0:
            avg_reward = np.mean(agent.episode_rewards[-500:])
            avg_score = np.mean(agent.episode_scores[-500:])
            max_score = max(agent.episode_scores[-500:])
            avg_length = np.mean(agent.episode_lengths[-500:])
            print(f"Episode {episode+1:5d} | "
                  f"Avg Reward: {avg_reward:7.1f} | "
                  f"Avg Score: {avg_score:5.1f} | "
                  f"Max Score: {max_score:3.0f} | "
                  f"Avg Length: {avg_length:5.1f} | "
                  f"Epsilon: {agent.epsilon:.4f} | "
                  f"Q-States: {len(agent.q_table)}")
    
    # Save model
    agent.save()
    print(f"\nModel saved to snake_q_table.pkl")
    print(f"Q-Table size: {len(agent.q_table)} states")
    
    # 绘制训练曲线
    plot_results(agent)
    
    # 测试
    test_agent(env, agent)
    
    return agent

def plot_results(agent):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    window = 100
    
    # Reward curve
    if len(agent.episode_rewards) >= window:
        rewards_smooth = np.convolve(agent.episode_rewards, 
                                      np.ones(window)/window, mode='valid')
        axes[0, 0].plot(rewards_smooth, color='blue', linewidth=1.5)
    else:
        axes[0, 0].plot(agent.episode_rewards, color='blue', linewidth=1.5)
    axes[0, 0].set_xlabel('Episode', fontsize=12)
    axes[0, 0].set_ylabel('Average Reward', fontsize=12)
    axes[0, 0].set_title('Training Rewards', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Score curve
    if len(agent.episode_scores) >= window:
        scores_smooth = np.convolve(agent.episode_scores, 
                                     np.ones(window)/window, mode='valid')
        axes[0, 1].plot(scores_smooth, color='green', linewidth=1.5)
    else:
        axes[0, 1].plot(agent.episode_scores, color='green', linewidth=1.5)
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('Average Score', fontsize=12)
    axes[0, 1].set_title('Game Scores', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Snake length curve
    if len(agent.episode_lengths) >= window:
        lengths_smooth = np.convolve(agent.episode_lengths, 
                                      np.ones(window)/window, mode='valid')
        axes[1, 0].plot(lengths_smooth, color='orange', linewidth=1.5)
    else:
        axes[1, 0].plot(agent.episode_lengths, color='orange', linewidth=1.5)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('Average Length', fontsize=12)
    axes[1, 0].set_title('Snake Length', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Statistics
    stats_text = f"""
    Training Statistics:
    
    Total Episodes: {len(agent.episode_rewards)}
    Q-Table Size: {len(agent.q_table)} states
    
    Last 100 Episodes:
    - Avg Reward: {np.mean(agent.episode_rewards[-100:]):.1f}
    - Avg Score: {np.mean(agent.episode_scores[-100:]):.1f}
    - Max Score: {max(agent.episode_scores[-100:]):.0f}
    - Avg Length: {np.mean(agent.episode_lengths[-100:]):.1f}
    
    Best Performance:
    - Best Score: {max(agent.episode_scores):.0f}
    - Best Length: {max(agent.episode_lengths):.0f}
    """
    
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, 
                    verticalalignment='center', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    print("Training curves saved to training_results.png")
    plt.show()

def test_agent(env, agent, num_tests=20):
    """测试训练好的智能体"""
    print("\n" + "=" * 70)
    print(f"Testing Agent ({num_tests} runs)")
    print("=" * 70)
    
    scores = []
    lengths = []
    
    for test in range(num_tests):
        state = env.reset()
        done = False
        
        while not done:
            action = agent.get_action(state, training=False)
            next_state, reward, done = env.step(action)
            state = next_state
        
        scores.append(env.score)
        lengths.append(len(env.snake))
        print(f"Test {test+1:2d}: Score: {env.score:3d} | Length: {len(env.snake):3d} | Steps: {env.steps:4d}")
    
    print("\n" + "=" * 70)
    print("Test Results Summary")
    print("=" * 70)
    print(f"Average Score: {np.mean(scores):.1f}")
    print(f"Max Score: {max(scores)}")
    print(f"Min Score: {min(scores)}")
    print(f"Average Length: {np.mean(lengths):.1f}")
    print(f"Max Length: {max(lengths)}")
    print("=" * 70)

if __name__ == "__main__":
    agent = train_agent(episodes=10000)
