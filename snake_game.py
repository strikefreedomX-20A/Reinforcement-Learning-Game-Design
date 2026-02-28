#!/usr/bin/env python
# -*- coding: utf-8 -*-


import numpy as np
import pygame
import pickle
from collections import defaultdict, deque
import random

# 游戏配置
CELL_SIZE = 30
GRID_WIDTH = 20
GRID_HEIGHT = 20
WINDOW_WIDTH = GRID_WIDTH * CELL_SIZE
WINDOW_HEIGHT = GRID_HEIGHT * CELL_SIZE + 60

# 颜色定义
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
DARK_GREEN = (0, 200, 0)
YELLOW = (255, 255, 0)

# 方向定义
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

class SnakeEnvironment:
    """贪吃蛇游戏环境"""
    
    def __init__(self):
        self.width = GRID_WIDTH
        self.height = GRID_HEIGHT
        self.actions = [UP, DOWN, LEFT, RIGHT]
        self.action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
        self.reset()
    
    def reset(self):
        """重置游戏状态"""
        # 蛇的初始位置（中心位置，长度为3）
        center_x, center_y = self.width // 2, self.height // 2
        self.snake = deque([
            (center_x, center_y),
            (center_x, center_y + 1),
            (center_x, center_y + 2)
        ])
        self.direction = UP
        
        # 生成食物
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
        """获取当前状态（优化的特征表示）"""
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        # 1. 危险检测（8个方向）
        dangers = []
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            next_pos = (head_x + dx, head_y + dy)
            is_danger = (
                next_pos[0] < 0 or next_pos[0] >= self.width or
                next_pos[1] < 0 or next_pos[1] >= self.height or
                next_pos in self.snake
            )
            dangers.append(1 if is_danger else 0)
        
        # 2. 食物方向
        food_dir_x = 1 if food_x > head_x else (-1 if food_x < head_x else 0)
        food_dir_y = 1 if food_y > head_y else (-1 if food_y < head_y else 0)
        
        # 3. 当前移动方向
        dir_up = 1 if self.direction == UP else 0
        dir_down = 1 if self.direction == DOWN else 0
        dir_left = 1 if self.direction == LEFT else 0
        dir_right = 1 if self.direction == RIGHT else 0
        
        # 4. 蛇的长度分类
        length_category = min(len(self.snake) // 5, 10)
        
        return (tuple(dangers), food_dir_x, food_dir_y, 
                dir_up, dir_down, dir_left, dir_right, length_category)
    
    def step(self, action):
        """执行一个动作"""
        self.steps += 1
        self.steps_since_food += 1
        
        # 防止反向移动
        if (action == UP and self.direction == DOWN) or \
           (action == DOWN and self.direction == UP) or \
           (action == LEFT and self.direction == RIGHT) or \
           (action == RIGHT and self.direction == LEFT):
            action = self.direction
        
        self.direction = action
        
        # 计算新的头部位置
        head_x, head_y = self.snake[0]
        if action == UP:
            new_head = (head_x, head_y - 1)
        elif action == DOWN:
            new_head = (head_x, head_y + 1)
        elif action == LEFT:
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
                reward = 1  # 靠近食物
            else:
                reward = -1  # 远离食物
        
        # 超时判定（太久没吃到食物）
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

class SnakeGame:
    """游戏主类"""
    
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake Game - Q-Learning AI")
        self.clock = pygame.time.Clock()
        
        # 使用默认字体
        try:
            self.font = pygame.font.SysFont('arial', 24)
            self.large_font = pygame.font.SysFont('arial', 36)
        except:
            self.font = pygame.font.Font(None, 24)
            self.large_font = pygame.font.Font(None, 36)
        
        self.env = SnakeEnvironment()
        self.agent = QLearningAgent(self.env.actions)
        
        self.training = False
        self.demo = False
        self.current_episode = 0
    
    def draw(self):
        """绘制游戏画面"""
        self.screen.fill(BLACK)
        
        # 绘制网格
        for x in range(0, WINDOW_WIDTH, CELL_SIZE):
            pygame.draw.line(self.screen, (40, 40, 40), (x, 0), (x, WINDOW_HEIGHT - 60))
        for y in range(0, WINDOW_HEIGHT - 60, CELL_SIZE):
            pygame.draw.line(self.screen, (40, 40, 40), (0, y), (WINDOW_WIDTH, y))
        
        # 绘制食物
        food_x, food_y = self.env.food
        pygame.draw.rect(self.screen, RED, 
                        (food_x * CELL_SIZE + 2, food_y * CELL_SIZE + 2, 
                         CELL_SIZE - 4, CELL_SIZE - 4))
        
        # 绘制蛇
        for i, (x, y) in enumerate(self.env.snake):
            color = YELLOW if i == 0 else GREEN
            pygame.draw.rect(self.screen, color,
                           (x * CELL_SIZE + 2, y * CELL_SIZE + 2,
                            CELL_SIZE - 4, CELL_SIZE - 4))
        
        # 显示信息（英文显示，避免乱码）
        info_y = WINDOW_HEIGHT - 50
        texts = [
            f"Score: {self.env.score}",
            f"Length: {len(self.env.snake)}",
            f"Epsilon: {self.agent.epsilon:.3f}",
            f"Episode: {self.current_episode}"
        ]
        
        for i, text in enumerate(texts):
            surface = self.font.render(text, True, WHITE)
            self.screen.blit(surface, (10 + i * 150, info_y))
        
        # 控制提示（英文显示，避免乱码）
        hint = "T:Train | D:Demo | R:Reset | ESC:Stop"
        hint_surface = self.font.render(hint, True, YELLOW)
        self.screen.blit(hint_surface, (10, info_y + 25))
        
        pygame.display.flip()
    
    def train(self, episodes=2000):
        """训练智能体"""
        self.training = True
        
        for ep in range(episodes):
            self.current_episode = ep + 1
            state = self.env.reset()
            done = False
            total_reward = 0
            
            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                
                action = self.agent.get_action(state, training=True)
                next_state, reward, done = self.env.step(action)
                self.agent.update(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                
                if ep % 20 == 0:
                    self.draw()
                    self.clock.tick(60)
            
            self.agent.episode_rewards.append(total_reward)
            self.agent.episode_scores.append(self.env.score)
            self.agent.episode_lengths.append(len(self.env.snake))
            self.agent.decay_epsilon()
            
            if (ep + 1) % 100 == 0:
                avg_reward = np.mean(self.agent.episode_rewards[-100:])
                avg_score = np.mean(self.agent.episode_scores[-100:])
                max_score = max(self.agent.episode_scores[-100:])
                avg_length = np.mean(self.agent.episode_lengths[-100:])
                print(f"Episode {ep+1:4d} | "
                      f"Avg Reward: {avg_reward:7.1f} | "
                      f"Avg Score: {avg_score:5.1f} | "
                      f"Max Score: {max_score:3.0f} | "
                      f"Avg Length: {avg_length:5.1f} | "
                      f"Epsilon: {self.agent.epsilon:.3f}")
        
        self.agent.save()
        self.training = False
        print("Training complete!")
    
    def demo_mode(self):
        """演示模式"""
        self.demo = True
        state = self.env.reset()
        done = False
        
        while not done and self.demo:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.demo = False
                    return True
            
            action = self.agent.get_action(state, training=False)
            next_state, reward, done = self.env.step(action)
            state = next_state
            
            self.draw()
            self.clock.tick(15)
        
        self.demo = False
        return True
    
    def run(self):
        """主循环"""
        running = True
        self.agent.load()
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_t:
                        self.train(episodes=2000)
                    elif event.key == pygame.K_d:
                        if not self.demo_mode():
                            running = False
                    elif event.key == pygame.K_r:
                        self.env.reset()
            
            self.draw()
            self.clock.tick(60)
        
        pygame.quit()

if __name__ == "__main__":
    game = SnakeGame()
    game.run()
