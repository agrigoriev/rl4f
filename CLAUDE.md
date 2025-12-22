# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is the code repository for "Reinforcement Learning for Finance - A Python-Based Introduction" by Dr. Yves J. Hilpisch (O'Reilly). It contains Jupyter notebooks and Python modules implementing Deep Q-Learning algorithms for financial applications.

## Development Commands

```bash
# Package management (uses uv)
uv pip install <package>
uv pip list

# Run Jupyter notebooks
jupyter lab

# Create conda environment (alternative, uses TensorFlow 2.10)
conda env create -n rl4f_tf210 -f rl4f_tf210.yaml
```

## Architecture

The repository has parallel implementations in TensorFlow and PyTorch:

```
code/           # TensorFlow implementations
pytorch/        # PyTorch implementations (newer, faster)
```

### Core Modules

- **dqlagent.py / dqlagent_pytorch.py**: Deep Q-Learning agent with epsilon-greedy exploration, experience replay, and neural network Q-function approximation
- **finance.py**: Financial trading environment using historical price data from `https://certificate.tpq.io/rl4finance.csv`
- **simulation.py**: Monte Carlo simulation environment using mean-reverting Vasicek model
- **assetallocation.py**: Multi-asset portfolio allocation environment with Sharpe ratio optimization
- **bsm73.py**: Black-Scholes-Merton option pricing utilities

### Notebook Progression

Notebooks are numbered 01-09 covering progressive RL concepts:
- 01-02: Basic DQN with CartPole
- 03-06: Financial applications (trading, simulation)
- 07: Asset allocation
- 08: Actor-Critic methods (2ac, 3ac variants)
- 09: Advanced topics

### Key DQN Components

The DQLAgent class implements:
- **act()**: Epsilon-greedy action selection
- **replay()**: Experience replay training from memory buffer
- **learn()**: Episode loop with environment interaction
- **test()**: Evaluation with accuracy/performance metrics

For better performance, prefer PyTorch implementations which use:
- Vectorized batch operations
- Target networks for stability (DeepMind's DQN)
- Huber loss and gradient clipping

## Dependencies

- Python 3.13+
- gymnasium (RL environments)
- tensorflow or torch (deep learning)
- numpy, pandas, scipy, matplotlib
