import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
import os

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from collections import deque
from typing import TYPE_CHECKING, Any

import gymnasium as gym

SEEDS = [ 893, 7739, 6546, 4389, 4330, 8586,  860, 6973, 2015,  942, 5265,
       9756, 7357, 7611, 7175, 7860, 5132, 1282, 8397, 4504, 5004, 3708,
       1826, 9267, 7815, 6439, 4024, 8227, 5454, 4434]

SEEDS2 = [893,4330,942,5265,7860,9267,4024,4434]

SEEDS_ADD = [7740,4331,2016,5133,3709,6440,5455]

EVAL_SEED = 1234


def trainingReport(scores:list,decisions:list,memory:list):
    #print learning progression
    plt.figure(figsize=(10,6))
    plt.plot(scores)
    # A bit hard to see the above plot, so lets smooth it (red)
    plt.plot(pd.Series(scores).rolling(100).mean())
    plt.title('Somatic DQN Training')
    plt.xlabel('# of episodes')
    plt.ylabel('score')
    plt.show()

    #print somatic decisions progression
    plt.figure(figsize=(10,6))
    plt.plot(decisions)
    plt.title('Somatic Decisions on Training')
    plt.xlabel('# of episodes')
    plt.ylabel('decisions')
    plt.show()

    #print somatic memory progression
    plt.figure(figsize=(10,6))
    plt.plot(memory)
    plt.title('Somatic Markers Memory on Training')
    plt.xlabel('# of episodes')
    plt.ylabel('markers on memory')
    plt.show()

def validationReport(number_validation_episodes, scores, success):
    print(f'Validation over {number_validation_episodes} episodes')
    
    print(f'Success rate: {success/number_validation_episodes*100:.2f}%')

    data = pd.DataFrame(np.array(scores))
    print(f'Score analysis:')
    print(data.describe())

    #print validation results
    plt.figure(figsize=(10,6))
    plt.plot(scores)
    # A bit hard to see the above plot, so lets smooth it (red)
    plt.title('Somatic DQN Validation (100 tries)')
    plt.xlabel('# of episodes')
    plt.ylabel('score')
    plt.show()




def smooth_data(data, window=100):
    """Aplica média móvel ao longo dos episódios para cada semente"""
    n_sementes, n_eps = data.shape
    smoothed_data = []
    for i in range(n_sementes):
        # Aplica a média móvel usando convolução (modo 'valid' reduz o tamanho do vetor)
        suave = np.convolve(data[i], np.ones(window)/window, mode='valid')
        smoothed_data.append(suave)
    return np.array(smoothed_data)


