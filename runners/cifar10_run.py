import pandas as pd
import random
import csv
import torch
from model_trainer import ModelTrainer

random.seed(42)

values = 5

data = {
    'sigma': [4, 5, 6, 8, 10],
    'delta': [1.00E-05] * values,
    'clip': [1] * values,
    'q': [0.01] * values,
    'steps': [10000] * values,
}

args = pd.DataFrame(data)
num_of_runs = 1

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"model_outputs/cifar10_gaussian_sigma2_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='cifar10_cnn',
		dataset='cifar10',
		args=args,
		pretrained=False,
		accountant='rdp'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()
