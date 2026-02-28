import pandas as pd
import random
import torch
from model_trainer import ModelTrainer

random.seed(42)

values = 6

data = {
    'epsilon': [10, 5, 3, 2, 1, 0.5],
    'delta': [1.00E-05] * values,
    'clip': [1.0] * values,
    'q': [0.001] * values,
    'steps': [20000] * values,
}

args = pd.DataFrame(data)
num_of_runs = 1

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"model_outputs/mobileNet_gaussian_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='convnext',
		dataset='tiny-imagenet',
		args=args,
		pretrained=True,
		accountant='rdp'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()
