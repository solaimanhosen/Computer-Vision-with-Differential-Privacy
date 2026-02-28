import pandas as pd
import random
import csv
import torch
from model_trainer import ModelTrainer

random.seed(42)

values = 1

data = {
    'q': [0.00256] * values,
    'steps': [10000] * values,
}

args = pd.DataFrame(data)
num_of_runs = 1

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"model_outputs/cifar10_resnet18_non_private_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='resnet18',
		dataset='cifar10',
		args=args,
		learning_rate=0.1,
		pretrained=True,
		accountant='nonprivate',
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()
