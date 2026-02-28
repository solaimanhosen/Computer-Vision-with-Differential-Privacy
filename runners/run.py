import pandas as pd
import random
import csv
import torch
from model_trainer import ModelTrainer

random.seed(42)

values = 5
# data = {
#     'epsilon': [1],
#     'distortion': [0.01] * values,
#     'delta': [1.00E-05] * values,
#     'clip': [1] * values,
#     'q': [0.01] * values,
#     'k': [60000],
#     'theta': [3.00E-05] * values,
#     'steps': [200] * values,
#     'lambda_max': [2000] * values,
#     'gauss_dist': [0.01] * values,
#     'bias': [1] * values,
#     'b': [0.85696542263031] * values,
# }

data = {
    'epsilon': [0.5, 1, 2, 3, 5],
    'delta': [1.00E-05] * values,
    'clip': [1] * values,
    'q': [0.01] * values,
    'steps': [300] * values,
}

args = pd.DataFrame(data)
num_of_runs = 1

# Lap2 runs
# for run in runs:
# 	print("\n--- Starting new loop ---\n")

# 	model_name = (
# 		f"mnist_lap2_b={data['b'][0]}_c={data['clip'][0]}_run={run}"
# 	)

# 	print(f"--> Training {model_name}")
# 	mt = ModelTrainer(
# 		name=model_name,
# 		model='custom',
# 		dataset='mnist',
# 		args=args,
# 		pretrained=False,
# 		accountant='laplace'
# 	)
# 	mt.train()

# 	del mt
# 	torch.cuda.empty_cache()

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"model_outputs/cifar10_gaussian_run={run}"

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
