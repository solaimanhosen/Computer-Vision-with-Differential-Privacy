import pandas as pd
import torch

from model_trainer import ModelTrainer

csv_path = "./Noise Parameters - Ayesha Parameters.csv"

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

values = len(df)

# Explicit conversions (recommended)
eps_col   = "epsilon"
clip_col  = "clip"
k_col     = "k"
theta_col = "theta"
q_col = "sample_rate"
steps_col = "steps"

data = {
    'epsilon': df[eps_col].astype(float).tolist(),
    'delta': [1.00E-05] * values,
    'clip': [1.00] * values,
    'q': df[q_col].astype(float).tolist(),
    'k': df[k_col].astype(int).tolist(),
    'theta': df[theta_col].astype(float).tolist(),
    'steps': df[steps_col].astype(int).tolist(),
}

args = pd.DataFrame(data)
num_of_runs = 3

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"mnist_gaussian_ayesha_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='custom',
		dataset='mnist',
		args=args,
		pretrained=False,
		accountant='rdp'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()

# reset data for PLRVO runs
data = {
    'epsilon': df[eps_col].astype(float).tolist(),
    'delta': [1.00E-05] * values,
    'clip': df[clip_col].astype(float).tolist(),
    'q': df[q_col].astype(float).tolist(),
    'k': df[k_col].astype(int).tolist(),
    'theta': df[theta_col].astype(float).tolist(),
    'steps': df[steps_col].astype(int).tolist(),
}

args = pd.DataFrame(data)
num_of_runs = 3

# PLRVO runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"mnist_plrv_ayesharun={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='custom',
		dataset='mnist',
		args=args,
		pretrained=False,
		accountant='rdp_plrv'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()
