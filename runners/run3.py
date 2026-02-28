
import pandas as pd
import torch

from model_trainer import ModelTrainer

csv_path = "./Noise Parameters - filtered_ayesha.csv"

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

values = len(df)

# Explicit conversions (recommended)
eps_col   = "eps_exact(delta=1e-5)"
clip_col  = "best_clip"
k_col     = "best_k"
theta_col = "best_theta"

data = {
    'epsilon': df[eps_col].astype(float).tolist(),
    'delta': [1.00E-05] * values,
    'clip': df[clip_col].astype(float).tolist(),
    'q': [0.01667] * values,
    'k': df[k_col].astype(int).tolist(),
    'theta': df[theta_col].astype(float).tolist(),
    'steps': [300] * values,
}

args = pd.DataFrame(data)
num_of_runs = 1

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"fmnist_gaussian2_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='custom',
		dataset='fmnist',
		args=args,
		pretrained=False,
		accountant='rdp'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()

# data reset for PLRVO run
# data = {
#     'epsilon': df[eps_col].astype(float).tolist(),
#     'delta': [1.00E-05] * values,
#     'clip': df[clip_col].astype(float).tolist(),
#     'q': [0.00256] * values,
#     'k': df[k_col].astype(int).tolist(),
#     'theta': df[theta_col].astype(float).tolist(),
#     'steps': [1954] * values,
# }

# args = pd.DataFrame(data)
# num_of_runs = 1

 # PLRVO runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"fmnist_plrv2_run={run}"

	print(f"--> Training {model_name}")
	mt = ModelTrainer(
		name=model_name,
		model='custom',
		dataset='fmnist',
		args=args,
		pretrained=False,
		accountant='rdp_plrv'
	)
	mt.train()

	del mt
	torch.cuda.empty_cache()
