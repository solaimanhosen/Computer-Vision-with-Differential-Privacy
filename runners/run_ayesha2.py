import pandas as pd
import torch

from model_trainer import ModelTrainer

csv_path = "./Noise Parameters - Ayesha Parameters2.csv"

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

# print(df)

values = len(df)

# Explicit conversions (recommended)
eps_col   = "epsilon"
clip_col  = "clip"
q_col = "sample_rate"
steps_col = "steps"

data = {
    'epsilon': df[eps_col].astype(float).tolist(),
    'delta': [1.00E-05] * values,
    'clip': df[clip_col].astype(float).tolist(),
    'q': df[q_col].astype(float).tolist(),
    'steps': df[steps_col].astype(int).tolist(),
}

args = pd.DataFrame(data)
num_of_runs = 1

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"mnist_gaussian_ayesha2_run={run}"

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
