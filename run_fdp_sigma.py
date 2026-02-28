
import pandas as pd
import torch

from model_trainer import ModelTrainer

# csv_path = "mnist_noise_sigma_calibration.csv"
csv_path = "data/mnist_noise_sigma_calibration_wo_delta.csv"

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

values = len(df)

# # Explicit conversions (recommended)
sigma = "sigma_fdp_envelope"

data = {
    'delta': [1.00E-05] * values,
    'clip': [1] * values,
    'q': [0.01] * values,
    'steps': [300] * values,
    'sigma': df[sigma].astype(float).tolist(),
}
args = pd.DataFrame(data)
num_of_runs = 3

# Gaussian runs
for run in range(num_of_runs):
	print("\n--- Starting new loop ---\n")

	model_name = f"model_outputs/f-dp2_mnist_gaussian_run={run}"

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

print("\nAll runs completed successfully.\n")
