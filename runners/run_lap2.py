import pandas as pd
import math
import random
import csv
import time
from model_trainer import ModelTrainer
import torch
random.seed(42)
#number = 1000000
values = 1
data = {
    'epsilon': [1.172],#,2,2.5,3,3.5,4],
    'distortion':[0.01]*values,
    'delta':[1.00E-05]*values,
    'clip':[1]*values,
    'q':[0.01]*values,
    'k':[60000],
    'theta':[3.00E-05]*values,
    'steps':[200]*values,
    'lambda_max':[2000]*values,
    'gauss_dist':[0.01]*values,
    'bias':[1]*values,
    'b':[0.500021142],
}
args = pd.DataFrame(data)

epsilon_values = [0.065,0.171,0.284,0.596,0.757,0.921,0.962,1.172,1.606]
clip_values = [0.1,0.1,0.3,0.3,0.3,0.3,0.5,0.5,0.5]
theta_values     = [1.00E-05,5.00E-05,8.00E-05,8.00E-05,5.00E-05,6.00E-05,3.00E-05,3.00E-05,6.00E-05]; 
k_values = [60000,30000,10000,20000,40000,40000,50000,60000,40000];  
runs=[1,2,3,4,5]

csv_filename = "training_results_mnist.csv"
fieldnames = ['name', 'model', 'dataset', 'accuracy', 'predicted epsilon', 'steps',
              'sample_rate', 'delta', 'distortion', 'clip', 'k', 'theta', 'sigma', 'b','memory']

with open(csv_filename, mode='w', newline='') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    i=0
    for epsilon in epsilon_values:
        args['epsilon'] = [epsilon] * values
        args['clip'] = [clip_values[i]] * values
        clip= [clip_values[i]] * values  
        args['k'] = [k_values[i]] * values
        k= [k_values[i]] * values
        args['theta'] = [theta_values[i]] * values
        theta= [theta_values[i]] * values

        for run in runs:

                print(f"\n--- Starting new loop ---\n")
                model_name = f"mnist_plrv_k={k}_theta={theta}_run={run}"

                print(f"--> Training {model_name}")
                mt = ModelTrainer(name=model_name, model='custom', dataset='mnist', args=args, pretrained=False, accountant='laplace')
                mt.train()

                # Get and write metrics
                # metrics = mt.get_metrics()
                # writer.writerow(metrics)

                del mt
                torch.cuda.empty_cache()

        # for run in runs:

        #         print(f"\n--- Starting new loop ---\n")
        #         model_name = f"mnist_gaussian_epsilon={epsilon}_run={run}"

        #         print(f"--> Training {model_name}")
                
        #         mt = ModelTrainer(name=model_name, model='custom', dataset='mnist', args=args, pretrained=False, accountant='rdp')
        #         mt.train()

        #         # Get and write metrics
        #         # metrics = mt.get_metrics()
        #         # writer.writerow(metrics)

        #         del mt
        #         torch.cuda.empty_cache()
                
        # i+=1

# csv_filename = "training_results_fashion_mnist.csv"
# fieldnames = ['name', 'model', 'dataset', 'accuracy', 'predicted epsilon', 'steps',
#               'sample_rate', 'delta', 'distortion', 'clip', 'k', 'theta', 'sigma', 'b','memory']
              
              
# with open(csv_filename, mode='w', newline='') as csv_file:
#     writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
#     writer.writeheader()

#     i=0
#     for epsilon in epsilon_values:
#         args['epsilon'] = [epsilon] * values
#         args['clip'] = [clip_values[i]] * values
#         clip= [clip_values[i]] * values  
#         args['k'] = [k_values[i]] * values
#         k= [k_values[i]] * values
#         args['theta'] = [theta_values[i]] * values
#         theta= [theta_values[i]] * values
        
#         for run in runs:
        
#                 print(f"\n--- Starting new loop ---\n")
#                 model_name = f"fashion_mnist_plrv_k={k}_theta={theta}_run={run}"

#                 print(f"--> Training {model_name}")
#                 mt = ModelTrainer(name=model_name, model='custom', dataset='fmnist', args=args, pretrained=False, accountant='rdp_plrv')
#                 mt.train()

#                 # Get and write metrics
#                 # metrics = mt.get_metrics()
#                 # writer.writerow(metrics)

#                 del mt
#                 torch.cuda.empty_cache()
                
#         for run in runs:

#                 print(f"\n--- Starting new loop ---\n")
#                 model_name = f"fashion_mnist_gaussian_epsilon={epsilon}_run={run}"

#                 print(f"--> Training {model_name}")
                
#                 mt = ModelTrainer(name=model_name, model='custom', dataset='fmnist', args=args, pretrained=False, accountant='rdp')
#                 mt.train()

#                 # Get and write metrics
#                 # metrics = mt.get_metrics()
#                 # writer.writerow(metrics)

#                 del mt
#                 torch.cuda.empty_cache()
                
#         i+=1
