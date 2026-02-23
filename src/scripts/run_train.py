import torch

from config import Parameters
from training.train import train, test
from utils.utils import get_datamodule, set_params_wrt_dataset, get_model

# Params
run_params = Parameters()

# Device
device = torch.device('cuda' if run_params.accelerator == 'gpu' and torch.cuda.is_available() else 'cpu')

# Data
dataModuleInstance, run_params = get_datamodule(run_params)
run_params = set_params_wrt_dataset(run_params, dataModuleInstance)

# Model
model = get_model(run_params)
model = model.to(device)

# Train
train(model, dataModuleInstance, run_params, device)

# Test
res_test = test(model, dataModuleInstance, device)
print("Test results: " + " | ".join(f"{k}: {v:.4f}" for k, v in res_test[0].items()))
