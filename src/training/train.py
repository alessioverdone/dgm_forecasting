import torch
import numpy as np
from collections import defaultdict


def train(model, dataModuleInstance, run_params, device):
    optimizer, scheduler = model.configure_optimizers()
    model.optimizer = optimizer

    dataModuleInstance.setup('fit')

    early_stop_counter = 0
    early_stop_best = float('inf')

    for epoch in range(run_params.max_epochs):
        model.train()
        train_metrics_accum = defaultdict(list)

        for batch_idx, batch in enumerate(dataModuleInstance.train_dataloader()):
            batch = batch.to(device)
            metrics = model.training_step(batch, batch_idx)
            for k, v in metrics.items():
                train_metrics_accum[k].append(v)

        avg_train = {k: float(np.mean(v)) for k, v in train_metrics_accum.items()}

        if run_params.enable_progress_bar:
            print(f"Epoch {epoch + 1}/{run_params.max_epochs} | " +
                  " | ".join(f"{k}: {v:.4f}" for k, v in avg_train.items()))

        if (epoch + 1) % run_params.check_val_every_n_epoch == 0:
            avg_val = validate(model, dataModuleInstance, device)
            model.on_validation_epoch_end(avg_val)
            scheduler.step(avg_val['val_mse'])

            if run_params.enable_progress_bar:
                print("  Val | " + " | ".join(f"{k}: {v:.4f}" for k, v in avg_val.items()))

            if run_params.early_stop_callback_flag:
                if avg_val['val_mse'] < early_stop_best:
                    early_stop_best = avg_val['val_mse']
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1
                    if early_stop_counter >= run_params.early_stop_patience:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break


def validate(model, dataModuleInstance, device):
    model.eval()
    val_metrics_accum = defaultdict(list)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataModuleInstance.val_dataloader()):
            batch = batch.to(device)
            metrics = model.validation_step(batch, batch_idx)
            for k, v in metrics.items():
                val_metrics_accum[k].append(v)

    return {k: float(np.mean(v)) for k, v in val_metrics_accum.items()}


def test(model, dataModuleInstance, device):
    dataModuleInstance.setup('test')
    model.eval()
    test_metrics_accum = defaultdict(list)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataModuleInstance.test_dataloader()):
            batch = batch.to(device)
            metrics = model.test_step(batch, batch_idx)
            for k, v in metrics.items():
                test_metrics_accum[k].append(v)

    avg_test = {k: float(np.mean(v)) for k, v in test_metrics_accum.items()}
    return [avg_test]