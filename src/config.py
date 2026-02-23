import os
from pathlib import Path
import yaml


class Parameters:
    def __init__(self):
        project_dir = Path(__file__).resolve().parents[1]

        # Trainer parameters
        self.accelerator = 'gpu'
        self.log_every_n_steps = 300
        self.max_epochs = 100
        self.enable_progress_bar = True
        self.check_val_every_n_epoch = 3
        self.node_features = 23
        self.time_series_step = 4

        # Datasets
        self.dataset_name = 'METR-LA'  # ['PV', 'wind', 'METR-LA', 'Electricity', 'solar']
        self.dataset_path = os.path.join(project_dir,
                                         'data',
                                         'Generated_time_series_output_31_with_weigth_multivariate_and_time.json')

        # Model parameters
        self.conv_layers = [[32, 32], [32, 16], [16, 8]]
        self.dgm_layers = [[32, 16, 4], [36, 16, 4], []]
        self.fc_layers = [8, 8, 3]
        self.pre_fc = [-1, 32]
        self.emb_dim = 64
        self.gfun = 'gcn'
        self.ffun = 'gcn1d'  # 'gcn', 'gat', None, 'mlp', 'knn'
        self.k = 5
        self.pooling = 'add'
        self.distance = 'euclidean'
        self.dgm_mode = 'moe'

        self.dropout = 0.0
        self.lr = 1e-3
        self.test_eval = 10
        self.model = 'dgm_gcn'  # 'dgm_gcn', 'dgm_gat', 'gcn', 'gat', 'mlp'

        self.early_stop_callback_flag = False
        self.early_stop_patience = 4

        self.lags = 24
        self.prediction_window = 24
        self.batch_size = 128
        self.num_nodes = 31
        self.logging = False
        self.save_ckpts = False
        self.save_logs = True
        self.chkpt_dir = ''
        self.reproducible = True
        self.seed = 42

    def to_yaml(self, path: str):
        with open(path, 'w') as f:
            yaml.dump(vars(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> 'Parameters':
        instance = cls()
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        for key, value in data.items():
            setattr(instance, key, value)
        return instance
