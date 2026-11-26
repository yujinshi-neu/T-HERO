import pandas as pd


import h5py

import torch

from torch.utils.data import Dataset


class WSI_Dataset(Dataset):
    def __init__(self, dataset_info_csv_path, group):
        assert group in ["train", "val", "test"], "group must be in [train,val,test]"
        self.dataset_info_csv_path = dataset_info_csv_path
        self.dataset_df = pd.read_csv(self.dataset_info_csv_path)
        path_column = group + "_slide_path"
        label_column = group + "_label"
        if (self.dataset_df[path_column].isna() != self.dataset_df[label_column].isna()).any():
            raise ValueError(f"Each {group} slide path must have a matching label.")
        rows = self.dataset_df.dropna(subset=[path_column, label_column])
        self.slide_path_list = rows[path_column].to_list()
        self.labels_list = rows[label_column].to_list()

    def __len__(self):
        return len(self.slide_path_list)

    def __getitem__(self, idx):

        slide_path = self.slide_path_list[idx]
        label = int(self.labels_list[idx])
        label = torch.tensor(label)

        if slide_path.endswith(".h5"):
            with h5py.File(slide_path, "r") as h5_file:
                feat = h5_file["features"][:]
                feat = torch.from_numpy(feat)
        else:
            feat = torch.load(slide_path, map_location="cpu")

            if isinstance(feat, dict):
                if "feats" in feat:
                    feat = feat["feats"]
                elif "features" in feat:
                    feat = feat["features"]
                else:
                    raise ValueError(
                        f"Unknown dict format in {slide_path}, keys: {list(feat.keys())}"
                    )
        if len(feat.shape) == 3:
            feat = feat.squeeze(0)
        return feat, label

    def is_None_Dataset(self):
        return self.__len__() == 0

    def is_with_labels(self):
        return len(self.labels_list) != 0

    def get_balanced_sampler(self, replacement=True):
        from collections import Counter
        from torch.utils.data import WeightedRandomSampler

        label_counts = Counter(self.labels_list)
        weights = [1.0 / label_counts[label] for label in self.labels_list]
        num_samples = len(self.labels_list)

        sampler = WeightedRandomSampler(
            weights=weights, num_samples=num_samples, replacement=replacement
        )
        return sampler
