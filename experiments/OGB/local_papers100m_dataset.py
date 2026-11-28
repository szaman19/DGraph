# Copyright (c) 2014-2024, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# Written by the LBANN Research Team (B. Van Essen, et al.) listed in
# the CONTRIBUTORS file. See the top-level LICENSE file for details.
#
# LLNL-CODE-697807.
# All rights reserved.
#
# This file is part of LBANN: Livermore Big Artificial Neural Network
# Toolkit. For details, see http://software.llnl.gov/LBANN or
# https://github.com/LBANN and https://github.com/LLNL/LBANN.
#
# SPDX-License-Identifier: (Apache-2.0)
"""
Drop-in substitute for ``ogb.nodeproppred.NodePropPredDataset('ogbn-papers100M')``
that reads from a pre-fetched DGL graphbolt archive instead of downloading and
parsing OGB's raw npz from snap.stanford.edu.
"""
import os
import numpy as np
import torch


class LocalPapers100MDataset:
    def __init__(self, extract_dir: str, converted_dir: str):
        data_dir = os.path.join(extract_dir, "preprocessed", "data")
        set_dir = os.path.join(extract_dir, "preprocessed", "set")

        self._node_feat_path = os.path.join(data_dir, "node-feat.npy")
        self._node_label_path = os.path.join(data_dir, "node-label.npy")
        self._edge_index_path = os.path.join(converted_dir, "edge_index.pt")

        for p in (self._node_feat_path, self._node_label_path, self._edge_index_path):
            assert os.path.exists(p), f"Missing required file: {p}"

        self._train_idx = np.load(os.path.join(set_dir, "train_node.npy")).astype(
            np.int64
        )
        self._valid_idx = np.load(os.path.join(set_dir, "valid_node.npy")).astype(
            np.int64
        )
        self._test_idx = np.load(os.path.join(set_dir, "test_node.npy")).astype(
            np.int64
        )

    def __getitem__(self, idx):
        assert idx == 0
        # mmap: only the pages a rank's fancy-indexing slice touches get paged
        # in, so sharded (world_size > 1) runs never materialize the full
        # 56GB feature array on a single rank.
        node_feat = np.load(self._node_feat_path, mmap_mode="r")
        labels = np.load(self._node_label_path, mmap_mode="r")
        edge_index = torch.load(self._edge_index_path, weights_only=True).numpy()

        labels = np.asarray(labels)
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)

        graph_data = {
            "num_nodes": node_feat.shape[0],
            "node_feat": node_feat,
            "edge_index": edge_index,
        }
        return graph_data, labels

    def get_idx_split(self):
        return {
            "train": self._train_idx,
            "valid": self._valid_idx,
            "test": self._test_idx,
        }
