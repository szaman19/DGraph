# Copyright (c) 2014-2025, Lawrence Livermore National Security, LLC.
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
"""Fetches only the connectivity (edges/labels/splits/meta) of the MAG240M
dataset, skipping the ~187GB node_feat.npy paper-feature matrix entirely.

The upstream ogb.lsc.MAG240MDataset downloader has no option to do this: it
always pulls the whole mag240m_kddcup2021.zip (~180GB). That zip is hosted on
S3 via CloudFront, which supports HTTP Range requests, so we use `remotezip`
to read only the central directory plus the specific small members we need,
never touching node_feat.npy's ~187GB byte range.

We pre-populate MAG240MDataset's expected directory layout (`<root>/
mag240m_kddcup2021/...`) with exactly those members. MAG240MDataset.download()
only triggers a real download when that directory doesn't already exist, so
once this script has run, `MAG240MDataset(root=data_dir)` loads meta.pt /
split_dict.pt normally and never contacts the network.

Anything that isn't fetched here (node_feat.npy, node_year.npy) must not be
accessed by downstream code -- DGraph_MAG240M_Dataset uses synthetic
embeddings instead of real paper features for exactly this reason.
"""
import os
import os.path as osp

import fire
from remotezip import RemoteZip

URL = "https://dgl-data.s3-accelerate.amazonaws.com/dataset/OGB-LSC/mag240m_kddcup2021.zip"

# Everything needed to reconstruct graph connectivity, labels, and splits --
# deliberately excludes processed/paper/node_feat.npy (~187GB) and
# processed/paper/node_year.npy (unused by this codebase).
MEMBERS = [
    "mag240m_kddcup2021/meta.pt",
    "mag240m_kddcup2021/split_dict.pt",
    "mag240m_kddcup2021/RELEASE_v1.txt",
    "mag240m_kddcup2021/processed/paper/node_label.npy",
    "mag240m_kddcup2021/processed/paper___cites___paper/edge_index.npy",
    "mag240m_kddcup2021/processed/author___writes___paper/edge_index.npy",
    "mag240m_kddcup2021/processed/author___affiliated_with___institution/edge_index.npy",
]


def main(data_dir: str = "lsc_datasets/data/MAG240M") -> None:
    cur_dir = osp.dirname(osp.abspath(__file__))
    if not osp.isabs(data_dir):
        data_dir = osp.join(cur_dir, data_dir)
    dataset_dir = osp.join(data_dir, "mag240m_kddcup2021")

    os.makedirs(data_dir, exist_ok=True)

    print(f"[download_connectivity] connecting to {URL}")
    with RemoteZip(URL) as zf:
        sizes = {i.filename: i.file_size for i in zf.infolist() if i.filename in MEMBERS}
        missing = [m for m in MEMBERS if m not in sizes]
        if missing:
            raise RuntimeError(f"members not found in zip: {missing}")

        total_bytes = sum(sizes.values())
        print(
            f"[download_connectivity] fetching {len(MEMBERS)} members, "
            f"{total_bytes / 1e9:.2f} GB total (node_feat.npy excluded)"
        )
        for i, member in enumerate(MEMBERS, 1):
            dest = osp.join(data_dir, member)
            os.makedirs(osp.dirname(dest), exist_ok=True)
            expected_size = sizes[member]
            # Only trust an existing file if its size exactly matches the zip's
            # record -- a killed/interrupted prior run leaves a truncated file
            # that plain existence-checking would wrongly treat as complete.
            if osp.exists(dest) and osp.getsize(dest) == expected_size:
                print(f"[download_connectivity] ({i}/{len(MEMBERS)}) {member} complete, skip")
                continue
            if osp.exists(dest):
                print(
                    f"[download_connectivity] ({i}/{len(MEMBERS)}) {member} incomplete "
                    f"({osp.getsize(dest)} / {expected_size} bytes), re-fetching"
                )
            print(
                f"[download_connectivity] ({i}/{len(MEMBERS)}) fetching {member} "
                f"({expected_size / 1e9:.2f} GB)"
            )
            with zf.open(member) as src, open(dest, "wb") as dst:
                written = 0
                while True:
                    chunk = src.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    written += len(chunk)
            if written != expected_size:
                raise RuntimeError(
                    f"{member}: wrote {written} bytes, expected {expected_size}"
                )

    print(f"[download_connectivity] done. Data at {dataset_dir}")


if __name__ == "__main__":
    fire.Fire(main)
