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
import pytest


def test_import_core_dgraph():
    from DGraph import Communicator
    from DGraph.Communicator import Communicator as CommunicatorDirect
    from DGraph.distributed import HaloExchange, build_communication_pattern

    assert Communicator is CommunicatorDirect
    assert HaloExchange is not None
    assert build_communication_pattern is not None


def test_import_nvshmem_p2p():
    pytest.importorskip("torch_nvshmem_p2p")
    import torch
    import torch_nvshmem_p2p

    assert torch is not None and torch_nvshmem_p2p is not None
