"""Download LIBERO demos one file at a time, keep only low-dim data, delete the HDF5.

Output: data/<suite>.npz with concatenated arrays
  obs     (N, D_obs) float32   proprio: ee_states(6) + gripper_states(2) + joint_states(7)
  actions (N, 7)     float32   OSC delta actions in [-1, 1]
  ep_start(E,)       int64     start index of each episode
  task_id (E,)       int64     task index within the suite
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "yifengzhu-hf/LIBERO-datasets"
OBS_KEYS = ["ee_states", "gripper_states", "joint_states"]


def extract(path):
    out = []
    with h5py.File(path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for k in demos:
            g = f["data"][k]
            obs = np.concatenate([g["obs"][o][()] for o in OBS_KEYS], axis=1)
            out.append((obs.astype(np.float32), g["actions"][()].astype(np.float32)))
    return out


def process(args):
    fname, cache = args
    p = hf_hub_download(REPO, fname, repo_type="dataset", cache_dir=cache)
    eps = extract(p)
    os.remove(os.path.realpath(p))  # free disk immediately
    print(f"done {fname}: {len(eps)} demos", flush=True)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--cache", default="/tmp/hf_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_files", type=int, default=0)
    a = ap.parse_args()

    files = sorted(
        x.path
        for x in HfApi().list_repo_tree(REPO, path_in_repo=a.suite, repo_type="dataset")
        if x.path.endswith(".hdf5")
    )
    if a.max_files:
        files = files[: a.max_files]

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(process, [(f, a.cache) for f in files]))

    obs, act, starts, tids, n = [], [], [], [], 0
    for tid, eps in enumerate(results):
        for o, ac in eps:
            starts.append(n)
            tids.append(tid)
            obs.append(o)
            act.append(ac)
            n += len(o)
    os.makedirs(a.out, exist_ok=True)
    np.savez(
        os.path.join(a.out, f"{a.suite}.npz"),
        obs=np.concatenate(obs),
        actions=np.concatenate(act),
        ep_start=np.array(starts),
        task_id=np.array(tids),
    )
    print(f"{a.suite}: {len(starts)} episodes, {n} steps")


if __name__ == "__main__":
    main()
