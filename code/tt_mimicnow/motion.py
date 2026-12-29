"""An in-memory reference-motion store with the attributes upstream code reads from mimicnow/motion.py:MotionLib.

Upstream's MotionLib loads the prepared BONES-SEED store onto a CUDA device (motion.py:24-65). This port has no
BONES-SEED (gated; not downloaded) and no CUDA, so the store is built from arrays: (frames, 76) float32 rows in the
upstream layout (motion.py:3-6: pelvis position 3, rotation matrix 9 row-major, world linear and angular velocity
3 + 3, joint positions 29, joint velocities 29), clips back to back. ``goal`` and ``future_frames`` are the same
arithmetic as upstream (motion.py:78-94), so upstream's screen_clips and MDP accept this object unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

from .arch import STATE_WIDTH
from .rotations import mat_to_6d, yaw_mat

BIN_FRAMES = 50  # motion.py:20


class MotionStore:
    def __init__(self, states: np.ndarray, lengths: list[int], names: list[str], kin=None, device="cpu"):
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != STATE_WIDTH or states.shape[0] != sum(lengths):
            raise ValueError("motion state layout mismatch")
        if min(lengths) < 2:
            raise ValueError("every clip needs at least two frames")
        self.device, self.kin = device, kin
        self.num_frames = len(states)
        self.states = torch.from_numpy(states.copy()).to(device)
        self.root_p = self.states[:, :3]
        self.root_R = self.states[:, 3:12].reshape(-1, 3, 3)
        self.root_v, self.root_w = self.states[:, 12:15], self.states[:, 15:18]
        self.q, self.qd = self.states[:, 18:47], self.states[:, 47:76]
        self.names = list(names)
        starts = np.cumsum([0] + list(lengths[:-1])).tolist()
        self.clip_len = torch.tensor(lengths, device=device, dtype=torch.int64)
        self.clip_start = torch.tensor(starts, device=device, dtype=torch.int64)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.clip_id = torch.from_numpy(np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)).to(device)
        bins, bin_starts = [], []  # 1 s bins as motion.py:53-65
        frame_bins = np.empty(self.num_frames, dtype=np.int64)
        for clip, (start, length) in enumerate(zip(starts, lengths)):
            for local in range(0, length - 1, BIN_FRAMES):
                frame_bins[start + local:start + min(local + BIN_FRAMES, length)] = len(bins)
                bins.append(clip)
                bin_starts.append(start + local)
            frame_bins[start + length - 1] = len(bins) - 1
        self.frame_bin = torch.from_numpy(frame_bins).to(device)
        self.bin_clip = torch.tensor(bins, device=device, dtype=torch.int64)
        self.bin_start = torch.tensor(bin_starts, device=device, dtype=torch.int64)
        self.num_bins = len(bins)

    def ref_state(self, f: torch.Tensor):  # motion.py:71-72
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def reference_bodies(self, frames):  # motion.py:74-76
        return self.kin.forward(*self.ref_state(frames))

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:  # motion.py:78-82
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f, K):  # motion.py:84-94
        fut = self.future_frames(f, K)
        Ht = yaw_mat(self.root_R[f]).transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        ref_R = self.root_R[fut]
        rot = mat_to_6d(Ht @ ref_R)
        local_v = (ref_R.transpose(-1, -2) @ self.root_v[fut].unsqueeze(-1)).squeeze(-1)
        local_w = (ref_R.transpose(-1, -2) @ self.root_w[fut].unsqueeze(-1)).squeeze(-1)
        return torch.cat((dp, rot, local_v, local_w, self.q[fut], self.qd[fut] * .1), -1).reshape(f.shape[0], -1)
