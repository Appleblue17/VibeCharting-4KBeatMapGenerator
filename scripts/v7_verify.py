import sys, numpy as np, torch
sys.path.insert(0, "/root/vc4k/repo_v7/src")
from vc4k.v5.conditioning import StyleConditioner
c = torch.load("/root/vc4k/repo_v7/out/smoke_v7.pt", map_location="cpu", weights_only=False)
print("checkpoint step", c.get("step"), "config style_dims", c.get("config", {}).get("style_dims"))
print("unknown shape", tuple(c["state_dict"]["style_conditioner.unknown"].shape))
print("value dims", len([k for k in c["state_dict"] if k.startswith("style_conditioner.value.") and k.endswith(".weight")]))
print("params", sum(v.numel() for v in c["state_dict"].values()))
d = np.load("/root/vc4k/repo_v7/v7_targets.npz")
print("target files", d.files)
print("msd", d["msd"].shape, "hold", d["hold"].shape, "hold range", float(d["hold"].min()), float(d["hold"].max()))
print("song0", d["songs"][0], "style8", np.concatenate([d["msd"][0,1:], d["hold"][0:1]]))
# simulate v7 independent mask + 20% all-blank
g = torch.Generator().manual_seed(0)
N = 200000
kept = []
blank = 0
for _ in range(N):
    keep = (torch.rand(8, generator=g) >= 0.25).float()
    if torch.rand(1, generator=g).item() < 0.2:
        keep.zero_()
    kept.append(float(keep.sum()))
    if keep.sum() == 0: blank += 1
print("all-blank rate", blank / N, "mean kept", float(np.mean(kept)))
