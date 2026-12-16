"""
Shared building blocks for the uplink-proxy test-time adaptation (TTA) experiments.

Everything here REUSES the authors' CSI-4CAST code (their src/ folder) without modifying it:
  - their model (loaded from the published checkpoint via safe_load),
  - their data loader (called a second time with is_U2D=False to get the FUTURE UPLINK),
  - their normalisation statistics and noise generator.

Key facts this file relies on (checked by reading the authors' code, 2026-11-25):
  * Data per scenario folder: H_U_hist (past UL), H_D_pred (future DL), H_U_pred (future UL),
    each complex64 with shape [N, 32 antennas, T, 300 subcarriers].
  * normalize_input() scales hist and target with the SAME FDD statistics, so the future
    UL can be scaled exactly like the future DL.
  * The model works per antenna: input [B*32, 16, 600] real (300 subcarriers x re/im).
  * The model's internal batch_normalizer uses ONE mean/std over the WHOLE batch, so outputs
    depend on batch grouping. The published test feeds one sample (32 antennas) at a time;
    we always do the same.
  * That normaliser sits BEFORE the Adaptive Re-weighting Layers (ARL), and the denoiser before
    it is frozen, so its mean/std are constants w.r.t. everything we adapt. We can therefore
    compute them once per sample and process the 32 antennas in small chunks with IDENTICAL
    gradients - which is what makes gradients fit in 4 GB of GPU memory.
"""
import copy
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

from fdd_freqmap.paths import CKPT_DIR, CSI4CAST_ROOT, PROJECT_ROOT, RESULTS_DIR  # noqa: E402,F401

if str(CSI4CAST_ROOT) not in sys.path:
    sys.path.insert(0, str(CSI4CAST_ROOT))
os.chdir(CSI4CAST_ROOT)  # the authors' code uses paths relative to their repo root (data, weights, stats)

from fdd_freqmap import safe_load  # noqa: E402,F401  (allowlists the checkpoint's 7 settings classes)
from src.cp.models.common.normalizer import batch_denormalize, batch_normalizer  # noqa: E402
from src.noise.noise import gen_vanilla_noise_snr  # noqa: E402
from src.testing.get_models import get_eval_model  # noqa: E402
from src.utils.data_utils import load_data, make_folder_name  # noqa: E402,F401
from src.utils.dirs import DIR_DATA  # noqa: E402
from src.utils.norm_utils import denormalize_output, normalize_input  # noqa: E402

NUM_ANT = 32


# ----------------------------------------------------------------------------- data
def load_scenario(cm: str, ds_ns: int, ms: int, split: str, start: int = 0, stop: int | None = None,
                  step: int | None = None):
    """Return normalised complex tensors (hist, dl_future, ul_future), each [N, 32, T, 300].

    split: "train" (train/regular), "test" (test/regular) or "gen" (test/generalization).
    start/stop/step: optional sample range (step=5 takes every 5th sample). Files are memory-mapped, so only the requested samples
    are read into RAM (a training folder is 1.8 GB in total).
    Same files and same folder naming as the authors' load_data(); the future uplink is simply
    the H_U_pred.pt file that their FDD loader skips.
    """
    assert split in ("train", "test", "gen")
    sub = {"train": ("train", "regular"), "test": ("test", "regular"), "gen": ("test", "generalization")}[split]
    folder = Path(DIR_DATA).joinpath(*sub, make_folder_name(cm, ds_ns * 1e-9, ms))
    load = lambda f: torch.load(folder / f, map_location="cpu", mmap=True, weights_only=True)[start:stop:step].clone()
    hist = load("H_U_hist.pt")   # past uplink (model input)
    dl = load("H_D_pred.pt")     # future downlink (prediction target)
    ul = load("H_U_pred.pt")     # future uplink (the free adaptation signal)
    hist_n, dl_n = normalize_input(hist, dl, is_U2D=True)
    ul_n, _ = normalize_input(ul, None, is_U2D=True)   # same FDD statistics as hist and DL
    return hist_n, dl_n, ul_n


def add_vanilla_noise(hist: torch.Tensor, snr_db: float, seed: int | None = None) -> torch.Tensor:
    """Add complex white Gaussian noise per sample, exactly like the authors' test (vanilla)."""
    if seed is not None:
        torch.manual_seed(seed)
    out = hist.clone()
    for i in range(len(out)):
        out[i] = out[i] + gen_vanilla_noise_snr(out[i], SNR=snr_db)
    return out


def to_sep(x: torch.Tensor) -> torch.Tensor:
    """[N, 32, T, 300] complex -> [N*32, T, 600] real, same layout as the authors' collate fn."""
    n, a, t, s = x.shape
    return torch.view_as_real(x.reshape(n * a, t, s)).reshape(n * a, t, s * 2)


# ----------------------------------------------------------------------------- model
def load_base_model(device: torch.device):
    """Published CSI-4CAST FDD model, frozen, in eval mode (dropout off, BN uses running stats)."""
    m = get_eval_model(model_name="MODEL", device=device, scenario="FDD")
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device).eval()


class TwoHead(nn.Module):
    """CSI-4CAST with a second output head that predicts the FUTURE UPLINK.

    Shared trunk (unchanged): denoiser -> batch normaliser -> ARL -> embedding -> transformer.
    DL head = the authors' original output stage (self.m.mlp), untouched.
    UL head = a copy of that output stage (Linear 768->600 per step, then Linear 16->4 over time),
              initialised from the DL head's weights and then trained on the future uplink.
    """

    def __init__(self, base):
        super().__init__()
        self.m = base.model                    # the authors' Model (nn.Module)
        self.ul_head = copy.deepcopy(self.m.mlp)
        for p in self.ul_head.parameters():
            p.requires_grad_(True)

    # split forward pass so the normaliser statistics can be computed once per sample
    def normalise(self, x):
        x = self.m.denoiser(x)
        return batch_normalizer(x)             # (x_norm, mean, std) - one mean/std for the batch

    def trunk(self, x_norm):
        x_delay, x_freq = self.m.arl(x_norm)
        z = self.m.embedding(x_delay, x_freq)
        return self.m.transformer(z)

    def heads(self, z, mean, std):
        dl = batch_denormalize(self.m.mlp(z), mean, std)
        ul = batch_denormalize(self.ul_head(z), mean, std)
        return dl, ul

    def forward(self, x):
        xn, mean, std = self.normalise(x)
        return self.heads(self.trunk(xn), mean, std)

    def arl_params(self):
        """The Adaptive Re-weighting Layers (called ARL in the code): our adaptation target."""
        return [p for p in self.m.arl.parameters()]


# ----------------------------------------------------------------------------- metrics
def nmse_rows(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """NMSE per (antenna, step) row over subcarriers. pred/target: [B*32, T, 600] real.
    |z|^2 = re^2 + im^2, so this equals the complex NMSE per row. Returns [B*32, T]."""
    return ((pred - target) ** 2).sum(-1) / (target ** 2).sum(-1).clamp_min(1e-12)


def published_nmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """NMSE exactly as the authors' test computes it (original scale, mean over everything)."""
    p, t = denormalize_output(pred, target, is_U2D=True)
    err = ((p - t).abs() ** 2).sum(-1)
    pow_ = (t.abs() ** 2).sum(-1)
    return float((err / pow_).mean())


def chunked_loss_grads(two: TwoHead, x, target, which: str, params, chunk: int = 4):
    """Gradient of mean row-NMSE (UL or DL head) w.r.t. `params` for ONE sample [32, 16, 600].

    The normaliser stats are computed once on all 32 antennas (exactly as the model does), then
    the antennas go through the trunk in chunks. Because the stats sit upstream of every
    parameter we differentiate, the summed chunk gradients equal the full-batch gradient.
    """
    assert which in ("ul", "dl")
    with torch.no_grad():
        xn, mean, std = two.normalise(x)
    grads = [torch.zeros_like(p) for p in params]
    total_rows = x.shape[0] * target.shape[1]
    loss_sum = 0.0
    for s in range(0, x.shape[0], chunk):
        z = two.trunk(xn[s:s + chunk])
        dl, ul = two.heads(z, mean, std)
        out = ul if which == "ul" else dl
        loss = nmse_rows(out, target[s:s + chunk]).sum() / total_rows
        g = torch.autograd.grad(loss, params, allow_unused=True)
        for acc, gi in zip(grads, g):
            if gi is not None:
                acc += gi
        loss_sum += float(loss.detach())
    return loss_sum, grads
