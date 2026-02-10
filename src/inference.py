from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Dict

import numpy as np
import torch
from PIL import Image

from .models import AuxModel, MainModel
from .transforms import make_tfms


TARGETS5 = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]


def _sorted_ckpts(weights_dir: Path) -> Tuple[List[Path], List[Path]]:
    aux_ckpts = sorted(weights_dir.glob("aux_fold*.pth"))
    main_ckpts = sorted(weights_dir.glob("main_fold*.pth"))
    if not aux_ckpts or not main_ckpts:
        raise FileNotFoundError(
            f"Missing checkpoints in {weights_dir}. Expected aux_fold*.pth and main_fold*.pth."
        )
    return aux_ckpts, main_ckpts


def find_weights_dir(root: Path) -> Path:
    direct = root / "weights"
    if direct.exists() and any(direct.glob("aux_fold*.pth")) and any(direct.glob("main_fold*.pth")):
        return direct

    if root.exists():
        for d in root.rglob("*"):
            if d.is_dir() and any(d.glob("aux_fold*.pth")) and any(d.glob("main_fold*.pth")):
                return d

    raise FileNotFoundError("weights directory not found")


@dataclass(frozen=True)
class _AuxPack:
    model: torch.nn.Module
    mean: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class _MainPack:
    model: torch.nn.Module
    tab_mean: np.ndarray
    tab_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray


class BiomassPredictor:
    def __init__(self, weights_dir: Path, device: Optional[str] = None):
        self.weights_dir = Path(weights_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("high")

        aux_ckpts, main_ckpts = _sorted_ckpts(self.weights_dir)

        ck0 = torch.load(aux_ckpts[0], map_location="cpu")
        self.img_size = int(ck0["img_size"])
        self.tfms = make_tfms(self.img_size)

        self.aux: List[_AuxPack] = []
        for p in aux_ckpts:
            ck = torch.load(p, map_location="cpu")
            model = AuxModel(ck["backbone"]).to(self.device)
            model.load_state_dict(ck["state_dict"], strict=True)
            model.eval()
            mean = np.array(ck["aux_scaler_mean"], dtype=np.float32)
            scale = np.array(ck["aux_scaler_scale"], dtype=np.float32)
            self.aux.append(_AuxPack(model=model, mean=mean, scale=scale))

        self.main: List[_MainPack] = []
        for p in main_ckpts:
            ck = torch.load(p, map_location="cpu")
            model = MainModel(ck["backbone"]).to(self.device)
            model.load_state_dict(ck["state_dict"], strict=True)
            model.eval()
            tab_mean = np.array(ck["tab_scaler_mean"], dtype=np.float32)
            tab_scale = np.array(ck["tab_scaler_scale"], dtype=np.float32)
            y_mean = np.array(ck["y_scaler_mean"], dtype=np.float32)
            y_scale = np.array(ck["y_scaler_scale"], dtype=np.float32)
            self.main.append(
                _MainPack(
                    model=model,
                    tab_mean=tab_mean,
                    tab_scale=tab_scale,
                    y_mean=y_mean,
                    y_scale=y_scale,
                )
            )

    def _prep_images(self, images: Iterable[Image.Image]) -> torch.Tensor:
        xs = []
        for im in images:
            if im.mode != "RGB":
                im = im.convert("RGB")
            xs.append(self.tfms(im))
        x = torch.stack(xs, dim=0)
        return x.to(self.device, non_blocking=True)

    @torch.no_grad()
    def _aux_predict(self, x: torch.Tensor) -> np.ndarray:
        acc = None
        for pack in self.aux:
            out_s = pack.model(x).detach().cpu().numpy()
            out = out_s * pack.scale.reshape(1, -1) + pack.mean.reshape(1, -1)
            acc = out if acc is None else (acc + out)
        return (acc / len(self.aux)).astype(np.float32)

    @torch.no_grad()
    def _main_predict(self, x: torch.Tensor, aux_feat: np.ndarray) -> np.ndarray:
        acc = None
        for pack in self.main:
            tab_s = (aux_feat - pack.tab_mean.reshape(1, -1)) / pack.tab_scale.reshape(1, -1)
            tab_t = torch.tensor(tab_s, device=self.device, dtype=torch.float32)
            out_s = pack.model(x, tab_t).detach().cpu().numpy()
            out_log = out_s * pack.y_scale.reshape(1, -1) + pack.y_mean.reshape(1, -1)
            out = np.expm1(out_log)
            out = np.clip(out, 0, None).astype(np.float32)
            acc = out if acc is None else (acc + out)
        return (acc / len(self.main)).astype(np.float32)

    @torch.no_grad()
    def predict(self, images: List[Image.Image]) -> Dict[str, np.ndarray]:
        x = self._prep_images(images)
        aux_feat = self._aux_predict(x)
        pred5 = self._main_predict(x, aux_feat)
        return {"aux": aux_feat, "pred5": pred5, "targets": np.array(TARGETS5, dtype=object)}
