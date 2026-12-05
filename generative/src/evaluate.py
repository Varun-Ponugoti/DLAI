"""Milestone 3 evaluation: image generation to disk, FID / KID / Inception Score,
CLIPScore and CLIP R-precision, diversity, and automatic prompt-alignment checks.

Everything that is expensive (generated images, Inception features) is written to disk
and reused, so a Colab session that disconnects can resume where it stopped.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from tqdm.auto import tqdm

IMG_EXTS = {".png", ".jpg", ".jpeg"}


# ---------------------------------------------------------------------------
# Generation to a folder (resumable)
# ---------------------------------------------------------------------------
def image_name(image_id) -> str:
    return f"{int(image_id):012d}.png"


def _drop_broken(out_dir: Path, newest: int = 16) -> int:
    """Delete leftovers of an interrupted run: temp files, and recent PNGs that do not open.

    A crash can only damage the files written last, so only the newest few are checked
    (reading every image back from Google Drive would take minutes).
    """
    removed = 0
    for tmp in out_dir.glob("*.tmp"):
        tmp.unlink(missing_ok=True)
        removed += 1
    recent = sorted(out_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)[-newest:]
    for p in recent:
        try:
            with Image.open(p) as im:
                im.load()
        except Exception:
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def _write_log(log_path: Path, cfg: dict, extra: dict):
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log.update({**cfg, **extra})
    log_path.write_text(json.dumps(log, indent=2))


def generate_folder(rows, model, out_dir: Path, cfg: dict, *, base_seed: int = 42,
                    batch_size: int = 4, image_size: int = 512, env: dict | None = None):
    """Generate one image per manifest row into out_dir, skipping files that exist.

    The seed of each image is base_seed + image_id, so every config sees the same
    initial noise for the same caption and a larger N only adds images.

    Crash-safe: each image is written to a temp file and renamed when complete, the
    settings are logged before the first image, and an interrupted run is resumed by
    simply calling this again (finished images are skipped).
    """
    from .pipeline import generate_batch

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "config.json"
    if log_path.exists():
        old = json.loads(log_path.read_text())
        keys = ["model_id", "guidance_scale", "negative_prompt", "clip_skip", "steps", "sampler"]
        changed = {k: (old.get(k), cfg.get(k)) for k in keys if old.get(k) != cfg.get(k)}
        if changed:
            raise ValueError(f"{out_dir} holds images made with other settings {changed}. "
                             "Delete or rename that folder, or change the experiment name.")
    extra = {"base_seed": base_seed, "image_size": image_size, **(env or {})}
    _write_log(log_path, cfg, extra)              # settings recorded before any image

    removed = _drop_broken(out_dir)
    if removed:
        print(f"[{cfg['name']}] removed {removed} incomplete file(s) left by an interrupted run")
    todo = [r for r in rows if not (out_dir / image_name(r["image_id"])).exists()]
    print(f"[{cfg['name']}] {len(rows) - len(todo)}/{len(rows)} already done, {len(todo)} to generate")

    seconds, n_done = 0.0, 0
    for k, i in enumerate(tqdm(range(0, len(todo), batch_size), desc=cfg["name"])):
        batch = todo[i:i + batch_size]
        start = time.time()
        images = generate_batch(
            [r["caption"] for r in batch], model,
            seeds=[base_seed + int(r["image_id"]) for r in batch],
            negative_prompt=cfg["negative_prompt"],
            guidance_scale=cfg["guidance_scale"],
            num_steps=cfg["steps"],
            height=image_size, width=image_size,
            clip_skip=cfg["clip_skip"],
        )
        for r, img in zip(batch, images):
            final = out_dir / image_name(r["image_id"])
            tmp = final.with_suffix(".tmp")
            img.save(tmp, format="PNG")
            os.replace(tmp, final)                # a file named *.png is always complete
        seconds += time.time() - start
        n_done += len(batch)
        if k % 25 == 0:                           # keep the timing even if the session dies
            _write_log(log_path, cfg, {**extra, "seconds_per_image": round(seconds / n_done, 3)})

    if n_done:
        extra["seconds_per_image"] = round(seconds / n_done, 3)
    _write_log(log_path, cfg, {**extra, "num_images": len(list_images(out_dir))})
    return json.loads(log_path.read_text())


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
def list_images(folder: Path):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def load_uint8(paths, size: int | None = None) -> torch.Tensor:
    """Images as a uint8 tensor [N, 3, H, W] (what torch-fidelity expects)."""
    arrays = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            if size and im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.BICUBIC)
            arrays.append(np.asarray(im))
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# Inception features -> FID, KID, IS
# ---------------------------------------------------------------------------
class InceptionFeatures:
    """The standard FID Inception-v3 (torch-fidelity "inception-v3-compat").

    Returns the 2048-d pool features (FID, KID) and the unbiased logits (IS) in one pass.
    Images are resized to 299 x 299 inside the network, as in the reference FID code.
    """

    def __init__(self, device: str):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        self.device = device
        self.model = FeatureExtractorInceptionV3(
            "inception-v3-compat", ["2048", "logits_unbiased"]).to(device).eval()

    @torch.no_grad()
    def __call__(self, paths, batch_size: int = 50):
        feats, logits = [], []
        for i in tqdm(range(0, len(paths), batch_size), desc="Inception", leave=False):
            x = load_uint8(paths[i:i + batch_size]).to(self.device)
            f, l = self.model(x)
            feats.append(f.double().cpu())
            logits.append(l.double().cpu())
        return torch.cat(feats).numpy(), torch.cat(logits).numpy()


def cached_features(extractor: InceptionFeatures, folder: Path, cache_path: Path, names=None):
    """Inception features for the images in `folder`, cached in an .npz by file name.

    Only images missing from the cache are run through the network. `names` selects
    (and orders) a subset; by default every image in the folder.
    """
    folder, cache_path = Path(folder), Path(cache_path)
    names = list(names) if names is not None else [p.name for p in list_images(folder)]

    cache = {}
    if cache_path.exists():
        d = np.load(cache_path)
        cache = {n: (f, l) for n, f, l in zip(d["names"], d["feats"], d["logits"])}

    missing = [n for n in names if n not in cache]
    if missing:
        absent = [n for n in missing if not (folder / n).exists()]
        if absent:
            raise FileNotFoundError(f"{len(absent)} images not generated yet in {folder}, e.g. {absent[0]}")
        f, l = extractor([folder / n for n in missing])
        cache.update({n: (fi, li) for n, fi, li in zip(missing, f, l)})
        all_names = sorted(cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, names=np.array(all_names),
                 feats=np.stack([cache[n][0] for n in all_names]),
                 logits=np.stack([cache[n][1] for n in all_names]))

    feats = np.stack([cache[n][0] for n in names])
    logits = np.stack([cache[n][1] for n in names])
    return feats, logits


def fid_from_features(f1: np.ndarray, f2: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two feature sets."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


class FIDReference:
    """Reference statistics computed once, so FID against many feature sets is fast.

    Uses tr(sqrt(S1 S2)) = tr(sqrt(R S1 R)) with R = sqrt(S2): one symmetric eigendecomposition
    per call instead of a general matrix square root. It is also stable when a covariance is
    rank-deficient, which it always is when N < 2048 (the feature dimension).
    """

    def __init__(self, ref_feats: np.ndarray):
        self.n = len(ref_feats)
        self.mu = ref_feats.mean(0)
        self.sigma = np.cov(ref_feats, rowvar=False)
        w, v = np.linalg.eigh(self.sigma)
        self.sqrt_sigma = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
        self.trace = float(np.trace(self.sigma))

    def fid(self, feats: np.ndarray) -> float:
        mu = feats.mean(0)
        s = np.cov(feats, rowvar=False)
        m = self.sqrt_sigma @ s @ self.sqrt_sigma
        ev = np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)
        return float(((mu - self.mu) ** 2).sum() + np.trace(s) + self.trace - 2 * np.sqrt(ev).sum())


def fid_vs_n(ref: FIDReference, feats: np.ndarray, ns, draws: int = 5, seed: int = 0):
    """FID on random subsets of each size n (mean and std over `draws` subsets).

    At n = len(feats) there is only one subset, so the std is 0.
    """
    rng = np.random.default_rng(seed)
    out = []
    for n in ns:
        k = 1 if n >= len(feats) else draws
        vals = [ref.fid(feats[rng.choice(len(feats), n, replace=False)] if k > 1 else feats[:n])
                for _ in range(k)]
        out.append((int(n), float(np.mean(vals)), float(np.std(vals))))
    return out


def extrapolate_fid_inf(ns, fids) -> float:
    """FID at infinite N (Chong & Forsyth, 2020): FID_N is linear in 1/N, so take the intercept."""
    slope, intercept = np.polyfit(1.0 / np.asarray(ns, dtype=float), np.asarray(fids, dtype=float), 1)
    return float(intercept)


def kid_from_features(f1, f2, subsets: int = 100, subset_size: int = 1000, seed: int = 0):
    """Kernel Inception Distance (unbiased MMD^2, cubic polynomial kernel).

    Unlike FID it is unbiased in the sample size, so it is the fairer number when
    comparing configs evaluated on a few hundred images. Returns (mean, std) x 1000.
    """
    rng = np.random.default_rng(seed)
    m = min(len(f1), len(f2), subset_size)
    gamma = 1.0 / f1.shape[1]
    mmds = []
    for _ in range(subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (gamma * x @ x.T + 1) ** 3
        kyy = (gamma * y @ y.T + 1) ** 3
        kxy = (gamma * x @ y.T + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
               + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        mmds.append(mmd)
    return float(np.mean(mmds) * 1000), float(np.std(mmds) * 1000)


def inception_score(logits: np.ndarray, splits: int = 10, seed: int = 0):
    """Inception Score exp(E_x KL(p(y|x) || p(y))), mean and std over `splits` splits."""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    p = p[np.random.default_rng(seed).permutation(len(p))]
    scores = []
    for part in np.array_split(p, splits):
        py = part.mean(0, keepdims=True)
        kl = (part * (np.log(part + 1e-12) - np.log(py + 1e-12))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# CLIP: CLIPScore, R-precision, diversity, attribute checks
# ---------------------------------------------------------------------------
class ClipScorer:
    """CLIP used as a judge. Defaults to ViT-B/32 (the model of the CLIPScore paper),
    which is deliberately not SD 1.5's own text encoder (ViT-L/14)."""

    def __init__(self, device: str, model_id: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor

        self.device, self.model_id = device, model_id
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def image_embeds(self, images, batch_size: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(images), batch_size):
            chunk = [Image.open(x).convert("RGB") if isinstance(x, (str, Path)) else x
                     for x in images[i:i + batch_size]]
            px = self.processor(images=chunk, return_tensors="pt")["pixel_values"].to(self.device)
            out.append(torch.nn.functional.normalize(self.model.get_image_features(pixel_values=px), dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def text_embeds(self, texts, batch_size: int = 256) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            tok = self.processor(text=list(texts[i:i + batch_size]), return_tensors="pt",
                                 padding=True, truncation=True).to(self.device)
            out.append(torch.nn.functional.normalize(self.model.get_text_features(**tok), dim=-1).cpu())
        return torch.cat(out)


def clip_score(img_emb: torch.Tensor, txt_emb: torch.Tensor) -> np.ndarray:
    """Per-pair CLIPScore = 100 * max(cos, 0) (the torchmetrics convention)."""
    return (100 * (img_emb * txt_emb).sum(-1).clamp(min=0)).numpy()


def clip_r_precision(img_emb, txt_emb, n_distractors: int = 99, seed: int = 0) -> float:
    """Fraction of images whose own caption ranks first among itself + n random captions."""
    rng = np.random.default_rng(seed)
    n = len(img_emb)
    sims = (img_emb @ txt_emb.T).numpy()
    hits = 0
    for i in range(n):
        others = rng.choice(np.delete(np.arange(n), i), min(n_distractors, n - 1), replace=False)
        hits += sims[i, i] > sims[i, others].max()
    return hits / n


def mean_pairwise_distance(emb: torch.Tensor) -> float:
    """Mean (1 - cosine) over all pairs: a simple diversity measure for one prompt's samples."""
    sims = (emb @ emb.T).numpy()
    iu = np.triu_indices(len(emb), k=1)
    return float((1 - sims[iu]).mean())


# ---------------------------------------------------------------------------
# Open-vocabulary detection for prompt-alignment checks
# ---------------------------------------------------------------------------
class ObjectDetector:
    """OWLv2 zero-shot detector: finds the objects a prompt asks for.

    The checks it supports (presence, count, left/right/above) are automatic proxies.
    They make mistakes, so spot-check them against the image grids.
    """

    def __init__(self, device: str, model_id: str = "google/owlv2-base-patch16-ensemble"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = device
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image, labels, threshold: float = 0.2, iou: float = 0.5):
        """{label: [(score, [x0, y0, x1, y1]), ...]} sorted by score, after per-label NMS."""
        from torchvision.ops import nms

        queries = [f"a photo of a {l}" for l in labels]
        inputs = self.processor(text=[queries], images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        side = max(image.size)                      # OWLv2 pads to a square
        res = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=torch.tensor([[side, side]]))[0]
        found = {l: [] for l in labels}
        for k, label in enumerate(labels):
            mask = res["labels"] == k
            boxes, scores = res["boxes"][mask].cpu(), res["scores"][mask].cpu()
            keep = nms(boxes, scores, iou)
            found[label] = [(float(scores[i]), boxes[i].tolist()) for i in keep]
        return found


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def check_alignment(spec: dict, image: Image.Image, detector: ObjectDetector,
                    clip: ClipScorer | None = None) -> dict:
    """Automatic checks for one image against its prompt spec.

    spec keys (all optional): objects (list), counts ({obj: n}),
    relation ((a, "left of" | "right of" | "above" | "below", b)), colors ({obj: color}).
    Returns {"objects": bool, "count": bool, "relation": bool, "color": bool} for the
    checks the spec defines.
    """
    labels = list(dict.fromkeys(spec.get("objects", [])))
    if not labels:
        return {}
    det = detector.detect(image, labels)
    out = {"objects": all(len(det[l]) > 0 for l in labels)}

    if spec.get("counts"):
        out["count"] = all(len(det[o]) == n for o, n in spec["counts"].items())

    if spec.get("relation"):
        a, rel, b = spec["relation"]
        if det[a] and det[b]:
            (ax, ay), (bx, by) = _center(det[a][0][1]), _center(det[b][0][1])
            out["relation"] = {"left of": ax < bx, "right of": ax > bx,
                               "above": ay < by, "below": ay > by}[rel]
        else:
            out["relation"] = False

    if spec.get("colors") and clip is not None:
        palette = ["red", "orange", "yellow", "green", "blue", "purple", "pink",
                   "brown", "black", "white", "gray"]
        ok = True
        for obj, color in spec["colors"].items():
            if not det[obj]:
                ok = False
                continue
            crop = image.crop(tuple(int(v) for v in det[obj][0][1]))
            sims = (clip.image_embeds([crop]) @ clip.text_embeds([f"a {c} {obj}" for c in palette]).T)[0]
            ok &= palette[int(sims.argmax())] == color
        out["color"] = bool(ok)
    return out
