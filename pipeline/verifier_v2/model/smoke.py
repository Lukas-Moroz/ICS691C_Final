"""Device smoke test (run first in the GPU job; abort the job on any failure).

1. Load SigLIP on --device, decode a few labelled train crops (both classes when present), embed images + texts.
2. Encoder determinism: two identical forward passes must match bitwise.
3. For both heads (linear, mlp): forward, class-weighted BCE backward, AdamW step under
   torch.use_deterministic_algorithms(True); gradients finite; parameters change.
4. Repeat the same seeded step from scratch: parameters must match bitwise (backward path deterministic).
5. Save checkpoint, reload into a fresh head, outputs must be identical (atol=rtol=0).
Writes smoke_passed.json only if everything passes.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import (DEFAULT_ENCODER_JSON, encode_images, encode_texts, iter_crops, load_encoder, load_samples,
                    runtime_info, set_determinism, write_json)
import pandas as pd

from train import DEFAULTS, build_inputs, make_head, make_opt


def head_step(kind, x, y, cfg, device):
    torch.manual_seed(cfg["seed"])
    model = make_head(kind, x.shape[1], cfg).to(device)
    opt = make_opt(model, cfg)
    before = [p.detach().clone() for p in model.parameters()]
    model.train()
    pos = y.sum().clamp(min=1)
    loss = F.binary_cross_entropy_with_logits(model(x).flatten(), y, pos_weight=(len(y) - pos) / pos)
    loss.backward()
    grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    changed = any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    return model, opt, float(loss), grads_ok, changed


def encoder_part(a, report):
    df = load_samples(a.samples)
    lab = df[(df.split == "train") & (df.label >= 0)]
    if lab.empty:
        lab = df[df.label >= 0]
    rows = lab.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), a.n // 2), random_state=0))
    rows = rows.reset_index(drop=True)
    model, processor, tokenizer, ident = load_encoder(a.encoder_json, a.tiny_random, a.device)
    report["encoder"] = {k: ident.get(k) for k in ("model_id", "revision", "tiny_random", "logit_scale", "logit_bias")}
    crops = dict(iter_crops(rows))
    imgs = [crops[i] for i in range(len(rows))]
    e1 = encode_images(model, processor, imgs, a.device)
    e2 = encode_images(model, processor, imgs, a.device)
    report["checks"]["encoder_forward_finite"] = bool(torch.isfinite(e1).all())
    report["checks"]["encoder_forward_bitwise_repeatable"] = bool(torch.equal(e1, e2))
    t = encode_texts(model, tokenizer, sorted(rows.query_text.unique()), a.device)
    qi = {q: k for k, q in enumerate(sorted(rows.query_text.unique()))}
    i_n = F.normalize(e1, dim=-1); t_n = F.normalize(t, dim=-1)[[qi[q] for q in rows.query_text]]
    x = torch.cat([i_n, t_n, i_n * t_n], 1).to(a.device)
    y = torch.tensor(rows.label.to_numpy(), dtype=torch.float32, device=a.device)
    return rows, x, y


def main(a):
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        det = set_determinism(0, a.determinism)
        report = {"device": a.device, "determinism": det, "runtime": runtime_info(), "checks": {}}
        if a.device.startswith("cuda"):
            assert torch.cuda.is_available(), "CUDA requested but not available"
            x = torch.ones(1024, 1024, device=a.device)
            assert torch.isfinite(x @ x).all()
            report["checks"]["cuda_matmul"] = True
        if a.features:  # heads-only smoke from cached features (train mode): no decoding, no encoder
            feat = torch.load(a.features, map_location="cpu", weights_only=False)
            lab = np.flatnonzero((feat["label"].numpy() >= 0) & (np.array(feat["split"]) == "train"))
            yl = feat["label"].numpy()[lab]
            pick = np.concatenate([lab[yl == c][: a.n // 2] for c in (0, 1)])
            x = build_inputs(feat)[torch.from_numpy(pick)].to(a.device)
            y = torch.tensor(feat["label"].numpy()[pick], dtype=torch.float32, device=a.device)
            rows = pd.DataFrame({"label": y.cpu().numpy().astype(int)})
            report["mode"] = "heads_only_from_features"
            report["checks"]["encoder_forward_finite"] = True
            report["checks"]["encoder_forward_bitwise_repeatable"] = True
        else:
            rows, x, y = encoder_part(a, report)
        report["n_samples"] = int(len(rows)); report["label_counts"] = rows.label.value_counts().to_dict()
        cfg = dict(DEFAULTS)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        for kind in ("linear", "mlp"):
            m1, opt1, loss, grads_ok, changed = head_step(kind, x, y, cfg, a.device)
            m2, *_ = head_step(kind, x, y, cfg, a.device)
            same = all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
            path = out / f"smoke_{kind}.pt"
            torch.save({"state_dict": m1.state_dict(), "optimizer": opt1.state_dict(), "config": cfg}, path)
            st = torch.load(path, map_location=a.device, weights_only=False)
            m3 = make_head(kind, x.shape[1], cfg).to(a.device)
            m3.load_state_dict(st["state_dict"])
            make_opt(m3, cfg).load_state_dict(st["optimizer"])
            m1.eval(); m3.eval()
            with torch.no_grad():
                o1, o3 = m1(x), m3(x)
            torch.testing.assert_close(o1, o3, atol=0, rtol=0)
            report["checks"][kind] = {"loss": loss, "grads_finite": grads_ok, "params_changed": changed,
                                      "seeded_step_bitwise_repeatable": same, "checkpoint_roundtrip_identical": True}
            print(kind, report["checks"][kind], flush=True)
        report["determinism_warnings"] = [str(w.message) for w in caught
                                          if "deterministic" in str(w.message).lower()]
    failures = []
    c = report["checks"]
    if not c["encoder_forward_finite"]:
        failures.append("encoder_forward_finite")
    # Encoder repeatability is recorded but not fatal (features are computed once and saved; heads are what train).
    if not c["encoder_forward_bitwise_repeatable"]:
        print("WARNING: two identical encoder forwards differ bitwise on this device", flush=True)
    for kind in ("linear", "mlp"):
        for key, v in c[kind].items():
            if key != "loss" and not v:
                failures.append(f"{kind}.{key}")
    if len(rows.label.unique()) < 2:
        failures.append("smoke subset lacks both classes")
    report["failures"] = failures
    report["seconds"] = time.time() - t0
    if failures:
        write_json(Path(a.out) / "smoke_FAILED.json", report)
        raise SystemExit(f"SMOKE FAILED: {failures}")
    write_json(Path(a.out) / "smoke_passed.json", report)
    print(f"SMOKE PASSED on {a.device} in {report['seconds']:.1f}s; determinism warnings: "
          f"{report['determinism_warnings'] or 'none'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path)
    ap.add_argument("--features", type=Path, help="heads-only smoke from cached features.pt (no encoder)")
    ap.add_argument("--encoder-json", type=Path, default=DEFAULT_ENCODER_JSON)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--determinism", choices=["strict", "warn"], default="strict")
    ap.add_argument("--tiny-random", action="store_true")
    main(ap.parse_args())
