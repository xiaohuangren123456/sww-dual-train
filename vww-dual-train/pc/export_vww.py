"""
Builds the flash data blob for on-device VWW fine-tuning and a numpy reference.

* Pretrained weights: MLPerf Tiny vww_96.h5 (Keras), converted to the firmware layout
  (per layer: W, b, gamma, beta; then FC W [2,256], FC b) plus BN moving mean/var.
* Images: COCO val2017 ids listed in the official vww01 y_labels.csv (1 = person),
  downloaded from images.cocodataset.org, resized to 96x96 RGB (uint8, HWC).
* Reference: numpy forward of the pretrained model (frozen BN) -> accuracy and logits.

Blob layout (little endian):
  char magic[8] = "VWWDATA1"; u32 n_params, n_bn, n_train, n_test;
  f32 params[n_params]; f32 bn_mean[n_bn]; f32 bn_var[n_bn];
  u8 labels[n_train + n_test]; (pad to 4)  u8 images[n][96*96*3]
"""
import io
import os
import random
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "coco96")
N_PER_CLASS_TRAIN = 100
N_PER_CLASS_TEST = 100
SEED = 20261219

DW_STRIDE = [1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1]
PW_OUT = [16, 32, 32, 64, 64, 128, 128, 128, 128, 128, 128, 256, 256]
EPS = 1e-3


def keras_name(base, idx):
    return base if idx == 0 else f"{base}_{idx}"


def load_layers(path):
    f = h5py.File(path, "r")["model_weights"]

    def get(layer, var):
        return np.array(f[layer][layer][var + ":0"], dtype=np.float32)

    layers = []  # (kind, stride, W(firmware layout), b, gamma, beta, mean, var)
    bn_idx = 0

    def bn():
        nonlocal bn_idx
        n = keras_name("batch_normalization", bn_idx)
        bn_idx += 1
        return get(n, "gamma"), get(n, "beta"), get(n, "moving_mean"), get(n, "moving_variance")

    k = get("conv2d", "kernel")                      # [3,3,ci,co]
    layers.append(("conv", 2, k.transpose(3, 2, 0, 1).copy(), get("conv2d", "bias"), *bn()))
    for b in range(13):
        dn = keras_name("depthwise_conv2d", b)
        k = get(dn, "depthwise_kernel")[:, :, :, 0]  # [3,3,c]
        layers.append(("dw", DW_STRIDE[b], k.transpose(2, 0, 1).copy(), get(dn, "bias"), *bn()))
        pn = keras_name("conv2d", b + 1)
        k = get(pn, "kernel")[0, 0]                  # [ci,co]
        layers.append(("pw", 1, k.T.copy(), get(pn, "bias"), *bn()))
    fc_w = get("dense", "kernel").T.copy()           # [2,256]
    fc_b = get("dense", "bias")
    return layers, fc_w, fc_b


# ---------------- numpy reference (NCHW, TF "same" padding, frozen BN) ----------------

def pad_same(x, k, s):
    h, w = x.shape[2:]
    oh, ow = -(-h // s), -(-w // s)
    ph = max((oh - 1) * s + k - h, 0)
    pw = max((ow - 1) * s + k - w, 0)
    x = np.pad(x, ((0, 0), (0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    return x, oh, ow


def conv3x3(x, w, s):  # w [co,ci,3,3]
    xp, oh, ow = pad_same(x, 3, s)
    out = np.zeros((x.shape[0], w.shape[0], oh, ow), np.float32)
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, :, ky:ky + s * oh:s, kx:kx + s * ow:s]
            out += np.einsum("nchw,oc->nohw", patch, w[:, :, ky, kx], optimize=True)
    return out


def dw3x3(x, w, s):  # w [c,3,3]
    xp, oh, ow = pad_same(x, 3, s)
    out = np.zeros((x.shape[0], x.shape[1], oh, ow), np.float32)
    for ky in range(3):
        for kx in range(3):
            out += xp[:, :, ky:ky + s * oh:s, kx:kx + s * ow:s] * w[None, :, ky, kx, None, None]
    return out


def forward(layers, fc_w, fc_b, x):
    for kind, s, w, b, g, be, m, v in layers:
        if kind == "conv":
            z = conv3x3(x, w, s)
        elif kind == "dw":
            z = dw3x3(x, w, s)
        else:
            z = np.einsum("nchw,oc->nohw", x, w, optimize=True)
        z = z + b[None, :, None, None]
        inv = 1.0 / np.sqrt(v + EPS)
        x = np.maximum(0.0, (z - m[None, :, None, None]) * (g * inv)[None, :, None, None] + be[None, :, None, None])
    pooled = x.mean(axis=(2, 3))
    return pooled @ fc_w.T + fc_b


# ---------------- images ----------------

def fetch(img_id):
    path = os.path.join(IMG_DIR, f"{img_id}.png")
    if os.path.exists(path):
        return path
    url = f"http://images.cocodataset.org/val2017/{img_id}.jpg"
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            img = Image.open(io.BytesIO(data)).convert("RGB").resize((96, 96), Image.BILINEAR)
            img.save(path)
            return path
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"{img_id}: {err}")


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    rows = [l.strip().split(",") for l in open(os.path.join(HERE, "vww01_y_labels.csv")) if l.strip()]
    pos = [r[0].split(".")[0] for r in rows if r[2] == "1"]
    neg = [r[0].split(".")[0] for r in rows if r[2] == "0"]
    rng = random.Random(SEED)
    rng.shuffle(pos)
    rng.shuffle(neg)
    ntr, nte = N_PER_CLASS_TRAIN, N_PER_CLASS_TEST
    train = [(i, 1) for i in pos[:ntr]] + [(i, 0) for i in neg[:ntr]]
    test = [(i, 1) for i in pos[ntr:ntr + nte]] + [(i, 0) for i in neg[ntr:ntr + nte]]
    rng.shuffle(train)
    rng.shuffle(test)
    items = train + test

    print(f"downloading/resizing {len(items)} COCO val2017 images ...")
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(fetch, [i for i, _ in items]))
    imgs = np.stack([np.array(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths])  # [n,96,96,3]
    labels = np.array([l for _, l in items], np.uint8)

    layers, fc_w, fc_b = load_layers(os.path.join(HERE, "vww_96.h5"))
    params = []
    for _, _, w, b, g, be, _, _ in layers:
        params += [w.ravel(), b, g, be]
    params += [fc_w.ravel(), fc_b]
    params = np.concatenate(params).astype("<f4")
    bn_mean = np.concatenate([l[6] for l in layers]).astype("<f4")
    bn_var = np.concatenate([l[7] for l in layers]).astype("<f4")
    print(f"params={params.size} bn={bn_mean.size}")

    # Reference accuracy (input scaled to [0,1] as in train_vww.py rescale=1/255)
    x = imgs.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    logits = np.concatenate([forward(layers, fc_w, fc_b, x[i:i + 50]) for i in range(0, len(x), 50)])
    pred = logits.argmax(1)
    ls = logits - logits.max(1, keepdims=True)
    ce = -(ls[np.arange(len(labels)), labels] - np.log(np.exp(ls).sum(1)))
    n_tr = len(train)
    with open(os.path.join(HERE, "pc_ref.txt"), "w") as f:
        for name, sl in (("train", slice(0, n_tr)), ("test", slice(n_tr, None))):
            line = (f"pretrained {name}: acc={np.mean(pred[sl] == labels[sl]) * 100:.2f}% "
                    f"loss={ce[sl].mean():.5f} n={len(labels[sl])}")
            print(line)
            f.write(line + "\n")
        for i in range(4):
            line = f"test[{i}] label={labels[n_tr + i]} logits=({logits[n_tr + i, 0]:.6f}, {logits[n_tr + i, 1]:.6f})"
            print(line)
            f.write(line + "\n")

    out = os.path.join(HERE, "vww_data.bin")
    with open(out, "wb") as f:
        f.write(b"VWWDATA1")
        f.write(struct.pack("<4I", params.size, bn_mean.size, len(train), len(test)))
        f.write(params.tobytes())
        f.write(bn_mean.tobytes())
        f.write(bn_var.tobytes())
        f.write(labels.tobytes())
        f.write(b"\0" * ((-len(labels)) % 4))
        f.write(imgs.tobytes())
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
