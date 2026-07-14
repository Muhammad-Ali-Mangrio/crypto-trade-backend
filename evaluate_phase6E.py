#!/usr/bin/env python3
"""
evaluate_phase6E.py (concise robust version, <200 lines)

- Auto-align features (truncate or zero-pad) to model.input_shape
- Safe model loading with permissive dummy for unknown layers (PositionalEncoding, DropPath...)
- Handles models returning list/tuple or single array
- Supports models with input shapes (None, seq, feat), (None, 1, feat), (None, feat)
- Writes per-model eval_training.txt and eval_forward_test.txt and reports/phase6E_summary.csv
"""
import json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error, accuracy_score
import csv

COINS = ["BTCUSDT","ETHUSDT","BNBUSDT","ADAUSDT","XRPUSDT","DOGEUSDT","SOLUSDT","DOTUSDT"]
BASE_MODELS = Path("models")
BASE_VAL = Path("datasets/validation")
OUT = Path("reports"); OUT.mkdir(exist_ok=True, parents=True)

def permissive_layer_class():
    from tensorflow.keras.layers import Layer
    class Permissive(Layer):
        def __init__(self, *args, **kwargs):
            # accept any kwargs used by saved custom layers
            super().__init__(**{k:v for k,v in kwargs.items() if k in ()})
            self._saved = kwargs
        def call(self, x): return x
        def get_config(self):
            cfg = super().get_config()
            cfg.update(self._saved)
            return cfg
    return Permissive

def safe_load_model(path: Path):
    if not path.exists(): raise FileNotFoundError(path)
    try:
        return tf.keras.models.load_model(str(path), compile=False)
    except Exception as e:
        msg = str(e)
        names = set(re.findall(r"Unknown layer: '([^']+)'", msg))
        # common custom layers in your repo
        for c in ("PositionalEncoding","DropPath","custom_layers>PositionalEncoding","custom_layers>DropPath"):
            if c in msg: names.add(c)
        if not names:
            names.add("PositionalEncoding")
        perm = permissive_layer_class()
        custom = {n: perm for n in names}
        return tf.keras.models.load_model(str(path), custom_objects=custom, compile=False)

def reshape_for_model(model, X):
    """
    X: (N, seq, F)
    model.input_shape may be tuple or list; normalize to first
    """
    inp = model.input_shape
    if isinstance(inp, (list, tuple)) and isinstance(inp[0], (list, tuple)):
        shape = inp[0]
    else:
        shape = inp

    # handle (None, feat) or (None, seq, feat)
    if len(shape) == 2:
        feat = shape[1]
        last = X[:, -1, :]
        if last.shape[1] > feat: last = last[:, :feat]
        elif last.shape[1] < feat:
            pad = feat - last.shape[1]
            last = np.pad(last, ((0,0),(0,pad)), mode="constant")
        return last.astype(np.float32)
    elif len(shape) == 3:
        _, model_seq, model_feat = shape
        N, seq, F = X.shape
        # adjust feature dim
        if model_feat is not None and F != model_feat:
            if F > model_feat:
                X = X[:, :, :model_feat]
            else:
                pad = model_feat - F
                X = np.pad(X, ((0,0),(0,0),(0,pad)), mode="constant")
            N, seq, F = X.shape
        # model_seq handling
        if model_seq is None:
            return X.astype(np.float32)
        if model_seq == 1:
            return X[:, -1:, :].astype(np.float32)
        if seq > model_seq:
            return X[:, -model_seq:, :].astype(np.float32)
        if seq < model_seq:
            pad = model_seq - seq
            return np.pad(X, ((0,0),(pad,0),(0,0)), mode="edge").astype(np.float32)
        return X.astype(np.float32)
    else:
        raise RuntimeError("Unsupported model.input_shape: %r" % (shape,))

def classify_pred_arrays(preds):
    items = preds if isinstance(preds, (list,tuple)) else [preds]
    regs, clss = [], []
    for it in items:
        a = np.array(it)
        if a.size == 0: continue
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        if lo >= -1e-6 and hi <= 1.000001:
            clss.append(a)
        else:
            regs.append(a)
    # if only classes found but regs expected, move first class to regs (heuristic)
    if not regs and clss:
        regs = [clss.pop(0)]
    return regs, clss

def stack_reg_cls(regs, clss):
    def to_stack(lst):
        if not lst: return None
        if len(lst) == 1:
            arr = np.array(lst[0])
            return arr if arr.ndim==2 else arr.reshape(-1,1)
        arrs = [np.array(x).reshape(len(np.array(x)), -1) for x in lst]
        return np.hstack(arrs)
    return to_stack(regs), to_stack(clss)

def locate_model_dir(coin):
    base = BASE_MODELS / coin
    if not base.exists(): raise FileNotFoundError(base)
    cands = [p for p in base.iterdir() if p.is_dir() and "phase6" in p.name.lower()]
    if cands: return cands[0]
    for p in base.iterdir():
        if (p/"best_model.h5").exists(): return p
    expected = base / f"{coin}_phase6E"
    if expected.exists(): return expected
    raise FileNotFoundError(f"No model dir for {coin}")

def evaluate_coin(coin):
    print("=== %s ===" % coin)
    mdir = locate_model_dir(coin)
    mfile = mdir / "best_model.h5"
    if not mfile.exists(): raise FileNotFoundError(mfile)
    model = safe_load_model(mfile)

    # load validation
    vdir = BASE_VAL / coin / "phase6E"
    XA = np.load(vdir / "training_split" / "X_val.npy")
    yregA = np.load(vdir / "training_split" / "y_reg.npy")
    yclsA = np.load(vdir / "training_split" / "y_cls.npy")
    XB = np.load(vdir / "forward_test" / "X_val.npy")
    yregB = np.load(vdir / "forward_test" / "y_reg.npy")
    yclsB = np.load(vdir / "forward_test" / "y_cls.npy")

    XA_in = reshape_for_model(model, XA)
    XB_in = reshape_for_model(model, XB)

    predsA = model.predict(XA_in, batch_size=256, verbose=0)
    predsB = model.predict(XB_in, batch_size=256, verbose=0)

    regsA, clssA = classify_pred_arrays(predsA)
    regsB, clssB = classify_pred_arrays(predsB)
    regA, clsA = stack_reg_cls(regsA, clssA)
    regB, clsB = stack_reg_cls(regsB, clssB)

    if regA is None or clsA is None:
        raise RuntimeError("Could not parse outputs for %s" % coin)

    H = regA.shape[1]
    rows_train = []
    rows_test = []
    for i in range(H):
        rmseA = float(np.sqrt(mean_squared_error(yregA[:,i], regA[:,i])))
        accA  = float(accuracy_score(yclsA[:,i], (clsA[:,i] >= 0.5).astype(int)))
        rmseB = float(np.sqrt(mean_squared_error(yregB[:,i], regB[:,i])))
        accB  = float(accuracy_score(yclsB[:,i], (clsB[:,i] >= 0.5).astype(int)))
        rows_train.append((i+1, rmseA, accA))
        rows_test.append((i+1, rmseB, accB))

    # write per-model reports
    rpt_tr = mdir / "eval_training.txt"
    rpt_te = mdir / "eval_forward_test.txt"
    with open(rpt_tr, "w") as f:
        f.write(f"Phase6E evaluation report — {coin}\nModel file: {mfile}\n\nTRAINING SPLIT RESULTS:\n")
        for h, r, a in rows_train: f.write(f"Horizon {h}: RMSE = {r:.6f}, ACC = {a:.6f}\n")
    with open(rpt_te, "w") as f:
        f.write(f"Phase6E evaluation report — {coin}\nModel file: {mfile}\n\nFORWARD TEST RESULTS:\n")
        for h, r, a in rows_test: f.write(f"Horizon {h}: RMSE = {r:.6f}, ACC = {a:.6f}\n")

    print("Saved →", rpt_tr)
    print("Saved →", rpt_te)
    return {
        "coin": coin,
        "model_dir": str(mdir),
        "train_rmse": [r for _,r,_ in rows_train],
        "train_acc": [a for _,_,a in rows_train],
        "test_rmse": [r for _,r,_ in rows_test],
        "test_acc": [a for _,_,a in rows_test],
    }

def main():
    rows = []
    for c in COINS:
        try:
            rows.append(evaluate_coin(c))
        except Exception as e:
            print("ERROR for", c, ":", e)
    out = OUT / "phase6E_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["coin","model_dir","train_rmse","train_acc","test_rmse","test_acc"])
        for r in rows:
            w.writerow([r["coin"], r["model_dir"], json.dumps(r["train_rmse"]), json.dumps(r["train_acc"]), json.dumps(r["test_rmse"]), json.dumps(r["test_acc"])])
    print("Saved aggregate CSV:", out)

if __name__ == "__main__": main()
