"""Calibrate the match threshold on a labelled folder dataset.

Layout:  dataset/<person_name>/*.jpg   (>=2 images for some people)
Usage:   python scripts/calibrate.py dataset --target-far 0.001

Prints ROC points, the EER, and the threshold giving FAR <= target (e.g. 0.1%).
"""
import argparse
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.engine import FaceEngine, FaceError, decode_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--target-far", type=float, default=0.001)
    args = ap.parse_args()

    eng = FaceEngine()
    eng.load()
    embs, labels = [], []
    for pdir in sorted(pathlib.Path(args.dataset).iterdir()):
        if not pdir.is_dir():
            continue
        for img in pdir.glob("*"):
            try:
                f = eng.primary_face(decode_image(img.read_bytes()))
            except FaceError:
                continue
            embs.append(f.embedding)
            labels.append(pdir.name)
    print(f"Embedded {len(embs)} images, {len(set(labels))} identities")

    genuine, impostor = [], []
    for i, j in itertools.combinations(range(len(embs)), 2):
        s = float(embs[i] @ embs[j])
        (genuine if labels[i] == labels[j] else impostor).append(s)
    genuine, impostor = np.array(genuine), np.array(impostor)
    if not len(genuine) or not len(impostor):
        sys.exit("Need both genuine and impostor pairs")

    best = None
    for t in np.linspace(-0.2, 0.9, 221):
        far = float((impostor >= t).mean())
        frr = float((genuine < t).mean())
        if best is None or abs(far - frr) < abs(best[1] - best[2]):
            best = (t, far, frr)
    print(f"EER ~ {(best[1] + best[2]) / 2:.4f} at threshold {best[0]:.3f}")
    for t in np.linspace(0.2, 0.6, 9):
        print(f"thr={t:.2f}  FAR={(impostor >= t).mean():.5f}  FRR={(genuine < t).mean():.5f}")
    ok = [t for t in np.linspace(-0.2, 0.9, 1101) if (impostor >= t).mean() <= args.target_far]
    if ok:
        t = ok[0]
        print(f"Threshold for FAR<={args.target_far}: {t:.3f}  (FRR={(genuine < t).mean():.4f})")


if __name__ == "__main__":
    main()
