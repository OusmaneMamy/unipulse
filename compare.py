"""
Сравнение режимов и порогов на всех размеченных наборах (критерий «Правильность»).

  python compare.py                       # гибрид, без нейросети и с ней (если установлена)
  python compare.py 0.45 0.55 0.65        # + режим «только ИИ» с этими порогами (нужна нейросеть)

Таблицу «до / после» удобно показать жюри.
"""
import sys

from evaluate import evaluate

SETS = {
    "official": ("data/official/appeals.csv", "data/official/departments.csv", "data/official/ground_truth.csv"),
    "demo": ("data/appeals.csv", "data/departments.csv", "data/ground_truth.csv"),
    "hard": ("data/hard_test/appeals.csv", "data/departments.csv", "data/hard_test/ground_truth.csv"),
    "blind": ("data/blind_test/appeals.csv", "data/departments.csv", "data/blind_test/ground_truth.csv"),
}
runs = [("hybrid", False, None), ("hybrid", True, None)] + [("semantic", True, float(t)) for t in sys.argv[1:]]
for mode, neural, thr in runs:
    cells, kind = [], ""
    for name, (a, d, t) in SETS.items():
        r = evaluate(a, d, t, prefer_neural=neural, verbose=False, mode=mode, threshold=thr)
        kind = r["res"].model_kind
        cells.append(f"{name}: {r['found']}/{r['total']} ARI {r['ari']:.2f} H {r['hom']:.2f} отдел {r['dept']:.0%}")
    if neural and kind != "neural" and mode == "hybrid":
        print("(нейросеть не установлена — строка с нейросетью пропущена)")
        continue
    print(f"{mode:<8} {kind:<6} {'' if thr is None else f'порог {thr}'}\n   " + "\n   ".join(cells), flush=True)
