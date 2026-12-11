"""
Проверка качества UniPulse на размеченных данных (критерий «Правильность»).

  python evaluate.py --appeals data/appeals.csv --departments data/departments.csv --truth data/ground_truth.csv

Метрики:
  ARI                – согласие группировки с разметкой (1.0 = идеально)
  Homogeneity        – группы не смешивают разные проблемы (главное требование ТЗ)
  Completeness       – сообщения одной проблемы не разбросаны по разным группам
  Найдено проблем    – доля реальных проблем, которые система собрала в одну основную группу (≥ 70% сообщений)
  Маршрутизация      – доля сообщений, отправленных в правильное подразделение
"""
import argparse

import pandas as pd
from sklearn.metrics import adjusted_rand_score, completeness_score, homogeneity_score

from unipulse.engine import analyze


def evaluate(appeals, departments, truth, prefer_neural=True, verbose=True, mode="hybrid", threshold=None):
    res = analyze(appeals, departments, prefer_neural=prefer_neural, mode=mode, threshold=threshold)
    gt = pd.read_csv(truth, dtype=str)
    m = res.messages.merge(gt, on="id")
    dept = m["problem_no"].map(dict(zip(res.problems.problem_no, res.problems.department)))
    m["pred_dept"] = dept

    ari = adjusted_rand_score(m.problem_id, m.group)
    hom = homogeneity_score(m.problem_id, m.group)
    com = completeness_score(m.problem_id, m.group)

    multi = m[~m.problem_id.str.contains("single")]
    found = 0
    report = []
    for pid, rows in multi.groupby("problem_id"):
        top = rows.group.value_counts()
        share = top.iloc[0] / len(rows)
        g = top.index[0]
        purity = (m[m.group == g].problem_id == pid).mean()
        ok = share >= 0.7 and purity >= 0.9
        found += ok
        report.append((pid, len(rows), f"{share:.0%}", f"{purity:.0%}", "✓" if ok else "✗"))
    routed = m[m.department.fillna("") != ""]
    # «D13|D05» в разметке: допустим любой из исполнителей
    ok_dept = [str(p) in str(t).split("|") for t, p in zip(routed.department, routed.pred_dept)]
    dept_acc = sum(ok_dept) / max(len(ok_dept), 1)

    if verbose:
        print(f"Модель смысла: {res.model_kind}   время анализа: {res.seconds:.2f} с на {len(m)} сообщений")
        print(f"ARI={ari:.3f}  Homogeneity={hom:.3f}  Completeness={com:.3f}")
        print(f"Найдено проблем: {found}/{len(report)}   Маршрутизация: {dept_acc:.1%}")
        print(f"Тема по правилам: {res.stats['by_rule']}, по ML: {res.stats['by_ml']}, "
              f"не распознано: {res.stats['unknown']}")
        print("\nПроблема                  сообщ.  собрано  чистота")
        for r in report:
            print(f"{r[0]:<26}{r[1]:>5}   {r[2]:>6}   {r[3]:>6}  {r[4]}")
    return dict(ari=ari, hom=hom, com=com, found=found, total=len(report), dept=dept_acc, res=res, m=m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--appeals", default="data/appeals.csv")
    ap.add_argument("--departments", default="data/departments.csv")
    ap.add_argument("--truth", default="data/ground_truth.csv")
    ap.add_argument("--no-neural", action="store_true")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic"],
                    help="hybrid — основной режим; semantic — эксперимент «всё группирует ИИ»")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    evaluate(a.appeals, a.departments, a.truth, prefer_neural=not a.no_neural, mode=a.mode, threshold=a.threshold)
