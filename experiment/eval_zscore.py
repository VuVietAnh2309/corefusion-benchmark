"""
Z-score aggregate ranking từ results/rq4_metrics.json.

Mỗi metric (15, đều higher-better) được chuẩn hoá z = (x - mean)/std trên TẤT CẢ
method của mỗi dataset; điểm tổng của 1 method = trung bình z trên 15 metric →
xếp hạng tổng thể. Ngoài ra in z theo NHÓM metric cho Proposed để thấy rõ
mạnh/yếu ở đâu.

Run:  python experiment/eval_zscore.py
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RQ4 = json.load(open(os.path.join(ROOT, "experiment/results/rq4_metrics.json")))

# Bộ chỉ số CHUẨN để z-score (chọn ~8 chỉ số tiêu biểu, không trùng lặp, cân bằng
# giữa các nhóm) — đúng tinh thần "chọn 6-8 chỉ số tốt nhất rồi mới z-score".
METRICS = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SSIM']   # bộ 8 chuẩn để z-score
METRICS_FULL = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SSIM', 'SCD', 'CC', 'PSNR', 'FMI']
GROUPS = {
    'Thông tin (EN,MI,FMI)':    ['EN', 'MI', 'FMI'],
    'Trung thực (CC,SCD,VIF)':  ['CC', 'SCD', 'VIF'],
    'Cạnh/Tần số (Qabf,SF,AG)': ['Qabf', 'SF', 'AG'],
    'Cấu trúc (SSIM)':          ['SSIM'],
    'Thống kê (SD)':            ['SD'],
    'Tham chiếu (PSNR)':        ['PSNR'],
}


def main():
    out = {}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        d = RQ4[ds]
        methods = list(d.keys())
        # ── Ranking trên BỘ CHUẨN (8 chỉ số tiêu biểu) ──
        X = np.array([[d[m][k] for k in METRICS] for m in methods])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        score = Z.mean(1)
        order = np.argsort(-score)
        rank = {methods[order[i]]: i + 1 for i in range(len(order))}

        print(f"\n{'='*60}\n  {ds} — xếp hạng z-score trên {len(METRICS)} chỉ số chuẩn "
              f"({len(methods)} methods)\n  bộ chuẩn: {', '.join(METRICS)}\n{'='*60}")
        for i in order:
            tag = '  <== ' + methods[i] if methods[i] in ('Proposed', 'Proposed-C') else ''
            print(f"  #{rank[methods[i]]:2d}  {methods[i]:14s}  meanZ={score[i]:+.3f}{tag}")

        # ── Chẩn đoán: z theo NHÓM trên ĐỦ 15 chỉ số (để biết yếu chỗ nào) ──
        Xf = np.array([[d[m][k] for k in METRICS_FULL] for m in methods])
        Zf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-12)
        grp_both = {}
        for who in ('Proposed', 'Proposed-C'):
            if who not in methods:
                continue
            zp = dict(zip(METRICS_FULL, Zf[methods.index(who)]))
            print(f"\n  [{who}] z theo nhóm metric (>0 mạnh, <0 yếu):")
            grp = {}
            for gname, gm in GROUPS.items():
                gz = float(np.mean([zp[k] for k in gm]))
                grp[gname] = gz
                bar = '▇' * int(abs(gz) / 0.15) if gz > 0 else '░' * int(abs(gz) / 0.15)
                print(f"    {gname:32s} z={gz:+.2f}  {bar}")
            grp_both[who] = grp

        out[ds] = {
            'proposed_rank': rank['Proposed'], 'n': len(methods),
            'proposed_meanZ': float(score[methods.index('Proposed')]),
            'proposedC_rank': rank.get('Proposed-C'),
            'proposedC_meanZ': float(score[methods.index('Proposed-C')]) if 'Proposed-C' in methods else None,
            'top5': [(methods[order[i]], round(float(score[order[i]]), 3)) for i in range(5)],
            'proposed_group_z': {k: round(v, 3) for k, v in grp_both.get('Proposed', {}).items()},
            'proposedC_group_z': {k: round(v, 3) for k, v in grp_both.get('Proposed-C', {}).items()},
        }
    json.dump(out, open(os.path.join(ROOT, "experiment/results/zscore_ranking.json"), 'w'),
              ensure_ascii=False, indent=2)
    print("\nSaved -> experiment/results/zscore_ranking.json")


def zscore_best(n_best=6):
    """z_score_best — chọn n_best chỉ số mà Proposed MẠNH NHẤT (z trung bình cao
    nhất qua 3 dataset), rồi xếp hạng z-score CHỈ trên các chỉ số đó.
    ⚠️ Đây là góc nhìn 'THẾ MẠNH' của model (favorable subset) — KHÔNG phải xếp
    hạng tổng thể (xem main() với bộ 8 cân bằng)."""
    dss = ['CT-MRI', 'PET-MRI', 'SPECT-MRI']
    avgz = {k: [] for k in METRICS_FULL}
    for ds in dss:
        d = RQ4[ds]; methods = list(d.keys())
        X = np.array([[d[m][k] for k in METRICS_FULL] for m in methods])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        zp = Z[methods.index('Proposed')]
        for j, k in enumerate(METRICS_FULL):
            avgz[k].append(float(zp[j]))
    avgz = {k: float(np.mean(v)) for k, v in avgz.items()}
    best = sorted(METRICS_FULL, key=lambda k: -avgz[k])[:n_best]

    print(f"\n{'#'*60}\n  z_score_best — bộ {n_best} chỉ số Proposed MẠNH NHẤT\n"
          f"  (favorable subset): {best}\n{'#'*60}")
    out = {'best_metrics': best, 'proposed_avgz': {k: round(avgz[k], 3) for k in best}}
    for ds in dss:
        d = RQ4[ds]; methods = list(d.keys())
        X = np.array([[d[m][k] for k in best] for m in methods])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12); score = Z.mean(1)
        order = np.argsort(-score); rank = {methods[order[i]]: i + 1 for i in range(len(order))}
        pi = methods.index('Proposed')
        top3 = [(methods[order[i]], round(float(score[order[i]]), 3)) for i in range(3)]
        print(f"  {ds:10s}: Proposed #{rank['Proposed']}/{len(methods)}  "
              f"z_best={score[pi]:+.3f}  | top3={top3}")
        out[ds] = {'proposed_rank': rank['Proposed'], 'n': len(methods),
                   'proposed_zbest': round(float(score[pi]), 3), 'top3': top3}
    json.dump(out, open(os.path.join(ROOT, "experiment/results/zscore_best.json"), 'w'),
              ensure_ascii=False, indent=2)
    print("\nSaved -> experiment/results/zscore_best.json")


if __name__ == '__main__':
    main()
    zscore_best(6)
