"""
Parse eval output files and generate LaTeX benchmark tables.
Metrics order: EN, MI, FMI, CC, SCD, VIF, VIFF, Qabf, SF, AG, SSIM, MSSIM, SD, MLI, PSNR
"""
import re
import sys

# Metric names for table header
METRICS = ['EN', 'MI', 'FMI', 'CC', 'SCD', 'VIF', 'VIFF', 'Qabf', 'SF', 'AG', 'SSIM', 'MSSIM', 'SD', 'MLI', 'PSNR']

# Display names for methods
METHOD_NAMES = {
    'MambaDFuse': 'MambaDFuse',
    'CDDFuse_IVF': r'CDDFuse\textsubscript{IVF}',
    'CDDFuse_MIF': r'CDDFuse\textsubscript{MIF}',
    'SwinFusion': 'SwinFusion',
    'IFCNN': 'IFCNN',
    'NestFuse': 'NestFuse',
    'MUFusion': 'MUFusion',
    'LRFNet': 'LRFNet',
    'EMMA': 'EMMA',
    'DDFM': 'DDFM',
    'DIDFuse': 'DIDFuse',
    'EFCNet': 'EFCNet',
    'LWNet': 'LWNet',
    'MLFuse': 'MLFuse',
    'MMIF-INet': 'MMIF-INet',
    'ReCoNet': 'ReCoNet',
    'IF-FILM': 'IF-FILM',
}

# Order of methods in table
METHOD_ORDER = [
    'CDDFuse_IVF', 'CDDFuse_MIF', 'MambaDFuse', 'SwinFusion',
    'LRFNet', 'IFCNN', 'EMMA', 'DDFM', 'MUFusion', 'NestFuse', 'DIDFuse',
    'EFCNet', 'LWNet', 'MLFuse', 'MMIF-INet', 'ReCoNet', 'IF-FILM',
]


def parse_eval_output(filepath):
    """Parse eval output file, return dict of model_name -> list of 15 floats."""
    results = {}
    current_model = None

    with open(filepath) as f:
        for line in f:
            line = line.strip()
            m = re.match(r'Model:\s+(\S+)', line)
            if m:
                current_model = m.group(1)
                continue
            if 'AVERAGE' in line and current_model:
                parts = line.split()
                idx = parts.index('AVERAGE') + 1
                vals = [float(x) for x in parts[idx:idx+15]]
                if len(vals) == 15:
                    results[current_model] = vals
                current_model = None
    return results


def find_best(results, method_order):
    """Find best value per metric (highest). Returns dict metric_idx -> best_val."""
    best = {}
    for i in range(15):
        vals = [results[m][i] for m in method_order if m in results]
        if vals:
            best[i] = max(vals)
    return best


def format_val(val, metric_idx):
    """Format value based on metric type."""
    # Metrics with typically small values (0-1 range): FMI, CC, VIF, VIFF, Qabf, MSSIM
    if metric_idx in [2, 3, 5, 6, 7, 11]:  # FMI, CC, VIF, VIFF, Qabf, MSSIM
        return f"{val:.4f}"
    elif metric_idx in [0, 1, 4, 10]:  # EN, MI, SCD, SSIM
        return f"{val:.4f}"
    elif metric_idx in [8, 9, 12, 13, 14]:  # SF, AG, SD, MLI, PSNR
        return f"{val:.2f}"
    return f"{val:.4f}"


def generate_table(results, dataset_label, dataset_pairs, method_order):
    """Generate LaTeX table."""
    best = find_best(results, method_order)

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Quantitative comparison on \textbf{{{dataset_label}}} ({dataset_pairs} pairs). Best results are in \textbf{{bold}}.}}")
    lines.append(rf"\label{{tab:{dataset_label.lower().replace('-','')}}}")
    lines.append(r"\setlength{\tabcolsep}{2.5pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.1}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\textwidth}{!}{%")

    # Header
    lines.append(r"\begin{tabular}{l | ccc | cccc | cccc | cc | ccc}")
    lines.append(r"\toprule")
    lines.append(r" &")
    lines.append(r"\multicolumn{3}{c|}{\textbf{Info Theory}} &")
    lines.append(r"\multicolumn{4}{c|}{\textbf{Fidelity}} &")
    lines.append(r"\multicolumn{4}{c|}{\textbf{Edge/Freq}} &")
    lines.append(r"\multicolumn{2}{c|}{\textbf{Struct Sim}} &")
    lines.append(r"\multicolumn{3}{c}{\textbf{Statistics}} \\")
    lines.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-14}\cmidrule(lr){15-17}")
    lines.append(r"\textbf{Method} &")
    lines.append(r"\rot{EN} & \rot{MI} & \rot{FMI} &")
    lines.append(r"\rot{CC} & \rot{SCD} & \rot{VIF} & \rot{VIFF} &")
    lines.append(r"\rot{$Q^{AB/F}$} & \rot{SF} & \rot{AG} & \rot{SSIM} &")
    lines.append(r"\rot{MS-SSIM} &")
    lines.append(r"\rot{SD} & \rot{MLI} & \rot{PSNR} \\")
    lines.append(r"\midrule")

    # Split: old models first, then new models after \midrule
    old_models = ['CDDFuse_IVF', 'CDDFuse_MIF', 'MambaDFuse', 'SwinFusion',
                  'LRFNet', 'IFCNN', 'EMMA', 'DDFM', 'MUFusion', 'NestFuse', 'DIDFuse']
    new_models = ['EFCNet', 'LWNet', 'MLFuse', 'MMIF-INet', 'ReCoNet', 'IF-FILM']

    added_sep = False
    for model in method_order:
        if model not in results:
            continue
        if not added_sep and model in new_models:
            lines.append(r"\midrule")
            added_sep = True

        vals = results[model]
        display = METHOD_NAMES.get(model, model)

        # Reorder: EN(0), MI(1), FMI(2), CC(3), SCD(4), VIF(5), VIFF(6), Qabf(7), SF(8), AG(9), SSIM(10), MSSIM(11), SD(12), MLI(13), PSNR(14)
        cells = []
        for i in range(15):
            s = format_val(vals[i], i)
            if abs(vals[i] - best[i]) < 1e-6:
                s = rf"\best{{{s}}}"
            cells.append(s)

        line = f"{display} & " + " & ".join(cells) + r" \\"
        lines.append(line)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


if __name__ == '__main__':
    import os
    base = "/tmp/claude-1002/-data2-anhvv-ai-nlp-rs/a340dc60-b2ff-46ef-a076-edcca986ca22/tasks"

    files = {
        'CT-MRI':    os.path.join(base, "b3zneaoak.output"),
        'PET-MRI':   os.path.join(base, "bsknh4r7h.output"),
        'SPECT-MRI': os.path.join(base, "baclpsdxm.output"),
    }

    for ds, fpath in files.items():
        if os.path.exists(fpath):
            results = parse_eval_output(fpath)
            print(f"\n% {'='*60}")
            print(f"% {ds}")
            print(f"% {'='*60}")
            table = generate_table(results, ds, 24, METHOD_ORDER)
            print(table)
            print()
