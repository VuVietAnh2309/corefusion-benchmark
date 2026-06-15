"""
Generate final LaTeX benchmark tables with all 17 models × 3 datasets.
Reads from eval output files and outputs complete LaTeX table sections.
"""
import re

METRICS = ['EN', 'MI', 'FMI', 'CC', 'SCD', 'VIF', 'VIFF', 'Qabf', 'SF', 'AG', 'SSIM', 'MSSIM', 'SD', 'MLI', 'PSNR']

METHOD_NAMES = {
    'CDDFuse_IVF': r'CDDFuse\textsubscript{IVF}',
    'CDDFuse_MIF': r'CDDFuse\textsubscript{MIF}',
    'MambaDFuse': 'MambaDFuse',
    'SwinFusion': 'SwinFusion',
    'LRFNet': 'LRFNet',
    'IFCNN': 'IFCNN',
    'EMMA': 'EMMA',
    'DDFM': 'DDFM',
    'MUFusion': 'MUFusion',
    'NestFuse': 'NestFuse',
    'DIDFuse': 'DIDFuse',
    'EFCNet': 'EFCNet',
    'LWNet': 'LWNet',
    'MLFuse': 'MLFuse',
    'MMIF-INet': 'MMIF-INet',
    'ReCoNet': 'ReCoNet',
    'IF-FILM': 'IF-FILM',
}

METHOD_ORDER = [
    'CDDFuse_IVF', 'CDDFuse_MIF', 'MambaDFuse', 'SwinFusion',
    'LRFNet', 'IFCNN', 'EMMA', 'DDFM', 'MUFusion', 'NestFuse', 'DIDFuse',
    'EFCNet', 'LWNet', 'MLFuse', 'MMIF-INet', 'ReCoNet', 'IF-FILM',
]


def parse_eval_output(filepath, target_dataset=None):
    results = {}
    current_model = None
    current_dataset = None
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            m = re.match(r'Model:\s+(\S+)', line)
            if m:
                current_model = m.group(1)
                continue
            m = re.match(r'Dataset:\s+(\S+)', line)
            if m:
                current_dataset = m.group(1)
                continue
            if 'AVERAGE' in line and current_model:
                if target_dataset and current_dataset != target_dataset:
                    current_model = None
                    continue
                parts = line.split()
                idx = parts.index('AVERAGE') + 1
                vals = [float(x) for x in parts[idx:idx+15]]
                if len(vals) == 15:
                    results[current_model] = vals
                current_model = None
    return results


def find_best(results, method_order):
    best = {}
    for i in range(15):
        vals = [results[m][i] for m in method_order if m in results]
        if vals:
            best[i] = max(vals)
    return best


def format_val(val, metric_idx):
    # Metrics: 0=EN, 1=MI, 2=FMI, 3=CC, 4=SCD, 5=VIF, 6=VIFF, 7=Qabf,
    #          8=SF, 9=AG, 10=SSIM, 11=MSSIM, 12=SD, 13=MLI, 14=PSNR
    if metric_idx == 14:  # PSNR
        return f"{val:.2f}"
    return f"{val:.4f}"


def generate_table(results, dataset_label, method_order):
    best = find_best(results, method_order)
    lines = []
    lines.append(r"% " + "─" * 68)
    lines.append(f"%  TABLE — {dataset_label}")
    lines.append(r"% " + "─" * 68)
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Quantitative comparison on \textbf{{{dataset_label}}} (24 pairs). All metrics are higher-is-better ($\uparrow$). \textbf{{Bold}} = best per column.}}")
    lines.append(rf"\label{{tab:{dataset_label.lower().replace('-','')}}}")
    lines.append(r"\setlength{\tabcolsep}{2.5pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.1}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\textwidth}{!}{%")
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

    for model in method_order:
        if model not in results:
            continue
        vals = results[model]
        display = METHOD_NAMES.get(model, model)
        cells = []
        for i in range(15):
            s = format_val(vals[i], i)
            if abs(vals[i] - best[i]) < 1e-6:
                s = rf"\best{{{s}}}"
            cells.append(s)
        lines.append(f"{display} & " + " & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


if __name__ == '__main__':
    import os
    base = "/tmp/claude-1002/-data2-anhvv-ai-nlp-rs/a340dc60-b2ff-46ef-a076-edcca986ca22/tasks"

    # New eval files (all 17 models, including CDDFuse, with aligned metrics)
    main_files = {
        'CT-MRI':    os.path.join(base, "bpq06w6m8.output"),
        'PET-MRI':   os.path.join(base, "bvzftkgqm.output"),
        'SPECT-MRI': os.path.join(base, "b2ej2cdwd.output"),
    }

    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        results = parse_eval_output(main_files[ds])
        print(generate_table(results, ds, METHOD_ORDER))
        print()
