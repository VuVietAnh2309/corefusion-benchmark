"""
Run inference on Pairs_Evaluate dataset (MRI + Y → fused)
=========================================================
Usage:
    python run_inference.py                  # chạy tất cả
    python run_inference.py --model NestFuse # chạy 1 model
    python run_inference.py --list           # liệt kê model available

Output: datasets/Pairs_Evaluate/results/<ModelName>/
"""

import os
import sys
import shutil
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))

DATASET_CONFIG = {
    'Pairs_Evaluate': {
        'src1': 'datasets/Pairs_Evaluate/MRI',
        'src2': 'datasets/Pairs_Evaluate/Y',
        'out':  'datasets/Pairs_Evaluate/results',
    },
    'CT-MRI': {
        'src1': 'datasets/anhvv/data_CT-MRI/test/CT',
        'src2': 'datasets/anhvv/data_CT-MRI/test/MRI',
        'out':  'datasets/results/CT-MRI',
    },
    'PET-MRI': {
        'src1': 'datasets/anhvv/data_PET-MRI/test/PET',
        'src2': 'datasets/anhvv/data_PET-MRI/test/MRI',
        'out':  'datasets/results/PET-MRI',
    },
    'SPECT-MRI': {
        'src1': 'datasets/anhvv/data_SPECT-MRI/test/SPECT',
        'src2': 'datasets/anhvv/data_SPECT-MRI/test/MRI',
        'out':  'datasets/results/SPECT-MRI',
    },
}

# Defaults — overridden by --dataset arg in main()
SRC1     = os.path.join(ROOT, DATASET_CONFIG['Pairs_Evaluate']['src1'])
SRC2     = os.path.join(ROOT, DATASET_CONFIG['Pairs_Evaluate']['src2'])
OUT_BASE = os.path.join(ROOT, DATASET_CONFIG['Pairs_Evaluate']['out'])

ENV_DEFAULT = 'ai_nlp_rs'   # torch 2.x — dùng cho model đơn giản
ENV_MRI     = 'mri'         # torch 1.13 — dùng cho model cần torchvision nms


def run(cmd, cwd=None, env=ENV_DEFAULT):
    print(f"\n  [{env}] $ {cmd}")
    result = subprocess.run(
        f"conda run -n {env} {cmd}",
        shell=True, cwd=cwd or ROOT
    )
    return result.returncode == 0


def out(model_name):
    p = os.path.join(OUT_BASE, model_name)
    os.makedirs(p, exist_ok=True)
    return p


def symlink_data(dst_dir1, dst_dir2):
    """Symlink SRC1→dst_dir1, SRC2→dst_dir2 (skip if exists)."""
    os.makedirs(dst_dir1, exist_ok=True)
    os.makedirs(dst_dir2, exist_ok=True)
    for fname in os.listdir(SRC1):
        dst = os.path.join(dst_dir1, fname)
        if not os.path.exists(dst):
            os.symlink(os.path.join(SRC1, fname), dst)
    for fname in os.listdir(SRC2):
        dst = os.path.join(dst_dir2, fname)
        if not os.path.exists(dst):
            os.symlink(os.path.join(SRC2, fname), dst)


# ──────────────────────────────────────────────────────────────
# Models using infer_medical.py interface (ai_nlp_rs env)
# ──────────────────────────────────────────────────────────────

def run_NestFuse():
    cwd = os.path.join(ROOT, 'models/NestFuse')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('NestFuse')}", cwd)

def run_IFCNN():
    cwd = os.path.join(ROOT, 'models/IFCNN/Code')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('IFCNN')}", cwd)

def run_EMMA():
    cwd = os.path.join(ROOT, 'models/EMMA')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('EMMA')}", cwd)

def run_LRFNet():
    cwd = os.path.join(ROOT, 'models/LRFNet')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('LRFNet')}", cwd)

def run_DIDFuse():
    cwd = os.path.join(ROOT, 'models/DIDFuse')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('DIDFuse')}", cwd)


# ──────────────────────────────────────────────────────────────
# Models needing mri env (torch 1.13, torchvision 0.14)
# ──────────────────────────────────────────────────────────────

def run_MUFusion():
    cwd = os.path.join(ROOT, 'models/MUFusion/medical')
    script = f"""
import sys, os
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
sys.argv = ['test_image.py']
import torch
import numpy as np
from torch.autograd import Variable
from net import TwoFusion_net
from imageio import imread, imsave
from args_fusion import args

def load_model(path, input_nc, output_nc):
    from net import TwoFusion_net
    m = TwoFusion_net(input_nc, output_nc)
    m.load_state_dict(torch.load(path))
    m.eval()
    return m

def fuse(model, ir_path, vi_path, out_path):
    ir_img = imread(ir_path, mode='L') / 255.0
    vi_img = imread(vi_path, mode='L') / 255.0
    h, w = vi_img.shape
    ps = args.PATCH_SIZE
    patches_ir, patches_vi = [], []
    for i in range(0, h-ps+1, ps-4):
        for j in range(0, w-ps+1, ps-4):
            patches_ir.append(np.resize(ir_img[i:i+ps, j:j+ps], [1,ps,ps]))
            patches_vi.append(np.resize(vi_img[i:i+ps, j:j+ps], [1,ps,ps]))
    for i in range(0, h-ps+1, ps-4):
        patches_ir.append(np.resize(ir_img[i:i+ps, w-ps:w], [1,ps,ps]))
        patches_vi.append(np.resize(vi_img[i:i+ps, w-ps:w], [1,ps,ps]))
    for j in range(0, w-ps+1, ps-4):
        patches_ir.append(np.resize(ir_img[h-ps:h, j:j+ps], [1,ps,ps]))
        patches_vi.append(np.resize(vi_img[h-ps:h, j:j+ps], [1,ps,ps]))
    patches_ir.append(np.resize(ir_img[h-ps:h, w-ps:w], [1,ps,ps]))
    patches_vi.append(np.resize(vi_img[h-ps:h, w-ps:w], [1,ps,ps]))
    ir_t = Variable(torch.from_numpy(np.stack(patches_ir)).float().cuda(args.device), requires_grad=False)
    vi_t = Variable(torch.from_numpy(np.stack(patches_vi)).float().cuda(args.device), requires_grad=False)
    model = model.float().cuda(args.device)
    img = torch.cat([ir_t, vi_t], 1)
    en = model.encoder(img)
    out_t = model.decoder(en)[0].detach().cpu().numpy()
    fused = np.zeros((h, w)); cnt = np.zeros((h, w)); idx = 0
    for i in range(0, h-ps+1, ps-4):
        for j in range(0, w-ps+1, ps-4):
            fused[i:i+ps, j:j+ps] += out_t[idx][0]; cnt[i:i+ps, j:j+ps] += 1; idx+=1
    for i in range(0, h-ps+1, ps-4):
        fused[i:i+ps, w-ps:w] += out_t[idx][0]; cnt[i:i+ps, w-ps:w] += 1; idx+=1
    for j in range(0, w-ps+1, ps-4):
        fused[h-ps:h, j:j+ps] += out_t[idx][0]; cnt[h-ps:h, j:j+ps] += 1; idx+=1
    fused[h-ps:h, w-ps:w] += out_t[idx][0]; cnt[h-ps:h, w-ps:w] += 1
    fused = (fused / cnt * 255).clip(0, 255).astype('uint8')
    imsave(out_path, fused)

model = load_model(args.model_path_gray, 2, 1)
src1 = '{SRC1}'
src2 = '{SRC2}'
out_dir = '{out("MUFusion")}'
os.makedirs(out_dir, exist_ok=True)
valid = ('.png', '.jpg', '.jpeg', '.bmp')
for fname in sorted(os.listdir(src1)):
    if not fname.lower().endswith(valid): continue
    p1 = os.path.join(src1, fname)
    p2 = os.path.join(src2, fname)
    if not os.path.exists(p2): continue
    out_path = os.path.join(out_dir, os.path.splitext(fname)[0]+'.png')
    fuse(model, p1, p2, out_path)
    print(f'  {{fname}} -> done')
print('MUFusion done')
"""
    tmp = os.path.join(ROOT, '_tmp_mufusion.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok

def run_CDDFuse():
    cwd = os.path.join(ROOT, 'models/CDDFuse')
    # Symlink Pairs_Evaluate into CDDFuse test_img structure: MRI_Y/MRI + MRI_Y/Y
    test_img_dir = os.path.join(cwd, 'test_img/MRI_Y')
    symlink_data(os.path.join(test_img_dir, 'MRI'), os.path.join(test_img_dir, 'Y'))
    script = f"""
import sys, os
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
import numpy as np
import torch, torch.nn as nn
from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
from utils.img_read_save import img_save, image_read_cv2

ckpt_path = 'models/CDDFuse_MIF.pth'
test_folder = 'test_img/MRI_Y'
out_dir = '{out("CDDFuse")}'
os.makedirs(out_dir, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
BaseFuseLayer = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(device)
DetailFuseLayer = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)

ckpt = torch.load(ckpt_path, map_location=device)
Encoder.load_state_dict(ckpt['DIDF_Encoder'])
Decoder.load_state_dict(ckpt['DIDF_Decoder'])
BaseFuseLayer.load_state_dict(ckpt['BaseFuseLayer'])
DetailFuseLayer.load_state_dict(ckpt['DetailFuseLayer'])
Encoder.eval(); Decoder.eval(); BaseFuseLayer.eval(); DetailFuseLayer.eval()

with torch.no_grad():
    for img_name in os.listdir(os.path.join(test_folder, 'MRI')):
        mri_path = os.path.join(test_folder, 'MRI', img_name)
        y_path = os.path.join(test_folder, 'Y', img_name)
        if not os.path.exists(y_path): continue
        data_MRI = torch.FloatTensor(image_read_cv2(mri_path, 'GRAY')[np.newaxis, np.newaxis]/255.0).to(device)
        data_Y   = torch.FloatTensor(image_read_cv2(y_path, 'GRAY')[np.newaxis, np.newaxis]/255.0).to(device)
        f_B, f_D, _ = Encoder(data_MRI)
        f_IB, f_ID, _ = Encoder(data_Y)
        fB = BaseFuseLayer(f_B + f_IB)
        fD = DetailFuseLayer(f_D + f_ID)
        fused, _ = Decoder(None, fB, fD)
        fused = (fused - fused.min()) / (fused.max() - fused.min())
        fi = np.squeeze((fused * 255).cpu().numpy()).astype('uint8')
        img_save(fi, img_name.split('.')[0], out_dir)
        print(f'  {{img_name}} -> done')
print('CDDFuse done')
"""
    tmp = os.path.join(ROOT, '_tmp_cddfuse.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok

def run_TCMoA():
    import yaml
    cwd = os.path.join(ROOT, 'models/TC-MoA')
    config_path = os.path.join(cwd, 'config/predict.yaml')
    ckpt_dir = os.path.join(cwd, 'checkpoint')

    # Tạo thư mục dataset theo cấu trúc MandP: vi/ + ir/
    dataset_dir = os.path.join(cwd, 'dataset/test/Pairs_Evaluate')
    symlink_data(os.path.join(dataset_dir, 'vi'), os.path.join(dataset_dir, 'ir'))

    # Patch config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg_orig = dict(cfg)
    cfg['EvalDataSet'] = {'Pairs_Evaluate': dataset_dir}
    cfg['chkpt_dir'] = ckpt_dir
    cfg['ckpt_dict'] = {'tcmoa.pth': 'Base'}
    cfg['result_path'] = out('TC-MoA') + '/'
    with open(config_path, 'w') as f:
        yaml.dump(cfg, f)

    ok = run(f"python main_predict.py --config_path {config_path}", cwd, env=ENV_MRI)

    # Restore config
    with open(config_path, 'w') as f:
        yaml.dump(cfg_orig, f)
    return ok

def run_FusionMamba():
    cwd = os.path.join(ROOT, 'models/FusionMamba')
    script = f"""
import sys, os
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
from test import fusion
fusion('{SRC1}', '{SRC2}', '{out("FusionMamba")}')
"""
    tmp = os.path.join(ROOT, '_tmp_fusionmamba.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok


# ──────────────────────────────────────────────────────────────
# Models needing custom wrappers
# ──────────────────────────────────────────────────────────────

def run_EFCNet():
    """EFCNet: hardcoded paths — viết wrapper chạy trực tiếp."""
    cwd = os.path.join(ROOT, 'models/EFCNet')
    script = f"""
import os, sys, torch, cv2, copy, numpy as np
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
sys.argv = ['config.py']
from config import args
import torchvision.transforms as transforms
from networks.net import MODEL as net
from networks.SmoothEdgeExtra import SmoothEdgeExtra

device = args.gpu
model = net().to(device).eval()
model.load_state_dict(torch.load('model_save/model_100.pth', map_location=device))
model1 = SmoothEdgeExtra().to(device).eval()
model1.load_state_dict(torch.load('model_smooth_edge/model_100.pth', map_location=device))

src1 = '{SRC1}'   # Y channel (color source)
src2 = '{SRC2}'   # MRI (gray)  -- note: EFCNet expects color src1
out_dir = '{out("EFCNet")}'
os.makedirs(out_dir, exist_ok=True)
tran = transforms.ToTensor()

for fname in sorted(os.listdir(src2)):
    p2 = os.path.join(src2, fname)
    # Try matching in src1
    p1 = os.path.join(src1, fname)
    if not os.path.exists(p1):
        base = os.path.splitext(fname)[0]
        for ext in ['.png','.bmp','.jpg']:
            c = os.path.join(src1, base+ext)
            if os.path.exists(c): p1 = c; break
    if not os.path.exists(p1): continue

    img_bgr = cv2.imread(p1, 1)
    img_gray = cv2.imread(p2, 0)
    if img_bgr is None or img_gray is None: continue

    # If Y is grayscale, treat as single-channel
    if len(img_bgr.shape) == 2 or img_bgr.shape[2] == 1:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    img_yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    img_y = tran(img_yuv[:,:,0]).unsqueeze(0).to(device)
    img_mri = tran(img_gray).unsqueeze(0).to(device)

    with torch.no_grad():
        img_y = model1(img_y)
        out_t = model(img_y, img_mri)

    out_y = ((out_t[0][0]).detach().cpu().numpy() * 255).astype(np.uint8)
    result_yuv = copy.deepcopy(img_yuv)
    result_yuv[:,:,0] = out_y
    result_bgr = cv2.cvtColor(result_yuv, cv2.COLOR_YUV2BGR)
    cv2.imwrite(os.path.join(out_dir, os.path.splitext(fname)[0]+'.png'), result_bgr)
    print(f'  {{fname}} → done')
"""
    tmp = os.path.join(ROOT, '_tmp_efcnet.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok

def run_MMGFuse():
    """MMGFuse: cần mamba_ssm — thử env mri."""
    cwd = os.path.join(ROOT, 'models/MMGFuse')
    script = f"""
import sys, os
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
import torch, cv2, numpy as np
from models.net import net as MMGFuse

def load_model(path):
    fuse_net = MMGFuse()
    fuse_net.load_state_dict(torch.load(path, map_location='cpu'))
    fuse_net.eval()
    return fuse_net

src1 = '{SRC1}'
src2 = '{SRC2}'
out_dir = '{out("MMGFuse")}'
os.makedirs(out_dir, exist_ok=True)
model = load_model('./pretrained/Final_epoch_50.model')

for fname in sorted(os.listdir(src1)):
    p1 = os.path.join(src1, fname)
    p2 = os.path.join(src2, fname)
    if not os.path.exists(p2):
        base = os.path.splitext(fname)[0]
        for ext in ['.png','.bmp','.jpg']:
            c = os.path.join(src2, base+ext)
            if os.path.exists(c): p2 = c; break
    if not os.path.exists(p2): continue

    img1 = cv2.imread(p1, 0).astype(np.float32) / 255.0
    img2 = cv2.imread(p2, 0).astype(np.float32) / 255.0
    t1 = torch.from_numpy(img1).unsqueeze(0).unsqueeze(0)
    t2 = torch.from_numpy(img2).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        out_t = model(t1, t2)
    result = (out_t[0,0].numpy() * 255).clip(0,255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, os.path.splitext(fname)[0]+'.png'), result)
    print(f'  {{fname}} → done')
"""
    tmp = os.path.join(ROOT, '_tmp_mmgfuse.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok


# ──────────────────────────────────────────────────────────────
# New models with checkpoints
# ──────────────────────────────────────────────────────────────

def run_DDFM():
    cwd = os.path.join(ROOT, 'models/DDFM')
    return run(f"python infer_medical.py --source1 {SRC1} --source2 {SRC2} --output {out('DDFM')}", cwd)


def run_FlexiDFuse():
    cwd = os.path.join(ROOT, 'models/FlexiD-Fuse')
    model_path = os.path.join(cwd, 'weight/FlexiD_Fuse_model_weights.pth')
    dataset_tmp = os.path.join(cwd, 'Dataset/Medical_Image')
    symlink_data(os.path.join(dataset_tmp, 'vi'), os.path.join(dataset_tmp, 'ir'))
    out_dir = out('FlexiD-Fuse')
    ok = run(
        f"python sample.py --model_path {model_path} --test_folder {dataset_tmp} "
        f"--save_dir {out_dir} --image_mode GRAY --output_subdirs recon progress",
        cwd, env=ENV_MRI
    )
    # Move recon/*.png to output root
    recon_dir = os.path.join(out_dir, 'recon')
    if os.path.isdir(recon_dir):
        for f in os.listdir(recon_dir):
            if f.lower().endswith(('.png', '.jpg', '.bmp')):
                shutil.move(os.path.join(recon_dir, f), os.path.join(out_dir, f))
    return ok


def run_MLFuse():
    cwd = os.path.join(ROOT, 'models/MLFuse')
    # MLFuse test() expects files named <prefix><i>.<ext> interleaved in one folder
    # We create a tmp folder with ct<i>.png and mri<i>.png
    tmp_dir = os.path.join(cwd, 'test_dataset/Pairs_Evaluate/')
    os.makedirs(tmp_dir, exist_ok=True)
    fnames = sorted([f for f in os.listdir(SRC1) if f.lower().endswith(('.png', '.jpg', '.bmp'))])
    for i, fname in enumerate(fnames):
        stem = os.path.splitext(fname)[0]
        dst_ct  = os.path.join(tmp_dir, f'ct{i}.png')
        dst_mri = os.path.join(tmp_dir, f'mri{i}.png')
        if not os.path.exists(dst_ct):
            os.symlink(os.path.join(SRC2, fname), dst_ct)
        if not os.path.exists(dst_mri):
            os.symlink(os.path.join(SRC1, fname), dst_mri)
    result_dir = out('MLFuse')
    return run(
        f"python test_gray.py --model_path ./model/model_fuse.pth "
        f"--test_path {tmp_dir} --result_path {result_dir}",
        cwd, env=ENV_MRI
    )


def run_MMIFINet():
    cwd = os.path.join(ROOT, 'models/MMIF-INet')
    # MMIF-INet expects dataset_name folder with MRI/ and PET/ subdirs
    # We map MRI→MRI, Y→PET (closest match for MRI-PET task)
    dataset_tmp = os.path.join(cwd, 'test_data/MRI-PET')
    symlink_data(os.path.join(dataset_tmp, 'MRI'), os.path.join(dataset_tmp, 'PET'))
    script = f"""
import sys, os, torch, builtins
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
# Inject device_ids into builtins so config.py can use it at module level
builtins.device_ids = [0]
import config as c
c.device_ids = [0]
c.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
from test import test
result = test('MRI-PET', '{os.path.join(cwd, "test_data")}', '{out("MMIF-INet")}')
print('Done, time:', result)
"""
    tmp = os.path.join(ROOT, '_tmp_mmifiinet.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    # Move results up from MMIF-INet/MRI-PET/ subdirectory
    sub = os.path.join(out('MMIF-INet'), 'MRI-PET')
    if os.path.isdir(sub):
        for f in os.listdir(sub):
            if f.lower().endswith(('.png', '.jpg', '.bmp')):
                shutil.move(os.path.join(sub, f), os.path.join(out('MMIF-INet'), f))
    return ok


def run_SwinFusion():
    cwd = os.path.join(ROOT, 'models/SwinFusion')
    # --model_path must be the directory containing 10000_G.pth (script appends iter_number + '_G.pth')
    model_dir = os.path.join(cwd, 'Model/Medical_Fusion-PET-MRI/Medical_Fusion/models')
    dataset_tmp = os.path.join(cwd, 'Dataset/testsets/Pairs_Evaluate')
    symlink_data(os.path.join(dataset_tmp, 'MRI'), os.path.join(dataset_tmp, 'Y'))
    ok = run(
        f"python test_swinfusion.py --model_path {model_dir} "
        f"--root_path {os.path.join(cwd, 'Dataset/testsets')} "
        f"--dataset Pairs_Evaluate --A_dir MRI --B_dir Y --in_channel 1",
        cwd, env=ENV_MRI
    )
    # Copy results from SwinFusion's default output dir (named SwinFusion_<dataset>)
    result_src = os.path.join(cwd, 'results/SwinFusion_Pairs_Evaluate')
    if os.path.isdir(result_src):
        for f in os.listdir(result_src):
            if f.lower().endswith(('.png', '.jpg', '.bmp')):
                shutil.copy2(os.path.join(result_src, f), os.path.join(out('SwinFusion'), f))
        ok = True
    return ok


def run_MambaDFuse():
    cwd = os.path.join(ROOT, 'models/MambaDFuse')
    # --model_path must be directory (script appends iter_number + '_G.pth')
    model_dir = os.path.join(cwd, 'Model/Medical_Fusion-PET-MRI/Medical_Fusion/models')
    dataset_tmp = os.path.join(cwd, 'Dataset/testsets/Pairs_Evaluate')
    symlink_data(os.path.join(dataset_tmp, 'MRI'), os.path.join(dataset_tmp, 'Y'))
    ok = run(
        f"python test_MambaDFuse.py --model_path {model_dir} "
        f"--root_path {os.path.join(cwd, 'Dataset/testsets')} "
        f"--dataset Pairs_Evaluate --A_dir MRI --B_dir Y --in_channel 1",
        cwd, env=ENV_MRI
    )
    # Copy results from MambaDFuse's default output dir
    result_src = os.path.join(cwd, 'results/MambaDFuse_Pairs_Evaluate')
    if os.path.isdir(result_src):
        for f in os.listdir(result_src):
            if f.lower().endswith(('.png', '.jpg', '.bmp')):
                shutil.copy2(os.path.join(result_src, f), os.path.join(out('MambaDFuse'), f))
        ok = True
    return ok


def run_LWNet():
    cwd = os.path.join(ROOT, 'models/LWNet/LWNet')
    ckpt = os.path.join(cwd, 'model_save-CT/model_10-CT.pth')
    script = f"""
import sys, os, torch, cv2, copy, numpy as np
os.chdir('{cwd}')
sys.path.insert(0, '{cwd}')
sys.argv = ['Test.py']
from config import args
import torchvision.transforms as transforms
from Network.net import Net as MODEL

device = args.gpu
model = MODEL().to(device)
model.load_state_dict(torch.load('{ckpt}', map_location=device))
model.eval()

src1 = '{SRC1}'  # MRI (grayscale)
src2 = '{SRC2}'  # Y (grayscale)
out_dir = '{out("LWNet")}'
os.makedirs(out_dir, exist_ok=True)
tran = transforms.ToTensor()
valid = ('.png', '.jpg', '.jpeg', '.bmp')

for fname in sorted(os.listdir(src1)):
    if not fname.lower().endswith(valid): continue
    p1 = os.path.join(src1, fname)
    p2 = os.path.join(src2, fname)
    if not os.path.exists(p2): continue
    img_mri = cv2.imread(p1, 0)
    img_y   = cv2.imread(p2, 0)
    if img_mri is None or img_y is None: continue
    t_mri = tran(img_mri).unsqueeze(0).to(device)
    t_y   = tran(img_y).unsqueeze(0).to(device)
    with torch.no_grad():
        out_t = model(t_mri, t_y)
    out_y = ((out_t[0][0]).detach().cpu().numpy() * 255).clip(0,255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, os.path.splitext(fname)[0]+'.png'), out_y)
    print(f'  {{fname}} -> done')
print('LWNet done')
"""
    tmp = os.path.join(ROOT, '_tmp_lwnet.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok


def run_ReCoNet():
    cwd = os.path.join(ROOT, 'models/ReCoNet')
    ckpt = os.path.join(cwd, 'archive/params.pth')
    out_dir = out('ReCoNet')
    script = f"""
import sys, os, pathlib
sys.path.insert(0, '{cwd}')
os.chdir('{cwd}')
from archive.fuse import Fuse
f = Fuse(checkpoint=pathlib.Path('{ckpt}'))
f(pathlib.Path('{SRC1}'), pathlib.Path('{SRC2}'), pathlib.Path('{out_dir}'))
"""
    tmp = os.path.join(ROOT, '_tmp_reconet.py')
    with open(tmp, 'w') as f:
        f.write(script)
    ok = run(f"python {tmp}", cwd, env=ENV_MRI)
    if os.path.exists(tmp):
        os.remove(tmp)
    return ok


# ──────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────

MODELS = {
    'NestFuse':    run_NestFuse,
    'IFCNN':       run_IFCNN,
    'EMMA':        run_EMMA,
    'LRFNet':      run_LRFNet,
    'DIDFuse':     run_DIDFuse,
    'MUFusion':    run_MUFusion,
    'CDDFuse':     run_CDDFuse,
    'SwinFusion':  run_SwinFusion,
    'MambaDFuse':  run_MambaDFuse,
    'FusionMamba': run_FusionMamba,
    'TC-MoA':      run_TCMoA,
    'EFCNet':      run_EFCNet,
    'MMGFuse':     run_MMGFuse,
    'DDFM':        run_DDFM,
    'FlexiD-Fuse': run_FlexiDFuse,
    'MLFuse':      run_MLFuse,
    'MMIF-INet':   run_MMIFINet,
    'ReCoNet':     run_ReCoNet,
    'LWNet':       run_LWNet,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=list(MODELS.keys()))
    parser.add_argument('--dataset', type=str, default='Pairs_Evaluate', choices=list(DATASET_CONFIG.keys()))
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()

    # Override globals based on selected dataset
    global SRC1, SRC2, OUT_BASE
    cfg = DATASET_CONFIG[args.dataset]
    SRC1     = os.path.join(ROOT, cfg['src1'])
    SRC2     = os.path.join(ROOT, cfg['src2'])
    OUT_BASE = os.path.join(ROOT, cfg['out'])

    if args.list:
        print("Available models:")
        for name in MODELS:
            result_dir = os.path.join(OUT_BASE, name)
            n = len([f for f in os.listdir(result_dir)
                     if f.lower().endswith(('.png','.jpg','.bmp'))])  \
                if os.path.isdir(result_dir) else 0
            status = f"✓ {n} images" if n > 0 else "—"
            print(f"  {name:<15} {status}")
        return

    models_to_run = [args.model] if args.model else list(MODELS.keys())

    print(f"\n{'='*60}")
    print(f"  Source1 (MRI): {SRC1}")
    print(f"  Source2 (Y):   {SRC2}")
    print(f"  Output:        {OUT_BASE}")
    print(f"  Models:        {len(models_to_run)}")
    print(f"{'='*60}")

    results = {}
    for name in models_to_run:
        print(f"\n[{name}] Running inference...")
        try:
            ok = MODELS[name]()
            n = len([f for f in os.listdir(os.path.join(OUT_BASE, name))
                     if f.lower().endswith(('.png','.jpg','.bmp'))]) \
                if os.path.isdir(os.path.join(OUT_BASE, name)) else 0
            results[name] = f"✓ {n} images" if ok and n > 0 else "✗ FAILED"
        except Exception as e:
            results[name] = f"✗ ERROR: {e}"
        print(f"  → {results[name]}")

    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    for name, status in results.items():
        print(f"  {name:<15} {status}")


if __name__ == '__main__':
    os.chdir(ROOT)
    main()
