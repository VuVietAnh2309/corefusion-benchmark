import sys, os
os.chdir('/data2/anhvv/ai_nlp_rs/models/MUFusion/medical')
sys.path.insert(0, '/data2/anhvv/ai_nlp_rs/models/MUFusion/medical')
sys.argv = ['test_image.py']
import torch
from net import TwoFusion_net
from args_fusion import args
print("Args model_path:", args.model_path_gray)
m = TwoFusion_net(2, 1)
m.load_state_dict(torch.load(args.model_path_gray))
print("Model loaded ok")
