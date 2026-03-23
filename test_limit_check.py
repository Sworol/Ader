from configs import get_cfg
from argparse import Namespace

class MockOpt:
    def __init__(self):
        self.cfg_path = 'configs.vitad.vitad_realiad'
        self.mode = 'test'
        self.sleep = -1
        self.memory = -1
        self.dist_url = 'env://'
        self.logger_rank = 0
        self.opts = ['data.test_limit=50']

opt = MockOpt()
cfg = get_cfg(opt)

from data.ad_dataset import RealIAD
dataset = RealIAD(cfg, train=False)
print(f"Total test samples with limit 50 per class: {len(dataset)}")
