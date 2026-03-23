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
        self.opts = ['data.test_limit=50', 'model.kwargs.pretrained=False', 'model_t.kwargs.pretrained=False', 'model_t.kwargs.checkpoint_path="runs/Real-IAD-weights/vitad/net.pth"']

opt = MockOpt()
cfg = get_cfg(opt)

print(cfg.model_t.kwargs)
