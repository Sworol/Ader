"""Minimal test config for checkpoint save verification - runs 2 iterations only."""
from configs.__base__ import *

class cfg(cfg_common, cfg_dataset_default):
    def __init__(self):
        cfg_common.__init__(self)
        cfg_dataset_default.__init__(self)

        # 关键设置：只运行 2 次迭代就结束
        self.seed = 42
        self.size = 32
        self.epoch_full = 1
        self.warmup_epochs = 0
        self.test_start_epoch = self.epoch_full
        self.test_per_epoch = 1
        self.batch_train = 2
        self.batch_test_per = 2
        self.lr = 0.001
        self.weight_decay = 0

        # 只运行 2 次迭代
        self.iter_full = 2

        self.metrics = ['mAUROC_sp_max']

        # 数据 - 使用 CIFAR10 作为快速测试
        self.data.type = 'Cifar10'
        self.data.root = '/tmp/cifar10_test'
        self.data.cls_names = ['test']

        self.data.train_transforms = [
            dict(type='ToTensor'),
            dict(type='Normalize', mean=[0.5]*3, std=[0.5]*3, inplace=True),
        ]
        self.data.test_transforms = self.data.train_transforms
        self.data.target_transforms = [
            dict(type='ToTensor'),
        ]

        # 简单模型
        self.model = dict(
            name='simplenet',
            kwargs=dict(pretrained=False, checkpoint_path='', strict=False)
        )

        # 简化 evaluator
        self.evaluator.kwargs = dict(metrics=self.metrics, pooling_ks=None, max_step_aupro=10)

        # 优化器
        self.optim.lr = self.lr
        self.optim.kwargs = dict(name='adam', betas=(0.9, 0.999))

        # 训练器 - 关键：logdir 用临时目录
        self.trainer.name = 'SimpleNetTrainer'
        self.trainer.logdir_sub = '_test_checkpoint'
        self.trainer.resume_dir = ''
        self.trainer.epoch_full = self.epoch_full
        self.trainer.iter_full = self.iter_full
        self.trainer.scheduler_kwargs = dict(
            name='step', lr_min=0, warmup_lr=0, warmup_iters=0,
            warmup_epochs=0, decay_epochs=1, decay_rate=0.1, use_iters=True)
        self.trainer.mixup_kwargs = dict(prob=0.0)
        self.trainer.test_start_epoch = self.test_start_epoch
        self.trainer.test_per_epoch = self.test_per_epoch
        self.trainer.data.batch_size = self.batch_train
        self.trainer.data.batch_size_per_gpu_test = self.batch_test_per

        # Loss
        self.loss.loss_terms = [
            dict(type='L2Loss', name='pixel', lam=1.0),
        ]

        # 日志 - 每次迭代都记录
        self.logging.train_log_per = 1
        self.logging.train_reset_log_per = 999999

        self.logging.log_terms_train = [
            dict(name='batch_t', fmt=':>5.3f', add_name='avg'),
            dict(name='lr', fmt=':>7.6f'),
            dict(name='pixel', suffixes=[''], fmt=':>5.3f', add_name='avg'),
        ]
