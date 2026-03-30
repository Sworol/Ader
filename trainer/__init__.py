import glob
import importlib

from util.registry import Registry
TRAINER = Registry('Trainer')

files = glob.glob('trainer/[!_]*.py')
for file in files:
	module_name = file.split('.')[0].replace('/', '.')
	try:
		importlib.import_module(module_name)
	except Exception as exc:
		print(f'[trainer] skip {module_name}: {exc}')


def get_trainer(cfg):
	return TRAINER.get_module(cfg.trainer.name)(cfg)
