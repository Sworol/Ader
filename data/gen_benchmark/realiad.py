import os
import json
from torch.utils.data import Dataset, DataLoader

class MVTecSolver(object):
    CLSNAMES = [
        'audiojack', 'pcb', 'phone_battery', 'sim_card_set', 'switch', 'terminalblock',
		 					   'toothbrush', 'toy', 'transistor1', 'usb', 'usb_adaptor', 'zipper', 'bottle_cap',
		 					   'end_cap', 'fire_hood', 'mounts', 'plastic_nut', 'plastic_plug', 'regulator',
		 					   'rolled_strip_base', 'toy_brick', 'u_block', 'vcpill', 'wooden_beads', 'woodstick',
		 					   'tape', 'porcelain_doll', 'mint', 'eraser', 'button_battery'
    ]

    def __init__(self, root='data/realiad'):
        self.root = root
        self.meta_path = f'{root}/meta.json'
        self.phases = ['train', 'test']
        self.CLSNAMES = self.CLSNAMES

    def run(self):
        for cls_name in self.CLSNAMES:
            cls_dir = f'{self.root}/{cls_name}'
            if not os.path.exists(cls_dir):
                print(f"跳过不存在的类别: {cls_name}")
                continue
            
            train_info = []
            test_info = []
            
            ok_dir = f'{cls_dir}/OK'
            ng_dir = f'{cls_dir}/NG'
            
            if os.path.exists(ok_dir):
                ok_samples = os.listdir(ok_dir)
                ok_samples.sort()
                
                num_train = int(len(ok_samples) * 0.8)
                
                for idx, sample in enumerate(ok_samples[:num_train]):
                    sample_dir = f'{ok_dir}/{sample}'
                    if os.path.isdir(sample_dir):
                        for img_name in os.listdir(sample_dir):
                            if img_name.endswith(('.jpg', '.png')):
                                info_img = dict(
                                    image_path=f'OK/{sample}/{img_name}',
                                    mask_path='',
                                    anomaly_class='OK',
                                )
                                train_info.append(info_img)
                
                for idx, sample in enumerate(ok_samples[num_train:]):
                    sample_dir = f'{ok_dir}/{sample}'
                    if os.path.isdir(sample_dir):
                        for img_name in os.listdir(sample_dir):
                            if img_name.endswith(('.jpg', '.png')):
                                info_img = dict(
                                    image_path=f'OK/{sample}/{img_name}',
                                    mask_path='',
                                    anomaly_class='OK',
                                )
                                test_info.append(info_img)
            
            if os.path.exists(ng_dir):
                defect_types = os.listdir(ng_dir)
                for defect_type in defect_types:
                    defect_dir = f'{ng_dir}/{defect_type}'
                    if os.path.isdir(defect_dir):
                        for sample in os.listdir(defect_dir):
                            sample_dir = f'{defect_dir}/{sample}'
                            if os.path.isdir(sample_dir):
                                for img_name in os.listdir(sample_dir):
                                    if img_name.endswith(('.jpg', '.png')):
                                        mask_name = img_name.replace('.jpg', '_mask.png').replace('.png', '_mask.png')
                                        mask_path = f'NG/{defect_type}/{sample}/{mask_name}'
                                        if not os.path.exists(f'{cls_dir}/{mask_path}'):
                                            mask_path = ''
                                        info_img = dict(
                                            image_path=f'NG/{defect_type}/{sample}/{img_name}',
                                            mask_path=mask_path,
                                            anomaly_class=defect_type,
                                        )
                                        test_info.append(info_img)
            
            cls_json_path = f'{cls_dir}.json'
            cls_info = {'train': train_info, 'test': test_info}
            with open(cls_json_path, 'w') as f:
                f.write(json.dumps(cls_info, indent=4) + "\n")
            print(f"生成 {cls_name}.json: train={len(train_info)}, test={len(test_info)}")


if __name__ == '__main__':
    runner = MVTecSolver(root='data/realiad')
    runner.run()
