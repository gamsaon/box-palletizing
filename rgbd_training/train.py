"""Fine-tune the verified YOLO26n-seg model with an extra aligned height channel."""
import torch,importlib,json,hashlib,argparse
from pathlib import Path
from ultralytics.nn.tasks import SegmentationModel
BASE=Path(__file__).resolve().parent
EXPECTED='1d9660e69c88d81693e3af850658450c13c19edca3a41942ab03c51292041e74'
def load_model():
    f=BASE/'source'/'shape_rgb.pt'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('The upstream initializer changed')
    types=[]
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(f):
        mod,key=name.rsplit('.',1)
        if mod in ('builtins','__builtin__')and key=='set':
            types.extend([set,(set,'__builtin__.set')]);continue
        if name=='ultralytics.utils.IterableSimpleNamespace':
            from ultralytics.utils import IterableSimpleNamespace
            types.append(IterableSimpleNamespace)
            continue
        assert mod in ('ultralytics.nn.modules.block','ultralytics.nn.modules.conv','ultralytics.nn.modules.head','ultralytics.nn.tasks','torch.nn.modules.activation','torch.nn.modules.batchnorm','torch.nn.modules.container','torch.nn.modules.conv','torch.nn.modules.linear','torch.nn.modules.pooling','torch.nn.modules.upsampling','ultralytics.utils.torch_utils'),name
        klass=getattr(importlib.import_module(mod),key)
        assert issubclass(klass,torch.nn.Module)
        types.append(klass)
    with torch.serialization.safe_globals(types):
        cp=torch.load(f,weights_only=True,map_location='cpu')
    raw=cp.get('ema')or cp['model']
    assert raw.names=={0:'B',1:'C',2:'H'},raw.names
    print(f.name,cp.get('epoch'),cp.get('version'),raw.names,raw.yaml.get("end2end"),raw.end2end)
    model=SegmentationModel("yolo26n-seg.yaml",ch=3,nc=3,verbose=False)
    model.load(raw,verbose=False)
    model.end2end=raw.end2end
    assert all(torch.equal(w,raw.state_dict()[k])for k,w in model.state_dict().items())
    return model.eval()

from ultralytics.models.yolo.segment.train import SegmentationTrainer


class RGBDTrainer(SegmentationTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, None, verbose=False)
        src = load_model()
        model.load(src,verbose=False)
        model.end2end = src.end2end
        with torch.no_grad():
            first = model.model[0].conv.weight
            assert first.shape[1]==4
            first[:, :3].copy_(src.model[0].conv.weight)
            first[:, 3].zero_()
        return model


def train(dataset, epochs, run, degrees=10.):
    data = dataset/'data.yaml'
    if not data.exists():
        raise FileNotFoundError(data)
    if (BASE/'runs'/run).exists():
        raise FileExistsError('Choose a new run name')
    trainer = RGBDTrainer(overrides=dict(task='segment', model='yolo26n-seg.yaml', data=str(data),
        project=str(BASE/'runs'), name=run, device='0', seed=20261205, deterministic=True,
        imgsz=640, epochs=epochs, patience=12, batch=4, workers=0, cache='ram', amp=False, compile=False,
        optimizer='AdamW', lr0=.0007, lrf=.03, weight_decay=.0005, warmup_bias_lr=.001,
        warmup_epochs=1., nbs=8, mask_ratio=1, overlap_mask=True, dfl=0., box=7.5, cls=.5,
        mosaic=0., close_mosaic=0, mixup=0., cutmix=0., copy_paste=0., degrees=degrees, translate=.05,
        scale=.2, fliplr=0., flipud=0., hsv_h=0., hsv_s=0., hsv_v=0., plots=False, verbose=False,
        save=True, val=True, end2end=False))
    trainer.train()
    model = trainer.model
    w = model.model[0].conv.weight.detach()
    assert w.shape[1]==4 and torch.isfinite(w).all() and w[:,3].abs().sum()>0
    print('Height channel L1 after training:',float(w[:,3].abs().sum()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--name',required=True)
    p.add_argument('--degrees',type=float,default=10.,help='Rotate all image planes and labels together')
    a=p.parse_args()
    train(a.dataset.resolve(),a.epochs,a.name,a.degrees)
