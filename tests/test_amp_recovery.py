"""Real GradScaler overflow tests on CPU; the deployed CUDA path is checked in Colab."""
import copy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import torch
from src.training.engine import Engine
from src.data.common import ROOT


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=torch.nn.Linear(2,1)
        self.dropout=torch.nn.Dropout(.25)

    def forward(self,x,labels):
        return SimpleNamespace(loss=(self.linear(self.dropout(x))-.3).square().mean())


def engine(folder,weights,overflow=False,persistent=False,enabled=True):
    e=Engine.__new__(Engine)
    e.model=ToyModel();e.model.load_state_dict(weights)
    e.cfg={'seed':7,'physical_batch_size':1,'gradient_accumulation':2,'max_grad_norm':1.,'resolved_device':'cpu'}
    e.train=SimpleNamespace(epoch=0,rows=[{'target_token_count':2} for _ in range(4)])
    e.train=type('Rows',(object,),{'rows':e.train.rows,'epoch':0,'__len__':lambda self:4})()
    e.optimizer=torch.optim.SGD(e.model.parameters(),lr=.1)
    e.scheduler=torch.optim.lr_scheduler.LambdaLR(e.optimizer,lambda step:1.)
    e.scaler=torch.amp.GradScaler('cpu',enabled=enabled,init_scale=8.,growth_interval=10000)
    e.progress={'epoch':0,'next_micro_batch':0,'global_step':0,'micro_step':0}
    e.output=Path(folder);e.autocast=lambda:nullcontext()
    e.batch=lambda ids:{'x':torch.tensor([[.7,1.1] for i in ids]),'labels':torch.ones((len(ids),1),dtype=torch.long)}
    e.events=[];e.log=lambda event,**values:e.events.append({'event':event,**values})
    calls=[0]
    if overflow:
        def hook(grad):
            calls[0]+=1
            if persistent or calls[0]<=2:return torch.full_like(grad,float('inf'))
            return grad
        e.model.linear.weight.register_hook(hook)
    return e


class AMPRecoveryChecks(unittest.TestCase):
    def test_same_group_rng_and_counters_replayed_without_extra_optimizer_update(self):
        torch.manual_seed(10);weights=copy.deepcopy(ToyModel().state_dict())
        scratch=ROOT/'results/step5/test_tmp';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            ref=engine(d,weights);torch.manual_seed(123);ref.train_to(2)
            recovered=engine(d,weights,overflow=True);torch.manual_seed(123);result=recovered.train_to(2)
            for k,v in ref.model.state_dict().items():self.assertTrue(torch.equal(v,recovered.model.state_dict()[k]),k)
            self.assertEqual(recovered.progress,ref.progress)
            self.assertEqual(recovered.scheduler.state_dict(),ref.scheduler.state_dict())
            self.assertEqual(result['steps'],2)
            self.assertEqual(recovered.progress['micro_step'],4)
            self.assertEqual(recovered.scaler.get_scale(),4.)
            retries=[e for e in recovered.events if e['event']=='amp_overflow_retry']
            self.assertEqual(len(retries),1)
            self.assertEqual(retries[0]['global_step'],0)
            self.assertEqual(retries[0]['micro_step'],0)

    def test_persistent_nonfinite_gradients_are_bounded_and_never_advance(self):
        weights=ToyModel().state_dict()
        e=engine(ROOT/'results/step5',weights,overflow=True,persistent=True)
        with self.assertRaisesRegex(FloatingPointError,'after 8 AMP retries'):
            e.train_to(1)
        self.assertEqual(e.progress['global_step'],0)
        self.assertEqual(e.scheduler.last_epoch,0)
        for k,v in weights.items():self.assertTrue(torch.equal(v,e.model.state_dict()[k]))

    def test_non_amp_nonfinite_gradients_remain_fatal(self):
        e=engine(ROOT/'results/step5',ToyModel().state_dict(),overflow=True,enabled=False)
        with self.assertRaisesRegex(FloatingPointError,'after 0 AMP retries'):
            e.train_to(1)
        self.assertEqual(e.progress['global_step'],0)


if __name__=='__main__':unittest.main(verbosity=2)
