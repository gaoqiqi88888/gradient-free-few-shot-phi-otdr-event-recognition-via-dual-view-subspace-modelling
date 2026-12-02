import unittest
import numpy as np
import torch
from luc_dino.encoder import correct_update
from luc_dino.views import make_images
from luc_dino.model import fit_state,score_features
from luc_dino.data import support_ids
from luc_dino.baselines import Small1DCNN,CNNLSTM

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_projection_against_numpy(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(2,149,384)).astype('float32');delta=rng.normal(size=x.shape).astype('float32');y=x+delta
        out=correct_update(torch.tensor(x),torch.tensor(y)).numpy()
        d=y[:,5:]-x[:,5:];u=d.mean(1);u/=np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1e-12)
        expected=y[:,5:]-.25*np.sum(d*u[:,None],axis=-1,keepdims=True)*u[:,None]
        np.testing.assert_allclose(out[:,5:],expected,atol=5e-7,rtol=1e-6)
        np.testing.assert_array_equal(out[:,:5],y[:,:5])
        np.testing.assert_array_equal(correct_update(torch.tensor(x),torch.tensor(y),0).numpy(),y)
    def test_zero_update(self):
        x=torch.ones(2,149,384);self.assertTrue(torch.equal(correct_update(x,x),x))
    def test_support_nesting_and_partition(self):
        y=np.tile(np.arange(6),20);train=np.arange(len(y))[::-1]
        a=support_ids(y,train,2,1);b=support_ids(y,train,2,16)
        np.testing.assert_array_equal(a,b.reshape(6,16)[:,0])
        self.assertEqual(len(np.unique(b)),96)
    def test_images_are_finite_and_deterministic(self):
        x=np.random.default_rng(1).normal(size=(2,4096)).astype('float32');x[0]=0
        for view in ['log_stft','reshape64']:
            a=make_images(x,view);self.assertEqual(a.shape,(2,3,192,192));self.assertTrue(torch.isfinite(a).all())
            self.assertTrue(torch.equal(a,make_images(x,view)))
    def test_subspace_scores_against_explicit_reconstruction(self):
        rng=np.random.default_rng(2);x=torch.tensor(rng.normal(size=(3,144,384)).astype('float32'))
        q,_=torch.linalg.qr(torch.tensor(rng.normal(size=(384,6)).astype('float32')))
        mean=torch.randn(384);state={'classes':list(range(6)),'views':{v:[{'mean':mean+c*.1,'basis':q} for c in range(6)] for v in ['log_stft','reshape64']}}
        result=score_features({'log_stft':x,'reshape64':x*.9},state)
        def direct(z):
            return torch.stack([torch.linalg.vector_norm((z-(mean+c*.1))-((z-(mean+c*.1))@q)@q.T,dim=-1).mean(1) for c in range(6)],1)
        expected=(2*direct(x)+direct(x*.9))/3
        torch.testing.assert_close(result['class_scores'],expected,rtol=1e-6,atol=3e-6)
    def test_fit_repeatable_and_no_grad(self):
        torch.manual_seed(6);x=torch.randn(6,144,384);x=torch.nn.functional.normalize(x,dim=-1).half().float()
        f={'log_stft':x,'reshape64':x};a=fit_state(f,np.arange(6),0,1);b=fit_state(f,np.arange(6),0,1)
        for v in a['views']:
            for u,w in zip(a['views'][v],b['views'][v]):
                self.assertTrue(torch.equal(u['basis'],w['basis']));self.assertFalse(u['basis'].requires_grad)
    def test_baseline_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in Small1DCNN().parameters()),15702)
        self.assertEqual(sum(p.numel() for p in CNNLSTM().parameters()),57190)
if __name__=='__main__':unittest.main()
