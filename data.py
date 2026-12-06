import numpy as np
import torch
from torch.utils.data import Dataset

class VolumeDataset(Dataset):
    """Manifest records: patient_id, channels (list of .npy paths), mask, label.
    Arrays must already be registered on the same physical grid, D,H,W.
    mean/std are per-channel statistics fitted on training data only.
    """
    def __init__(self, records, mean, std):
        self.records=records; self.mean=np.asarray(mean,dtype=np.float32)[:,None,None,None]; self.std=np.asarray(std,dtype=np.float32)[:,None,None,None]
        if np.any(self.std<=0): raise ValueError('std must be positive')
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]; x=np.stack([np.load(p,allow_pickle=False) for p in r['channels']]).astype(np.float32)
        y=np.load(r['mask'],allow_pickle=False).astype(np.float32)
        if x.ndim!=4 or x.shape[1:]!=y.shape or x.shape[0]!=len(self.mean) or any(d%8 for d in y.shape): raise ValueError('Invalid aligned volume shape; spatial dimensions must be divisible by 8')
        if not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or r['label'] not in (0,1,2): raise ValueError('Invalid data or label')
        return torch.from_numpy((x-self.mean)/self.std),torch.from_numpy(y[None]),torch.tensor(r['label'],dtype=torch.long)
