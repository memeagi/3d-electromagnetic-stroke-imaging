import tempfile
from pathlib import Path
import numpy as np
import torch
from models import UNet3D, Classifier3D, segmentation_loss
from data import VolumeDataset

def main():
    torch.manual_seed(7); torch.set_num_threads(2)
    rng=np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); grid=np.indices((32,32,32)); mask=((grid-16)**2).sum(0)<36
        paths=[]
        for i in range(2):
            v=rng.normal(0,.1,mask.shape).astype('float32')+mask.astype('float32')*(i+1)
            path=p/f'channel{i}.npy'; np.save(path,v); paths.append(path)
        np.save(p/'mask.npy',mask)
        ds=VolumeDataset([dict(patient_id='synthetic',channels=paths,mask=p/'mask.npy',label=1)],[0,0],[1,1])
        x,y,c=ds[0]; x,y,c=x[None],y[None],c[None]
        for model,target,lossfn,shape in [(UNet3D(),y,segmentation_loss,(1,1,32,32,32)),(Classifier3D(),c,torch.nn.functional.cross_entropy,(1,3))]:
            opt=torch.optim.Adam(model.parameters(),lr=1e-4); opt.zero_grad(); out=model(x); assert tuple(out.shape)==shape
            loss=lossfn(out,target); assert torch.isfinite(loss); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad(): assert torch.isfinite(model(x)).all()
            print(type(model).__name__, 'PASS', shape, 'one optimization step and inference')
if __name__=='__main__': main()
