"""Frozen pretrained features with independent learned visual codebook and geometry."""
import cv2, numpy as np, torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.random_projection import GaussianRandomProjection
from threadpoolctl import threadpool_limits
from .common import ROOT

class Extractor:
    def __init__(self,kind='dino'):
        self.kind=kind
        if kind=='dino':
            from transformers import Dinov2Model
            self.model=Dinov2Model.from_pretrained(str(ROOT/'data/weights/dinov2-small'),local_files_only=True).eval()
        else:
            from torchvision.models import resnet18
            self.model=resnet18(weights=None)
            state=torch.load(ROOT/'data/weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
            self.model.load_state_dict(state); self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,rgb):
        im=cv2.resize(rgb,(448,224),interpolation=cv2.INTER_AREA)
        x=torch.from_numpy(im.copy()).permute(2,0,1).float()[None]/255
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        if self.kind=='dino':
            f=self.model(pixel_values=x).last_hidden_state[:,1:].reshape(1,16,32,384)[0]
        else:
            m=self.model;x=m.maxpool(m.relu(m.bn1(m.conv1(x))));x=m.layer1(x);a=m.layer2(x);b=m.layer3(a)
            a=torch.nn.functional.avg_pool2d(a,3,1,1);b=torch.nn.functional.avg_pool2d(b,3,1,1)
            b=torch.nn.functional.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
            f=torch.nn.functional.adaptive_avg_pool2d(torch.cat([a,b],1),(16,32))[0].permute(1,2,0)
        f=torch.nn.functional.normalize(f,dim=-1)
        return f.numpy().astype(np.float32)

def coreset(features,n=512,seed=42):
    flat=features.reshape(-1,features.shape[-1]);rng=np.random.default_rng(seed)
    ids=rng.choice(len(flat),min(16000,len(flat)),replace=False);pool=flat[ids]
    projection=GaussianRandomProjection(n_components=24,random_state=seed).fit_transform(pool)
    chosen=[];dist=np.full(len(pool),np.inf);j=int(rng.integers(len(pool)))
    for _ in range(min(n,len(pool))):
        chosen.append(j);dist=np.minimum(dist,((projection-projection[j])**2).sum(1));j=int(dist.argmax())
    return pool[chosen].copy()

def nearest_map(feature,memory):
    x=torch.from_numpy(feature.reshape(-1,feature.shape[-1]).copy());m=torch.from_numpy(memory)
    # L2 on unit vectors, computed without a full broadcasted (patch, bank, channel) tensor.
    dist=(2-2*x@m.T).clamp_min(0).min(1).values.sqrt().numpy().reshape(feature.shape[:2])
    return dist

def encode_structure(feature,kmeans):
    h,w,c=feature.shape
    with threadpool_limits(limits=1): labels=kmeans.predict(feature.reshape(-1,c)).reshape(h,w)
    k=kmeans.n_clusters
    hist=np.bincount(labels.ravel(),minlength=k)/(h*w)
    local=[]
    for yi in range(2):
        for xi in range(4):
            cell=labels[yi*h//2:(yi+1)*h//2,xi*w//4:(xi+1)*w//4]
            local.extend(np.bincount(cell.ravel(),minlength=k)/cell.size)
    yy,xx=np.mgrid[:h,:w];centers=[]
    for cluster in range(k):
        mask=labels==cluster
        centers.append([xx[mask].mean()/w,yy[mask].mean()/h] if mask.any() else [-1,-1])
    centers=np.array(centers)
    pairs=[]
    for i in range(k):
        for j in range(i+1,k):
            # Relations between observed cluster centroids, not asserted electrical links.
            pairs.extend((centers[i]-centers[j]) if hist[i]>0 and hist[j]>0 else [0,0])
    return labels,hist.astype('float32'),np.r_[local,centers.ravel(),pairs].astype('float32')

class DeepNormal:
    def fit(self,features,seed=42,k=8,bank=512):
        self.memory=coreset(features,bank,seed)
        flat=features.reshape(-1,features.shape[-1]);rng=np.random.default_rng(seed)
        subset=flat[rng.choice(len(flat),min(30000,len(flat)),replace=False)]
        with threadpool_limits(limits=1):
            self.kmeans=MiniBatchKMeans(n_clusters=k,random_state=seed,batch_size=2048,n_init=3).fit(subset)
        encoded=[encode_structure(f,self.kmeans) for f in features]
        self.labels=np.stack([x[0] for x in encoded]);self.hist=np.stack([x[1] for x in encoded]);self.rel=np.stack([x[2] for x in encoded])
        self.hscale=np.maximum(self.hist.std(0),.02);self.rscale=np.maximum(self.rel.std(0),.08)
        return self

    def predict_raw(self,feature):
        labels,hist,rel=encode_structure(feature,self.kmeans)
        dh=np.abs((self.hist-hist)/self.hscale).mean(1)
        dr=np.abs((self.rel-rel)/self.rscale).mean(1)
        local=nearest_map(feature,self.memory)
        score_local=float(np.sort(local.ravel())[-max(1,local.size//100):].mean())
        j=int((dh+dr).argmin())
        jh=int(dh.argmin())
        raw=dict(local=score_local,hist=float(dh[jh]),relation=float((dh+dr)[j]))
        maps={}
        for name,ref in [('hist',jh),('relation',j)]:
            difference=np.abs(hist-self.hist[ref])/self.hscale
            heat=difference[labels]
            # Retain expected class regions for missing components.
            for c in range(len(hist)):
                if hist[c]<self.hist[ref,c]:heat=np.maximum(heat,(self.labels[ref]==c)*difference[c])
            if name=='relation':
                for yi in range(2):
                    for xi in range(4):
                        cell=(slice(yi*labels.shape[0]//2,(yi+1)*labels.shape[0]//2),slice(xi*labels.shape[1]//4,(xi+1)*labels.shape[1]//4))
                        a=labels[cell];b=self.labels[ref][cell]
                        ca=np.bincount(a.ravel(),minlength=len(hist))/a.size
                        cb=np.bincount(b.ravel(),minlength=len(hist))/b.size
                        heat[cell]+=np.abs(ca-cb)[a]/.08
            maps[name]=heat.astype('float32')
        maps['local']=local
        evidence=dict(reference_index=j,cluster_area_fractions=hist.tolist(),reference_cluster_area_fractions=self.hist[j].tolist(),
            note='Cluster occupancy and centroid relations are observed feature statistics; they are not physical instance counts.')
        return raw,maps,labels,evidence
