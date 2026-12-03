"""Image metrics and explicitly identified full-resolution histogram pixel metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix

def image_metrics(labels,scores,threshold,bootstrap=0):
    y=np.asarray(labels);s=np.asarray(scores);pred=s>threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    auc=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None
    out=dict(auroc=auc,ap=float(average_precision_score(y,s)) if y.any() else None,
        precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),f1=float(2*tp/max(2*tp+fp+fn,1)),
        fpr=float(fp/max(tn+fp,1)),fnr=float(fn/max(tp+fn,1)),threshold=float(threshold),tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn),n=len(y))
    if bootstrap and auc is not None:
        rng=np.random.default_rng(2026);normal=np.flatnonzero(y==0);anomaly=np.flatnonzero(y==1);vals=[]
        for _ in range(bootstrap):
            ids=np.r_[rng.choice(normal,len(normal)),rng.choice(anomaly,len(anomaly))]
            vals.append(roc_auc_score(y[ids],s[ids]))
        out['auroc_ci95']=[float(x) for x in np.quantile(vals,[.025,.975])]
    return out

def histogram_curve(positive,negative):
    tp=np.r_[0,np.cumsum(positive[::-1])];fp=np.r_[0,np.cumsum(negative[::-1])]
    recall=tp/max(positive.sum(),1);fpr=fp/max(negative.sum(),1)
    precision=np.divide(tp,tp+fp,out=np.ones_like(tp,dtype=float),where=tp+fp>0)
    return dict(pixel_auroc=float(np.trapz(recall,fpr)),pixel_ap=float(np.sum(np.diff(recall)*precision[1:])))

def partial_area(fpr,overlap,limit=.05):
    x=np.asarray(fpr);y=np.asarray(overlap)
    # Vertical portions at identical FPR retain their largest achievable overlap.
    ux=np.unique(x);uy=np.array([y[x==v].max() for v in ux])
    if ux[0]>0:ux=np.r_[0,ux];uy=np.r_[0,uy]
    boundary=np.interp(limit,ux,uy);keep=ux<limit
    return float(np.trapz(np.r_[uy[keep],boundary],np.r_[ux[keep],limit])/limit)

def saturation_overlap(intersection,saturation):
    if saturation<=0:raise ValueError('Saturation must be positive')
    return np.minimum(np.asarray(intersection)/saturation,1.)
