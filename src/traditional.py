"""Explicit color/geometry features, learned normal multimodal references."""
import cv2
import numpy as np

FEATURE_NAMES = ['left_levers','right_levers','left_orange_area','right_orange_area',
    'red_wire_fraction','yellow_wire_fraction','blue_wire_fraction','wire_area',
    'left_entry_relative_y','right_entry_relative_y','wire_components','wire_x_coverage']

def extract(rgb, kernel=3, min_area=35):
    rgb=cv2.resize(rgb,(512,256),interpolation=cv2.INTER_AREA)
    smooth=cv2.medianBlur(rgb,3)
    hsv=cv2.cvtColor(smooth,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv)
    initial=((h>=4)&(h<=18)&(s>140)&(v>100)).astype('uint8')
    initial[:,164:348]=0
    element=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel,kernel))
    orange=cv2.morphologyEx(initial,cv2.MORPH_OPEN,element)
    n,lab,stats,centers=cv2.connectedComponentsWithStats(orange,8)
    components=[];clean=np.zeros_like(orange)
    for i in range(1,n):
        x,y,w,hh,area=stats[i]
        if area<min_area or w<3 or hh<3:continue
        side=0 if centers[i,0]<256 else 1
        clean[lab==i]=1
        components.append(dict(id=len(components)+1,side=int(side),bbox=[int(x),int(y),int(w),int(hh)],
            area=int(area),centroid=centers[i].tolist()))
    center=np.zeros_like(clean);center[:,155:357]=1
    red=(((h<7)|(h>170))&(s>110)&(v>70)&(center>0)).astype('uint8')
    yellow=((h>=18)&(h<40)&(s>100)&(v>90)&(center>0)).astype('uint8')
    blue=((h>=90)&(h<135)&(s>80)&(v>40)&(center>0)).astype('uint8')
    wire=(red|yellow|blue)
    wire=cv2.morphologyEx(wire,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    nw,wl,ws,wc=cv2.connectedComponentsWithStats(wire,8)
    valid=[i for i in range(1,nw) if ws[i,cv2.CC_STAT_AREA]>30]
    wire=np.isin(wl,valid).astype('uint8')
    # Orange bases touch and highlight holes split stripe profiles. Estimate socket
    # type from stack height / 25.5px pitch observed on normal training images.
    # The profile points remain diagnostic evidence, not physical-instance truth.
    counts=[];lever_points=[]
    for side in [0,1]:
        cs=[c for c in components if c['side']==side]
        side_count=0
        for c in cs:
            x,y,w,hh=c['bbox'];lo,hi=(.15,.40) if side==0 else (.60,.85)
            strip=clean[y:y+hh,x+int(w*lo):x+max(int(w*lo)+1,int(w*hi))]
            presence=(strip.mean(1)>.4).astype('uint8')[:,None]
            presence=cv2.morphologyEx(presence,cv2.MORPH_OPEN,np.ones((3,1),np.uint8)).ravel()
            edges=np.diff(np.r_[0,presence,0].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
            for first,last in zip(starts,ends):
                if last-first>=5:
                    side_count+=1;lever_points.append(dict(side=side,centroid=[float(x+w*(lo+hi)/2),float(y+(first+last)/2)]))
        counts.append(sum(max(1,int(round(c['bbox'][3]/25.5))) for c in cs))
    areas=[sum(c['area'] for c in components if c['side']==side)/131072 for side in [0,1]]
    total=max(1,int(red.sum()+yellow.sum()+blue.sum()))
    entries=[]
    for side,(x0,x1) in enumerate([(155,175),(337,357)]):
        ys=np.where(wire[:,x0:x1]>0)[0]
        cs=[c for c in components if c['side']==side]
        if ys.size and cs:
            top=min(c['bbox'][1] for c in cs);bottom=max(c['bbox'][1]+c['bbox'][3] for c in cs)
            entries.append(float((np.median(ys)-top)/max(bottom-top,10)))
        else: entries.append(-1.)
    feat=np.array(counts+areas+[float(red.sum()/total),float(yellow.sum()/total),float(blue.sum()/total),
        float(wire.sum()/131072)]+entries+[len(valid),float((wire[:,155:357].sum(0)>0).mean())],dtype=np.float32)
    semantic=np.zeros_like(clean);semantic[clean>0]=1;semantic[wire>0]=2
    return dict(rgb=rgb,hsv=hsv,initial=initial,orange=clean,wire=wire,semantic=semantic,components=components,lever_points=lever_points,features=feat)

class Traditional:
    def fit(self,images,kernel=3):
        self.kernel=kernel
        self.refs=[extract(x,kernel) for x in images]
        self.features=np.stack([x['features'] for x in self.refs])
        # Floors preserve meaning when legitimate modes have nearly constant features.
        self.scale=np.maximum(np.std(self.features,axis=0),[.5,.5,.005,.005,.15,.15,.15,.003,.15,.15,.5,.1])
        self.median=np.median(np.stack([x['rgb'].astype('float32') for x in self.refs]),axis=0)
        return self

    def predict(self,rgb):
        obs=extract(rgb,self.kernel); f=obs['features']
        dif=np.abs(self.features-f)/self.scale
        count=dif[:,:8].mean(1)
        relation=dif[:,8:].mean(1)
        scores={'A1':float(count.min()),'A2':float((count+relation).min())}
        diff_rgb=np.abs(obs['rgb'].astype('float32')-self.median).mean(2)/255
        scores['A0']=float(np.partition(diff_rgb.ravel(),-1311)[-1311:].mean())
        maps={'A0':cv2.GaussianBlur(diff_rgb,(0,0),2)}; explanations={}
        for method,dist in [('A1',count),('A2',count+relation)]:
            j=int(dist.argmin());ref=self.refs[j]; delta=dif[j]
            mismatch=(obs['semantic']!=ref['semantic']).astype('float32')
            region=np.zeros((256,512),np.float32)
            region[:,:164]=float(delta[[0,2]].mean())
            region[:,348:]=float(delta[[1,3]].mean())
            region[:,155:357]=float(delta[4:8].mean()+(delta[8:].mean() if method=='A2' else 0))
            # Expected missing parts use the normal reference support; observed parts use current support.
            support=((obs['semantic']>0)|(ref['semantic']>0)).astype('float32')
            heat=cv2.GaussianBlur(mismatch*region*support,(0,0),4)
            maps[method]=heat
            selected=np.argsort(delta[:8] if method=='A1' else delta)[-3:][::-1]
            explanations[method]=dict(reference_index=j,observations={FEATURE_NAMES[k]:float(f[k]) for k in range(len(f))},
                evidence=[dict(feature=FEATURE_NAMES[k],observed=float(f[k]),reference=float(self.features[j,k]),standardized_difference=float(delta[k])) for k in selected])
        return scores,maps,obs,explanations
