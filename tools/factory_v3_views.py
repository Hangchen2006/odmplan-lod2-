"""Rectify V3 side-wall evidence. Run with python -m tools.factory_v3_views."""
from pathlib import Path
import json,cv2
import numpy as np
from functools import lru_cache
from recon.dji import discover_images,read_metadata_many


def main():
    out=Path('output/factory_v3/evidence')
    out.mkdir(exist_ok=True, parents=True)
    src,=Path('output').glob('_gui_factory_shutter_20261211_003012/factory/*_20261211_003029/openmvs')
    files=discover_images(Path('三维建模/工厂图'))
    M=read_metadata_many(files)
    C={c['name']:c for c in json.loads((src/'dense_cameras.json').read_text())}
    G=np.array([[m['lon']*95100,m['lat']*110880,m['abs_alt']] for m in M])
    G-=G.mean(0)
    idx=[i for i,p in enumerate(files) if p.name in C]
    ref=np.array([C[files[i].name]['center'] for i in idx])
    X=np.c_[G[:,:2],np.ones(len(G))]
    xy=np.linalg.lstsq(X[idx],ref[:,:2],rcond=None)[0]
    pos=np.c_[X@xy,G[:,2]+np.median(ref[:,2]-G[idx,2])]
    print(xy,np.percentile(np.linalg.norm(pos[idx]-ref,axis=1),[50,95,100]))
    def rotation(m):
        y,p,r=np.radians([m['gimbal_yaw'],m['gimbal_pitch'],m['gimbal_roll']])
        f=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)])
        a=np.array([np.cos(y),-np.sin(y),0])
        b=np.cross(f,a)
        return np.array([a*np.cos(r)+b*np.sin(r),b*np.cos(r)-a*np.sin(r),f])
    R=np.array([rotation(m) for m in M])
    for i in idx:
        c=C[files[i].name]
        M[i]['angle_error']=round(np.degrees(np.arccos(np.clip((np.trace(R[i]@np.array(c['R']).T)-1)/2,-1,1))),2)
        pos[i]=c['center'];R[i]=c['R']
    @lru_cache(5)
    def photo(i):
        return cv2.imdecode(np.fromfile(files[i],np.uint8),1)
    def tag(i):return files[i].stem[10:18]+'-'+files[i].stem[-6:-2]+(' REG' if i in idx else (' PNP' if i==j else ' GPS'))
    def save(name,pic):cv2.imwrite(str(out/(name+'.jpg')),pic,[1,93])
    W=json.loads(Path('output/materials/factory/odm_texturing/facade_evidence/openings.json').read_text())
    def endpoints(w):return [np.array(w[k])*[1,-1] for k in ['start_xz','end_xz']]
    a,b=endpoints(W[0]);c,d=endpoints(W[1])

    t=(b-a)/87
    n=(c-b)/156
    S,L=((pos[:,:2]-a)@np.array([t,n]).T).T
    print('north',min(S),sum(S<-47),'east',sum(L<0),'west',sum(L>156))
    # Refine orientation on roof correspondences to the adjacent calibrated image.
    i=next(i for i in idx if files[i].stem[10:18].startswith('26113739'))
    j=i+1
    sift=cv2.SIFT_create(nfeatures=7000)
    def features(k):
        kp,desc=sift.detectAndCompute(cv2.resize(photo(k),None,fx=.5,fy=.5),None)
        return np.float32([a.pt for a in kp])*2,desc
    x0,d0=features(i)
    x1,d1=features(j)
    pairs=[(m.queryIdx,m.trainIdx) for m,r in cv2.BFMatcher().knnMatch(d0,d1,k=2) if m.distance<.72*r.distance]
    p0,p1=np.array(pairs).T
    K=np.array(C[files[i].name]['K'])
    D=np.array([.02715,0.,0.,0.])
    rays=np.c_[cv2.undistortPoints(x0[p0],K,D).reshape(-1,2),np.ones(len(pairs))]@R[i]
    hit=pos[i]+rays*((-78.7-pos[i,2])/rays[:,2,None])
    ss,ll=((hit[:,:2]-a)@np.array([t,n]).T).T
    mask=(ss>-46)&(ss<86)&(ll>2)&(ll<154)
    ok,rv,tv,ins=cv2.solvePnPRansac(hit[mask],x1[p1][mask],K,D,iterationsCount=1000,reprojectionError=4.)
    if not ok or ins is None or len(ins)<21:
        raise ValueError('Insufficient correspondences for 0040')
    print('roof matches',mask.sum(),len(ins),'delta',-cv2.Rodrigues(rv)[0].T@tv[:,0]-pos[j])
    R[j]=cv2.Rodrigues(rv)[0]
    pos[j]=-R[j].T@tv[:,0]
    views={}

    for side,loc in [('east',-2.32),('west',155.55)]:
        for start in [-47,0,44]:
            xx,yy=np.meshgrid(start+np.arange(960)/20,15-np.arange(300)/20)
            if side=='east':xx=xx[:,::-1]
            plane=a+xx[...,None]*t+loc*n
            pts=np.c_[plane.reshape(-1,2),yy.flatten()-91.232]
            rank=[]
            for i in range(len(files)):
                dist=(loc-L[i]) if side=='east' else (L[i]-loc)
                if dist<14:continue
                z=(pts[::200]-pos[i])@R[i].T
                uv=z[:,:2]/z[:,2:]
                frac=np.mean((abs(uv[:,0])<.706)&(abs(uv[:,1])<.528)&(z[:,2]>0))
                if frac>.12:rank.append((frac*dist/(dist**2+85**2+(S[i]-start-24)**2),i))
            rank.sort(reverse=True)
            print(side,start,len(rank),[tag(i) for _,i in rank[:4]])
            chosen=[i for _,i in rank if i in idx or i==j]+[i for _,i in rank if i not in idx and i!=j][:2]
            views[side+str(start)]=[dict(file=files[i].name,label=tag(i)) for i in chosen]
            pics=[]
            for i in chosen:
                z=(pts-pos[i])@R[i].T
                uv=z[:,:2]/z[:,2:]
                uv=uv*(1+.02715*(uv**2).sum(1,keepdims=True))*2795.47+[2016,1512]
                pic=cv2.remap(photo(i),uv.reshape(300,960,2).astype('f'),None,cv2.INTER_LINEAR)
                for tick in range(0,48,5):
                    px=tick*20 if side=='west' else 959-tick*20
                    cv2.putText(pic,str(tick+start),(px-10,285),0,.48,(0,255,255),1)
                    cv2.line(pic,(px,250),(px,266),(0,255,255),1)
                cv2.putText(pic,tag(i),(8,18),0,.55,(0,255,255),2)
                pics.append(pic)
            if pics:save(side+str(start),np.vstack(pics))
    (out/'index.json').write_text(json.dumps(views,indent=2))
if __name__=='__main__':main()


