"""Audit the frozen factory reconstruction. Run with python -m tools.factory_audit."""
from pathlib import Path
import csv,json,sys,cv2
import numpy as np
from functools import lru_cache
from recon.dji import discover_images,read_metadata_many


def main():
    out=Path('output/factory_audit')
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
    def project(q):
        d=np.einsum('nij,nkj->nki',R,q[None,:,:]-pos[:,None,:])
        uv=d[:,:,:2]/d[:,:,2:]
        return uv*(1+.02715*(uv**2).sum(2,keepdims=True))*2795.47+[2016,1512],d[:,:,2]
    @lru_cache(5)
    def photo(i):
        return cv2.imdecode(np.fromfile(files[i],np.uint8),1)
    def tag(i):return files[i].stem[10:18]+'-'+files[i].stem[-6:-2]+(' REG' if i in idx else ' GPS')
    def save(name,pic):cv2.imwrite(str(out/(name+'.jpg')),pic,[1,93])
    W=json.loads(Path('output/materials/factory/odm_texturing/facade_evidence/openings.json').read_text())
    def endpoints(w):return [np.array(w[k])*[1,-1] for k in ['start_xz','end_xz']]
    a,b=endpoints(W[0]);c,d=endpoints(W[1]);e,f=endpoints(W[2]);g=f+(b-a)*15/87;h=e+g-f
    walls=dict(ME=(a,b),MS=(b,c),MW=(c,d),MN=(d,a),BN=(e,f),BE=(f,g),BS=(g,h),BW=(h,e))
    records=[]
    for k,(u,v) in (walls.items() if '--roof' not in sys.argv else []):
        L=np.linalg.norm(v-u);t=(v-u)/L;n=t[::-1]*[-1,1]
        H,base=(13.03,-91.232) if k[0]=='M' else (24.99,-91.45)
        dist=(pos[:,:2]-u)@n
        for j,(l,r) in enumerate(zip(np.linspace(0,L,int(np.ceil(L/48))+1)[:-1],np.linspace(0,L,int(np.ceil(L/48))+1)[1:])):
            q=np.array([np.r_[u+t*x,base+y] for x,y in [(l,H+2),(r,H+2),(r,-2),(l,-2)]])
            uv,z=project(q)
            ok=(z>0)&(uv[:,:,0]>0)&(uv[:,:,0]<4032)&(uv[:,:,1]>0)&(uv[:,:,1]<3024)
            score=dist/np.linalg.norm(pos-q.mean(0),axis=1)**2*ok.mean(1)**3
            score[(dist<8)|(ok.sum(1)<3)]=0
            for i in np.where(score>0)[0]:M[i].setdefault('sections',[]).append(k+str(j))
            rank=[i for i in np.argsort(-score) if score[i]>0]
            top=rank[:4]
            reg=[i for i in rank if i in idx]
            if reg and reg[0] not in top:top[-1]=reg[0]
            pics=[]
            for i in top:
                w=960;ht=min(1250,int(w*(H+4)/(r-l)))
                mat=cv2.getPerspectiveTransform(uv[i].astype('f'),np.float32([[0,0],[w,0],[w,ht],[0,ht]]))
                pic=cv2.flip(cv2.warpPerspective(photo(i),mat,(w,ht)),1)
                cv2.putText(pic,k+str(j)+' '+tag(i),(6,21),0,.58,(0,255,255),2)
                pics.append(pic)
                records.append([k+str(j),round(l,2),round(r,2),files[i].name,tag(i),round(dist[i],1),int(ok[i].sum())])
            if pics:save(k+str(j),np.vstack(pics))
    if records:
        with open(out/'views.csv','w',newline='',encoding='utf-8-sig') as s:
            wr=csv.writer(s);wr.writerow(['section','from_m','to_m','image','label','normal_distance','corners']);wr.writerows(records)
    if records:
        with open(out/'photos.csv','w',newline='',encoding='utf-8-sig') as s:
            keys=['file','gimbal_pitch','gimbal_yaw','gimbal_roll','rtk_flag','angle_error','sections']
            wr=csv.writer(s);wr.writerow(keys+['registered'])
            for i,m in enumerate(M):wr.writerow([m.get(k,'') for k in keys]+[i in idx])

    south=(b-a)/87
    west=(c-b)/156
    p=np.load(src/'dense.npz')['points']
    x,y=((p[:,[0,2]]*[1,-1]-a)@np.array([south,west]).T).T
    z=p[:,1]+91.232
    with open(out/'profile.csv','w',newline='') as s:
        wr=csv.writer(s);wr.writerow(['south_m','count','p25','median','p75'])
        for j in range(-45,88):
            sample=z[(x>=j)&(x<j+1)&(y>4)&(y<152)&(z>10)&(z<17)]
            if len(sample):wr.writerow([j,len(sample),*np.round(np.percentile(sample,[25,50,75]),3)])
    with open(out/'door.csv','w',newline='') as s:
        wr=csv.writer(s);wr.writerow(['east_m','count','p10','median','p90'])
        for j in range(0,16):
            sample=z[(x>80.38)&(x<85.09)&(y<=-j)&(y>-j-1)]
            wr.writerow([j,len(sample),*(np.round(np.percentile(sample,[10,50,90]),3) if len(sample) else [])])
    # Sample the roof plane on an 8-pixel grid, including SIMPLE_RADIAL distortion.
    yy,xx=np.mgrid[0:1409:8,0:1521:8]
    q=a+(yy[...,None]/8-70)*south+(175-xx[...,None]/8)*west
    uv,_=project(np.c_[q.reshape(-1,2),np.full(xx.size,-78.7)])
    canvas=np.zeros((1408,1520,3),np.uint8)
    best=np.zeros(canvas.shape[:2],np.float32)
    yy,xx=np.mgrid[:1408,:1520].astype('f')/8
    edges=[]
    for i in idx:
        if M[i]['gimbal_pitch']>-85:continue
        coords=cv2.remap(uv[i].reshape(177,191,2).astype('f'),xx,yy,cv2.INTER_LINEAR)
        pic=cv2.remap(photo(i),coords,None,cv2.INTER_LINEAR)
        score=2600-np.hypot(coords[:,:,0]-2016,coords[:,:,1]-1512)
        mask=(score>best)&(pic.sum(2)>0)
        canvas[mask]=pic[mask];best[mask]=score[mask]
        gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
        lines=cv2.HoughLinesP(cv2.Canny(gray,70,140),1,np.pi/360,65,minLineLength=125,maxLineGap=10)
        if lines is None:continue
        for line in lines:
            x0,y0,x1,y1=line[0]
            if 165<y0<205 and abs(y1-y0)<7 and 145<x0<x1<1430 and gray[y0-8:y0+9,x0:x1].min()>0:
                edges.append([files[i].name,int(x0),int(x1),round(70-(int(y0)+int(y1))/16,2)])
    with open(out/'north.csv','w',newline='') as s:
        wr=csv.writer(s);wr.writerow(['image','left_px','right_px','north_of_model_m']);wr.writerows(edges)
    cv2.rectangle(canvas,(152,560),(1400,1256),(0,220,255),3)
    save('roof',canvas)
    save('roof_preview',cv2.resize(canvas,(760,704),interpolation=cv2.INTER_AREA))
    if records:
        pics=[]
        for name in dict.fromkeys(row[0] for row in records):
            pic=cv2.imread(str(out/(name+'.jpg')))
            pic=pic[:len(pic)//sum(row[0]==name for row in records)]
            pic=cv2.resize(pic,(500,265),interpolation=cv2.INTER_AREA)
            cv2.putText(pic,name,(8,252),0,.7,(0,220,255),2)
            pics.append(pic)
        while len(pics)%3:pics.append(np.zeros_like(pics[0]))
        overview=np.vstack([np.hstack(pics[i:i+3]) for i in range(0,len(pics),3)])
        save('overview',overview)
        save('overview_preview',cv2.resize(overview,(760,795),interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
