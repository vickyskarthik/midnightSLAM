import cv2, numpy as np, subprocess, sys, json
W,H=540,960
p=subprocess.Popen(['ffmpeg','-v','error','-i',sys.argv[1],'-fps_mode','passthrough','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','gray','-'],stdout=subprocess.PIPE)
f=750.;K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
fast=cv2.FastFeatureDetector_create(20)
rows=[];prev=None;pp=None;i=0;keys={}
while True:
    b=p.stdout.read(W*H)
    if len(b)<W*H:break
    g=np.frombuffer(b,np.uint8).reshape(H,W)
    r={'i':i,'mean':float(g.mean()),'dark':float((g<25).mean()),'sat':float((g>245).mean()),
       'lap':float(cv2.Laplacian(g,cv2.CV_32F).var())}
    kp=fast.detect(g)
    r['fast']=len(kp)
    cells=set((int(k.pt[0]*4/W),int(k.pt[1]*8/H)) for k in kp); r['cov']=len(cells)/32
    if prev is not None:
        p0=cv2.goodFeaturesToTrack(prev,600,0.01,8)
        if p0 is None or len(p0)<8: r.update(trk=0,flow=np.nan,inl=np.nan,rot=np.nan,par=np.nan)
        else:
            p1,st,_=cv2.calcOpticalFlowPyrLK(prev,g,p0,None,winSize=(21,21),maxLevel=4)
            pb,st2,_=cv2.calcOpticalFlowPyrLK(g,prev,p1,None,winSize=(21,21),maxLevel=4)
            ok=(st[:,0]==1)&(st2[:,0]==1)&(np.linalg.norm((pb-p0)[:,0],axis=1)<1)
            a,c=p0[ok,0],p1[ok,0]
            r['trk']=int(ok.sum()); r['ntrk0']=len(p0)
            r['flow']=float(np.median(np.linalg.norm(c-a,axis=1))) if len(a) else np.nan
            if len(a)>=15:
                E_,m=cv2.findEssentialMat(a,c,K,cv2.RANSAC,0.999,1.0)
                r['inl']=float(m.mean()) if m is not None else np.nan
                try:
                    _,R,t,_=cv2.recoverPose(E_[:3],a,c,K,mask=m.copy())
                    r['rot']=float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
                except Exception: r['rot']=np.nan
                # parallax: residual after infinite homography (rotation-only)
                Hh,hm=cv2.findHomography(a,c,cv2.RANSAC,2.0)
                r['hinl']=float(hm.mean()) if hm is not None else np.nan
            else: r.update(inl=np.nan,rot=np.nan,hinl=np.nan)
    if i%30==0:
        orb=cv2.ORB_create(1500); k,d=orb.detectAndCompute(g,None); keys[i]=d
    rows.append(r);prev=g;i+=1
json.dump(rows,open('rows.json','w'))
# loop closure: compare first 10s keyframes vs last 10s
bf=cv2.BFMatcher(cv2.NORM_HAMMING)
ks=sorted(keys);start=[k for k in ks if k<300];end=[k for k in ks if k>ks[-1]-300]
best=[]
for s in start:
    for e in end:
        if keys[s] is None or keys[e] is None:continue
        m=bf.knnMatch(keys[s],keys[e],k=2);good=[x for x in m if len(x)==2 and x[0].distance<0.75*x[1].distance]
        best.append((len(good),s,e))
print('loop best',sorted(best)[-5:])
