import cv2, numpy as np, subprocess, os, sys
W,H=540,960; src=sys.argv[1]; out=sys.argv[2]
t=[float(l.split(',')[0]) for l in open(sys.argv[3]) if l.strip()]
base=1797692925  # 2026-12-19T15:08:45Z (creation_time)
d=os.path.join(out,'mav0/cam0/data'); os.makedirs(d,exist_ok=True)
p=subprocess.Popen(['ffmpeg','-v','error','-i',src,'-fps_mode','passthrough','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','gray','-'],stdout=subprocess.PIPE)
csv=open(os.path.join(out,'mav0/cam0/data.csv'),'w'); csv.write('#timestamp [ns],filename\n')
tum=open(os.path.join(out,'rgb.txt'),'w'); tum.write('# timestamp filename\n')
ts=open(os.path.join(out,'times.txt'),'w'); i=0
while True:
    b=p.stdout.read(W*H)
    if len(b)<W*H: break
    ns=base*10**9+int(round(t[i]*1e9)); fn=f'{ns}.png'
    cv2.imwrite(os.path.join(d,fn),np.frombuffer(b,np.uint8).reshape(H,W),[cv2.IMWRITE_PNG_COMPRESSION,3])
    csv.write(f'{ns},{fn}\n'); tum.write(f'{ns/1e9:.6f} mav0/cam0/data/{fn}\n'); ts.write(f'{ns}\n'); i+=1
print(i,len(t))
