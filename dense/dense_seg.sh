set -e
for K in 0 1; do
D=${NW_ROOT:-$PWD/workspace}/dense$K; mkdir -p $D/images
python3 -I - <<PY
import pycolmap, numpy as np, subprocess, cv2
r=pycolmap.Reconstruction('${NW_ROOT:-$PWD/workspace}/map/sparse/$K')
names={int(im.name[:5]):im.name for im in r.images.values()}
T=[float(l.split(',')[0]) for l in open('${NW_ROOT:-$PWD/workspace}/vid/ts.csv') if l.strip()]
want={int(np.ceil(T[i]*30-1e-6)):names[i] for i in names}
W,H=720,1280
p=subprocess.Popen(['ffmpeg','-v','error','-i','${NW_ROOT:-$PWD/workspace}/work/night_walk_anonymised.mp4','-vf',f'scale={W}:{H}','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
n=-1;last=max(want)
while n<last:
    b=p.stdout.read(W*H*3)
    if len(b)<W*H*3:break
    n+=1
    if n in want: cv2.imwrite('$D/images/'+want[n],np.frombuffer(b,np.uint8).reshape(H,W,3),[cv2.IMWRITE_JPEG_QUALITY,95])
p.kill()
pycolmap.undistort_images('$D/undist','${NW_ROOT:-$PWD/workspace}/map/sparse/$K','$D/images')
rr=pycolmap.Reconstruction('$D/undist/sparse'); import os; os.makedirs('$D/undist/sparse_txt',exist_ok=True); rr.write_text('$D/undist/sparse_txt')
PY
mv $D/undist/sparse $D/undist/sparse_bin && mv $D/undist/sparse_txt $D/undist/sparse
cd $D && ${NW_ROOT:-$PWD/workspace}/mvs/build/bin/InterfaceCOLMAP -i undist -o scene.mvs --image-folder undist/images -w $D > iface.log 2>&1
${NW_ROOT:-$PWD/workspace}/mvs/build/bin/DensifyPointCloud scene.mvs -w $D --resolution-level 1 --max-threads 2 --number-views 6 --number-views-fuse 3 --estimate-colors 2 -v 2 > densify.log 2>&1
echo "SEG$K done $(grep -o 'completed: [0-9]* points' densify.log | tail -1)"
done
echo ALL_DONE
