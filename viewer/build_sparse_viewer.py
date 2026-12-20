import json
import os; ROOT = os.environ.get('NW_ROOT', 'workspace')   # data/workspace root, see README
data = open(ROOT + '/work/viewer_data.json').read()
html = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Night walk 3D map</title>
<meta name="claude:search" content="An interactive 3D point-cloud map of an apartment-complex walk, reconstructed from a phone video with structure-from-motion. Orbit, zoom and switch between a 3D and top-down view, colour points by height or camera colour, and toggle the camera path. Dark viewer with a small control panel, like a SLAM or lidar map viewer.">
<style>
  :root { --bg:#111315; --panel:rgba(20,22,25,.86); --fg:#e8e8e6; --mute:#9a9c9f; --acc:#ff6b4a; }
  html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px/1.4 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow:hidden}
  #c{position:fixed;inset:0}
  .hud{position:fixed;left:14px;top:14px;max-width:min(360px,calc(100vw - 28px));background:var(--panel);border:1px solid #2a2d31;border-radius:10px;padding:12px 14px;backdrop-filter:blur(6px)}
  h1{font-size:16px;margin:0 0 4px;font-weight:650;letter-spacing:.1px}
  .sub{color:var(--mute);font-size:12px;margin-bottom:10px}
  .row{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
  button{background:#22262b;color:var(--fg);border:1px solid #33383e;border-radius:7px;padding:6px 10px;font:inherit;font-size:12.5px;cursor:pointer}
  button.on{background:var(--acc);border-color:var(--acc);color:#111}
  label{font-size:12px;color:var(--mute);display:flex;align-items:center;gap:8px;margin-top:8px}
  input[type=range]{flex:1;accent-color:var(--acc)}
  .legend{display:flex;align-items:center;gap:8px;margin-top:10px;font-size:11.5px;color:var(--mute)}
  .bar{flex:1;height:8px;border-radius:4px;background:linear-gradient(90deg,#30123b,#4686fa,#1ae4b6,#a4fc3c,#fabd2f,#e4460a,#7a0403)}
  .hint{position:fixed;right:14px;bottom:12px;color:var(--mute);font-size:11.5px;background:var(--panel);padding:6px 9px;border-radius:7px}
</style>
</head>
<body>
<canvas id="c"></canvas>
<div class="hud">
  <h1>Night walk — 3D environment map</h1>
  <div class="sub" id="stats"></div>
  <div class="row">
    <button id="mHeight" class="on">Colour: height</button>
    <button id="mRgb">Colour: camera</button>
  </div>
  <div class="row">
    <button id="vPersp">3D view</button>
    <button id="vTop">Top-down</button>
    <button id="tPath" class="on">Camera path</button>
  </div>
  <label>Point size <input id="ps" type="range" min="1" max="8" step="0.5" value="3"></label>
  <label>Max height <input id="mh" type="range" min="1" max="14" step="0.5" value="14"><span id="mhv">14 m</span></label>
  <div class="legend"><span>0 m</span><div class="bar"></div><span>8 m+</span></div>
</div>
<div class="hint">Drag to orbit · scroll / pinch to zoom · right-drag to pan</div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const D = await (await fetch('data.json')).json();
document.getElementById('stats').textContent =
  `${D.n.toLocaleString()} points · ${D.path} m walked · scale from 1.4 m camera height (approx.)`;
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({canvas, antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x111315);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
const controls = new OrbitControls(camera, canvas); controls.enableDamping = true;

const pos = new Float32Array(D.pos), n = D.n;
const rgb = new Float32Array(D.col.map(v => v / 255));
const hgt = new Float32Array(n * 3);
// turbo-like ramp
const stops = [[0,[.19,.07,.23]],[.15,[.27,.53,.98]],[.33,[.1,.89,.71]],[.5,[.64,.99,.24]],[.67,[.98,.74,.18]],[.83,[.89,.27,.04]],[1,[.48,.02,.01]]];
function ramp(t){t=Math.max(0,Math.min(1,t));for(let i=1;i<stops.length;i++){if(t<=stops[i][0]){const [a,ca]=stops[i-1],[b,cb]=stops[i];const f=(t-a)/(b-a);return ca.map((v,k)=>v+(cb[k]-v)*f);}}return stops[stops.length-1][1];}
let cx=0,cz=0,minX=1e9,maxX=-1e9,minZ=1e9,maxZ=-1e9;
for (let i=0;i<n;i++){const h=pos[i*3+1];const c=h<0.3?[.45,.45,.45]:ramp((h-0.3)/8);hgt.set(c,i*3);
  const x=pos[i*3],z=pos[i*3+2];minX=Math.min(minX,x);maxX=Math.max(maxX,x);minZ=Math.min(minZ,z);maxZ=Math.max(maxZ,z);}
cx=(minX+maxX)/2; cz=(minZ+maxZ)/2; const span=Math.max(maxX-minX,maxZ-minZ);
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geo.setAttribute('color', new THREE.BufferAttribute(hgt.slice(), 3));
const mat = new THREE.PointsMaterial({size:3, sizeAttenuation:false, vertexColors:true});
scene.add(new THREE.Points(geo, mat));
// ground grid
const grid = new THREE.GridHelper(Math.ceil(span/5)*5+20, Math.ceil(span/5)+4, 0x3a3f45, 0x24282c);
grid.position.set(Math.round(cx/5)*5, 0, Math.round(cz/5)*5); scene.add(grid);
// path
const tg = new THREE.BufferGeometry(); tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(D.traj), 3));
const path = new THREE.Line(tg, new THREE.LineBasicMaterial({color:0xff6b4a})); scene.add(path);
const tp = D.traj; const mk=(i,c)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(0.6,16,12),new THREE.MeshBasicMaterial({color:c}));m.position.set(tp[i],tp[i+1],tp[i+2]);scene.add(m);return m;};
const s0=mk(0,0x7fdc7f), s1=mk(tp.length-3,0xff5a5a);

function view3d(){camera.up.set(0,1,0);camera.position.set(cx-span*0.55,span*0.55,cz+span*0.75);controls.target.set(cx,0,cz);controls.update();}
function viewTop(){camera.up.set(0,0,-1);camera.position.set(cx,span*1.25,cz+0.001);controls.target.set(cx,0,cz);controls.update();}
view3d();
const $=id=>document.getElementById(id);
function setMode(m){geo.attributes.color.array.set(m==='rgb'?rgb:hgt);geo.attributes.color.needsUpdate=true;$('mHeight').classList.toggle('on',m!=='rgb');$('mRgb').classList.toggle('on',m==='rgb');}
$('mHeight').onclick=()=>setMode('h'); $('mRgb').onclick=()=>setMode('rgb');
$('vPersp').onclick=view3d; $('vTop').onclick=viewTop;
$('tPath').onclick=()=>{path.visible=!path.visible;s0.visible=s1.visible=path.visible;$('tPath').classList.toggle('on',path.visible);};
$('ps').oninput=e=>mat.size=+e.target.value;
const full=geo.attributes.position.array.slice();
$('mh').oninput=e=>{const lim=+e.target.value;$('mhv').textContent=lim+' m';const a=geo.attributes.position.array;
  for(let i=0;i<n;i++){const h=full[i*3+1];a[i*3+1]=h;a[i*3]=h>lim?NaN:full[i*3];}geo.attributes.position.needsUpdate=true;};
function resize(){const w=innerWidth,h=innerHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
addEventListener('resize',resize); resize();
renderer.setAnimationLoop(()=>{controls.update();renderer.render(scene,camera);});
</script>
</body>
</html>'''
open(ROOT + '/work/map3d/index.html', 'w').write(html); open(ROOT + '/work/map3d/data.json','w').write(data)
print('written')
