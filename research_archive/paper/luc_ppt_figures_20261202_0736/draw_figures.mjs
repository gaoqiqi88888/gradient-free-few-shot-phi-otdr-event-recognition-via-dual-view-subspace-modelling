import fs from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire('file:///C:/Users/rong/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/package.json');
const sharp=require('sharp');
const root='C:/Users/rong/paper/luc_ppt_figures_20261202_0736';
await fs.mkdir(root+'/figures',{recursive:true});
const ink='#283343', line='#667181', purple='#8270AB';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
let a=[];
function begin(h){a=[`<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="${h}" viewBox="0 0 1200 ${h}"><defs>
<linearGradient id="cyan" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#69D4F4" stop-opacity=".30"/><stop offset="1" stop-color="#9F39D5" stop-opacity=".22"/></linearGradient>
<linearGradient id="purple" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#DBD4EB"/><stop offset="1" stop-color="#9180BB" stop-opacity=".50"/></linearGradient>
<linearGradient id="green" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#E0EDBA" stop-opacity=".8"/><stop offset="1" stop-color="#B6D7A8" stop-opacity=".6"/></linearGradient>
<linearGradient id="gold" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#F7E9D4"/><stop offset="1" stop-color="#E6B94E" stop-opacity=".35"/></linearGradient>
<marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="${line}"/></marker>
</defs><rect width="1200" height="${h}" fill="white"/>`];}
function rect(x,y,w,h,fill='cyan',stroke=line,r=7){a.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill.startsWith('#')||fill==='white'?'': 'url(#'}${fill}${fill.startsWith('#')||fill==='white'?'':')'}" stroke="${stroke}" stroke-width="1.5"/>`);}
function txt(s,x,y,size=22,bold=false,anchor='middle',color=ink){const lines=s.split('\n');a.push(`<text x="${x}" y="${y}" text-anchor="${anchor}" font-family="Arial, sans-serif" font-size="${size}" font-weight="${bold?600:400}" fill="${color}">${lines.map((l,i)=>`<tspan x="${x}" dy="${i?size*1.22:0}">${esc(l)}</tspan>`).join('')}</text>`);}
function box(s,x,y,w,h,fill='cyan',size=22,bold=false){rect(x,y,w,h,fill);let n=s.split('\n').length;txt(s,x+w/2,y+h/2-(n-1)*size*.61+size*.34,size,bold);}
function path(points,{dash=false,end=true,color=line,width=1.8}={}){a.push(`<polyline points="${points.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round"${dash?' stroke-dasharray="6 5"':''}${end?' marker-end="url(#tip)"':''}/>`);}
const arrow=(x1,y1,x2,y2,opts)=>path([[x1,y1],[x2,y2]],opts);
function stack(x,y,w,h,fill='cyan',n=3){for(let i=n-1;i>=0;i--)rect(x+i*7,y-i*7,w,h,fill,line,0);}
function wave(x,y,w,h){const pts=Array.from({length:60},(_,i)=>[x+i*w/59,y+h/2+Math.sin(i*1.5)*Math.exp(-(((i-30)/15)**2))*h*.38]);path(pts,{end:false,color:purple,width:1.6});}
async function save(n){a.push('</svg>');const height=n==='03'?2271426/5989320*1200:3121470/5989320*1200;const svg=a.join('\n').replace(/height="\d+" viewBox=/,`height="${height}" viewBox=`);await fs.writeFile(`${root}/figures/Figure${n}.svg`,svg);await sharp(Buffer.from(svg),{density:300}).png().toFile(`${root}/figures/Figure${n}.png`);}

begin(470);
txt('(a) Build class subspaces from labelled supports',22,30,24,true,'start');
txt('(b) Classify a query with fixed class subspaces',22,272,24,true,'start');
for(const [y,s] of [[70,'K labelled\ntraces per class'],[308,'Query trace']]){
 rect(24,y,149,99,'#FAFBFD');txt(s,98,y+30,20);wave(37,y+67,122,22);
 arrow(176,y+49,199,y+49);
 stack(210,y+12,61,50,'cyan');stack(302,y+12,61,50,'purple');
 txt('log-STFT',242,y+89,20,true);txt('reshape',333,y+89,20,true);
 arrow(384,y+49,416,y+49);
 box('Shared frozen\nLUC-DINO',424,y,196,99,'cyan',24,true);
 txt('DINOv3-S/16',522,y+125,20);
 arrow(623,y+49,657,y+49);
}
txt('6 classes · 4096 points per trace',24,212,19,false,'start');
txt('192 × 192 × 3 per view',290,184,19);
txt('Same views and scaling',290,432,19);
box('Class PCA\nfor each view',666,70,199,99,'green',23);
arrow(868,119,901,119);
stack(921,85,241,70,'purple',2);txt('Class means μ\nand bases U',1041,112,22);
box('Mean token residual\nfor each class / view',666,308,199,99,'green',20);
arrow(868,357,901,357);
box('2:1 distance fusion\nMinimum → class label',910,308,266,99,'gold',22);
path([[1041,157],[1041,231],[765,231],[765,305]],{dash:true});
txt('Read fixed support state',918,219,20,false,'middle',purple);
txt('STFT : reshape',1043,432,20);
await save('03');

begin(660);
txt('(a) Frozen encoder and four-layer readout',22,29,24,true,'start');
stack(28,62,79,56,'cyan');txt('192 × 192 × 3',80,148,19);
arrow(124,90,150,90);
box('16 × 16 patch\nprojection',158,56,184,69,'cyan',22);
arrow(345,90,376,90);
box('144 patch tokens\n+ CLS + 4 registers',384,56,254,69,'purple',22);
txt('Width 384 · native RoPE',792,83,21);txt('All weights frozen',792,113,21);
path([[640,90],[910,90],[910,169],[28,169],[28,249]],{end:false});
arrow(28,249,40,249);
// Every block has its own explicitly numbered box; one-based indexing.
for(let i=0;i<12;i++){
 const x=44+i*72;
 box(i>=8?String(i+1)+'\n+ LUC':String(i+1),x,207,53,85,i>=8?'purple':'cyan',i>=8?17:23,true);
 if(i<11)arrow(x+55,249,x+69,249);
 if(i>=8)arrow(x+26.5,293,x+26.5,324,{color:purple});
}
txt('Transformer blocks 1–8',324,322,20);
txt('Corrected blocks 9–12',760,193,21,true);
path([[646.5,324],[864.5,324],[952,324]],{color:purple});
box('Raw mean of 4 layers\nthen token L2',958,286,219,75,'purple',21);
txt('Patch outputs before final LayerNorm',499,362,20,false,'start');
txt('144 × 384',1067,388,21,true);
txt('(b) LUC after each complete native block (ℓ = 9, 10, 11, 12)',22,432,24,true,'start');
box('Input X',24,481,109,69,'cyan',23);
arrow(136,515,157,515);
box('Native block\nY = B(X)',164,481,164,69,'cyan',22);
arrow(331,515,354,515);
box('Patch update\nΔ = Yₚ − Xₚ',362,481,176,69,'purple',22);
arrow(541,515,563,515);
box('Mean direction\nu = g / max(‖g‖₂, ε)',571,481,244,69,'green',20);
arrow(818,515,839,515);
box('Projection\nC = 0.25 Δuuᵀ',847,481,191,69,'green',21);
arrow(1041,515,1060,515);
box('Corrected\nY′ₚ = Yₚ − C',1067,481,115,69,'gold',18);
// Explicit dependence of the patch difference on the block input.
path([[78,481],[78,457],[449,457],[449,478]],{width:1.5});
txt('g = mean of patch updates',694,579,20);
txt('Prefix outputs retain native values for the current input.',24,619,20,false,'start');
txt('Corrected state → next block',1176,619,20,true,'end');
txt('Native attention and RoPE are unchanged.',24,647,20,false,'start');
await save('04');
console.log('Saved SVG and high-resolution PNG figures 3 and 4');
