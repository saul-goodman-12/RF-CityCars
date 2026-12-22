'use strict';
(()=>{
const $=id=>document.getElementById(id);
const fmt=(x,n=2)=>x==null||!Number.isFinite(x)?'—':x.toFixed(n);
const delta=x=>(x>0?'+':'')+fmt(x);
function warn(msg){$('error').hidden=false;$('error').textContent=msg;}
if(!window.CarROI||!window.PANELS||typeof carMetrics!=='function'){
 warn('缺少实验文件。请完整解压到新文件夹，不要从压缩包预览页面。');return;
}
const P=window.PANELS,N=window.CarROI,configs=P.configs,keys=Object.keys(P.images);
function tabs(which){
 for(const letter of ['A','B']){
   $('tab'+letter).setAttribute('aria-pressed',String(which===letter));
   $(letter).hidden=which!==letter;
 }
 if(which==='B')metrics();
}
const logs=[];
function updateLog(status){
 $('recordList').replaceChildren(...logs.map(r=>{const li=document.createElement('li');li.textContent=r.title;return li}));
 $('total').textContent=logs.length+' 条';
 $('download').disabled=$('undo').disabled=!logs.length;
 $('saved').textContent=status||'记录暂存在本页，关闭前请下载。';
}
function record(title,rows){
 const date=new Date().toLocaleString('zh-CN',{hour12:false});
 logs.push({title,rows:rows.map(r=>({'记录序号':logs.length+1,'本地时间':date,'数据来源':'KITTI 2015 • 练习子集',...r}))});
 updateLog('已记录。继续做对照或下载 CSV。');
}
$('undo').onclick=()=>{logs.pop();updateLog('已撤销最后一条记录。')};
$('download').onclick=()=>{
 const rows=logs.flatMap(r=>r.rows),head=Array.from(new Set(rows.flatMap(r=>Object.keys(r))));
 const notes=$('memo').value.trim();
 const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const safe=/^[\s]*[=+\-@]/.test(notes)?"'"+notes:notes;
 const data=[head.concat('个人观察与局限'),...rows.map(r=>head.map(k=>r[k]).concat(safe))];
 const url=URL.createObjectURL(new Blob(['\ufeff'+data.map(r=>r.map(quote).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 const link=document.createElement('a');link.href=url;link.download='KITTI_实验记录_'+Date.now()+'.csv';document.body.append(link);link.click();link.remove();
 setTimeout(()=>URL.revokeObjectURL(url),12000);$('saved').textContent='已生成文件，请在下载目录核对。';
};
let index=0,current=null,pending=false;
const sample=()=>N.samples[index];
const pct=(a,b)=>100*N.iou(a,b);
function edge(m,i){return m[i]&&(i<128||i>=16256||i%128===0||i%128===127||!m[i-1]||!m[i+1]||!m[i-128]||!m[i+128]);}
function draw(canvas,s,mask,colour,mark){
 const ctx=canvas.getContext('2d'),img=ctx.createImageData(128,128),p=img.data;
 for(let i=0;i<16384;i++){
  const a=mask&&mask[i]?(edge(mask,i)?1:.36):0,white=mark&&edge(s.truth,i);
  for(let k=0;k<3;k++)p[i*4+k]=white?255:(1-a)*s.rgb[i*3+k]+a*colour[k];
  p[i*4+3]=255;
 }
 ctx.putImageData(img,0,0);
}
const green=[0,230,175],gold=[255,170,32],sky=[92,175,255];
function refresh(){
 const s=sample(),gt=$('showTruth').checked,t=+$('strength').value;
 $('lambda').value=fmt(t);
 draw($('truth'),s,s.truth,sky,true);draw($('base'),s,s.base,gold,gt);
 $('before').textContent=fmt(pct(s.base,s.truth))+'%';
 $('caseInfo').textContent='图片 '+s.file+'　实例 '+s.id+'　候选置信度 '+fmt(s.score,3)+'　局部网格 128 × 128';
 $('strength').disabled=$('saveA').disabled=!current||pending;
 $('reset').disabled=!current||pending;
 if(!current){
   draw($('after'),s,null,green,false);
   $('afterIoU').textContent=pending?'计算中':'待运行';
   $('outcome').textContent=pending?'正在本机计算卷积与掩膜…':'蓝色为标注，橙色为基线。运行后可在右图查看绿色预测。';
   return;
 }
 const mask=N.apply(index,current.delta,t),acc=pct(mask,s.truth),gain=acc-pct(s.base,s.truth);
 let improved=0,worse=0;
 for(let i=0;i<mask.length;i++)if(mask[i]!==s.base[i]){if(mask[i]===s.truth[i])improved++;else worse++;}
 draw($('after'),s,mask,green,gt);
 Object.assign(current,{gain,improved,worse,acc,strength:t});
 $('afterIoU').textContent=fmt(acc)+'%';
 $('outcome').textContent=current.name+'　局部 IoU 变化 '+delta(gain)+' 个百分点。修对 '+improved+' 个网格点，新改错 '+worse+' 个。';
}
function clear(){
 current=null;$('strength').value='1';
 $('runStatus').textContent='用实际权重计算 228,129 个参数的细化网络。';refresh();
}
for(const [i,s] of N.samples.entries()){
 const btn=document.createElement('button'),c=document.createElement('canvas'),span=document.createElement('span');
 c.width=c.height=128;draw(c,s,null,sky,false);
 span.innerHTML='车辆 '+(i+1)+'<br><small>图 '+s.file.slice(0,6)+'</small>';
 btn.dataset.idx=i;btn.append(c,span);
 btn.onclick=()=>{if(pending)return;index=i;for(const b of $('tiles').children){b.classList.toggle('active',b===btn);b.setAttribute('aria-pressed',String(b===btn))}clear()};
 $('tiles').append(btn);
}
$('tiles').firstElementChild.click();
$('head').onchange=clear;$('strength').oninput=refresh;$('showTruth').onchange=refresh;
$('reset').onclick=()=>{$('strength').value=1;refresh()};
$('run').onclick=async()=>{
 if(pending)return;
 const name=$('head').value;
 pending=true;current=null;
 const disable=x=>{for(const b of [$('head'),$('run'),...$('tiles').children])b.disabled=x};
 disable(true);$('run').textContent='正在运行…';$('runStatus').textContent='本机处理，不上传数据。';refresh();
 try{
  const out=await N.run(index,name);
  current={...out,name};
  $('runStatus').textContent=name+' 已完成。浏览器局部前向用时 '+fmt(out.ms,1)+' ms。';
 }catch(err){$('runStatus').textContent='运行未成功。请完整解压后用新版 Edge 或 Chrome 打开。'+err.message;}
 finally{pending=false;disable(false);$('run').textContent='运行细化网络';refresh()}
};
$('saveA').onclick=()=>{
 if(!current)return;
 const s=sample(),r=current;
 record('甲 · '+s.file+' / 实例 '+s.id+' / '+r.name+' / 强度 '+fmt(r.strength)+' / 局部 IoU '+fmt(r.acc)+'%',[
 {'工作':'浏览器本地局部前向','图片编号':s.file,'方案':'B42 / 384 + '+r.name,'实例编号':s.id,'候选序号':s.query,
  '裁剪框xyxy':s.box.join(' '),'修正强度':r.strength,'原局部IoU百分数':fmt(pct(s.base,s.truth),5),
  '新局部IoU百分数':fmt(r.acc,5),'变化百分点':fmt(r.gain,5),'修对网格点':r.improved,'改错网格点':r.worse,'本机局部前向ms':fmt(r.ms,3)}]);
 $('saveA').textContent='已记录 ✓';setTimeout(()=>$('saveA').textContent='记录这次结果',1200);
};
function opt(sel,k,label){$(sel).add(new Option(label,k))}
for(const k of keys){
 opt('frame',k,k+'　'+P.images[k].gt.length+' 辆车');
 const lab=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=true;c.value=k;c.onchange=metrics;
 lab.append(c,document.createTextNode(k.slice(0,6)));$('scope').append(lab);
}
configs.forEach((c,i)=>opt('frameModel',i,c.name));
const toggle=k=>[...$('scope').querySelectorAll('input')].forEach(e=>e.checked=k===null||e.value===k);
const getSel=()=>[...$('scope').querySelectorAll('input:checked')].map(e=>e.value);
const limit=()=>+$('conf').value/100;
$('frameModel').value='3';
$('timingInfo').textContent='计时来自原机 '+P.gpu+'，PyTorch '+P.torch+'，'+P.precision+'。每种方案在首图预热一次，每图测 '+P.repeats+' 次。表格汇总所勾选图片的所有重复，按线性插值取中位数和第 95 百分位。计时从解码后的图像到原尺寸掩膜，含同步，不含模型加载、读盘、可视化和评分。两种 672 推理方法轮换，864 另行测量。这里只看小样本现象。';
const colors=[[16,225,194],[255,169,53],[104,185,255],[255,130,181],[162,237,82],[197,153,252]];
const spanCache=new Map();
function decode(data){
 if(spanCache.has(data))return spanCache.get(data);
 const b=atob(data),raw=new Uint8Array(b.length);
 for(let i=0;i<b.length;i++)raw[i]=b.charCodeAt(i);
 const v=new Uint32Array(raw.buffer);spanCache.set(data,v);return v;
}
function scene(){
 const k=$('frame').value,im=P.images[k],mode=configs[+$('frameModel').value];
 if($('photo').dataset.id!==k){$('photo').src='samples/images/'+k+'.png';$('photo').dataset.id=k;}
 const cv=$('overlay');cv.width=im.w;cv.height=im.h;
 const ctx=cv.getContext('2d'),px=ctx.createImageData(im.w,im.h),w=im.w,h=im.h;
 const pix=px.data,gt=new Uint16Array(w*h);
 const visible=mode.masks[k].filter(x=>x[1]>=limit());
 for(const [i,score,mask] of visible.slice().reverse()){
   const c=colors[i%colors.length];
   for(const span of decode(mask)){
     const y=span>>>22,l=(span>>>11)&2047,r=span&2047;
     for(let x=l;x<r;x++){let a=4*(w*y+x);pix[a]=c[0];pix[a+1]=c[1];pix[a+2]=c[2];pix[a+3]=x===l||x===r-1?249:116;}
   }
 }
 if($('gt').checked){
  im.gt.forEach((v,i)=>{for(const span of decode(v)){const y=span>>>22;gt.fill(i+1,y*w+((span>>>11)&2047),y*w+(span&2047))}});
  for(let i=0;i<gt.length;i++)if(gt[i]&&(gt[i-1]!==gt[i]||gt[i+1]!==gt[i]||gt[i-w]!==gt[i]||gt[i+w]!==gt[i]||i%w===0||i%w===w-1))pix.fill(255,4*i,4*i+4);
 }
 ctx.putImageData(px,0,0);
 $('imageLabel').textContent='图 '+k+'　'+im.gt.length+' 辆标注汽车　·　显示 '+visible.length+' 个候选　·　'+mode.name+(getSel().includes(k)?'':'　·　此图未计入下表');
}
function percentile(a,p){
 const q=(a.length-1)*p,i=Math.floor(q);
 return a[i]+(a[Math.ceil(q)]-a[i])*(q-i);
}
let last=[];
function metrics(){
 const selected=getSel(),threshold=limit();
 $('threshold').value=fmt(threshold);scene();$('metrics').tBodies[0].replaceChildren();
 $('saveB').disabled=!selected.length;
 last=configs.map((c,i)=>{
   const m=carMetrics(c.table,selected,threshold),ms=selected.flatMap(k=>c.times[k]).sort((a,b)=>a-b);
   const mid=ms.length?percentile(ms,.5):null,p95=ms.length?percentile(ms,.95):null;
   const tr=$('metrics').tBodies[0].insertRow();tr.className=i===+$('frameModel').value?'sel':'';
   const btn=document.createElement('button');btn.textContent=c.name;btn.onclick=()=>{$('frameModel').value=i;metrics()};
   tr.insertCell().append(btn);
   [fmt(m.AP),fmt(m.AP50),fmt(m.AP75),m.TP,m.FP,m.FN,fmt(mid),fmt(p95)].forEach(v=>tr.insertCell().textContent=ms.length?v:'—');
   return {...m,name:c.name,mid,p95};
 });
 $('count').textContent='参与评分　'+selected.length+' / '+keys.length+' 张　·　'+last[0].positives+' 辆独立汽车';
 $('summary').textContent=selected.length?'固定 672 训练，672 加细化相对直接 672 的 Mask AP 变化为 '+delta(last[3].AP-last[2].AP)+' 点，相对直接 864 为 '+delta(last[3].AP-last[4].AP)+' 点。':'请至少勾选一张图。';
}
$('conf').oninput=metrics;$('frameModel').onchange=metrics;$('frame').onchange=scene;$('gt').onchange=scene;
$('c40').onclick=()=>{$('conf').value=40;metrics()};
$('c60').onclick=()=>{$('conf').value=60;metrics()};
$('only').onclick=()=>{toggle($('frame').value);metrics()};
$('all').onclick=()=>{toggle(null);metrics()};
$('saveB').onclick=()=>{
 const sel=getSel();if(!sel.length)return;
 record('乙 · '+sel.length+' 张图 / '+last[0].positives+' 辆 / 门槛 '+fmt(limit())+' / 五组整图复算',last.map(r=>({
 '工作':'原机预测重新计分','图片编号':sel.join(' '),'方案':r.name,'图片数':r.images,'独立车辆':r.positives,'置信度门槛':limit(),'Mask AP':fmt(r.AP,6),
 'AP50':fmt(r.AP50,6),'AP75':fmt(r.AP75,6),'TP':r.TP,'FP':r.FP,'FN':r.FN,'原机中位ms':fmt(r.mid,5),'原机P95ms':fmt(r.p95,5),
 '原机每图重复':P.repeats,'原机硬件':P.gpu,'原机精度':P.precision})));
 $('saveB').textContent='已记录 ✓';setTimeout(()=>$('saveB').textContent='记录五组结果',1200);
};
$('tabA').onclick=()=>tabs('A');$('tabB').onclick=()=>tabs('B');
tabs(location.hash.toLowerCase()==='#b'?'B':'A');
})();
