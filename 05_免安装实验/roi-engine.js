/* RF-CityCars | 128x128 car-refinement network. No external runtime.
 * Execute roi-data.js first, then use await CarROI.run(sampleIndex,"RGB42").
 * Input extraction follows citycars_refine/native.py and head.py.
 * This demo evaluates masks on the crop grid, without resampling to a full frame.
 */
(() => {
  'use strict';
  const data = globalThis.CAR_ROI_ARCHIVE;
  const side = 128, pixels = side*side;
  if (!data || data.format !== 1 || data.side !== side) throw Error('请先加载配套的 roi-data.js。');
  const bytes = text => {
    const bin = atob(text), out = new Uint8Array(bin.length);
    for (let i=0; i<out.length; i++) out[i]=bin.charCodeAt(i);
    return out;
  };
  const heads = Object.keys(data.heads);
  const weights = Object.fromEntries(heads.map(name => [name, new Float32Array(bytes(data.heads[name]).buffer)]));
  const samples = data.samples.map(({raw, gt, ...meta}) => {
    const features = bytes(raw), truth = bytes(gt);
    const rgb = new Uint8Array(pixels*3), base = new Uint8Array(pixels), prior = new Float32Array(pixels);
    if (features.length !== pixels*6 || truth.length !== pixels) throw Error('样本尺寸与程序不符。');
    for (let i=0; i<pixels; i++) {
      for(let c=0; c<3; c++) rgb[i*3+c] = features[i*6+c];
      base[i] = +(features[i*6+3] > 127);
      prior[i] = Math.max(.125,Math.abs((features[i*6+4]-128)/32))*(base[i]?1:-1);
    }
    return {...meta, features, rgb, truth, base, prior};
  });
  delete globalThis.CAR_ROI_ARCHIVE;

  // Only this self-contained function is sent to the worker. It has no access
  // to the instance label, the measured IoU, or the original detector scores.
  function forward(raw, weights, name) {
    'use strict';
    const f32 = Math.fround;
    const stride2 = [false,true,true,true,false,false,false];
    let offset = 0;
    function tensor(size, channels) {
      return {size, channels, values: new Float32Array(size*size*channels)};
    }
    function input() {
      const out = tensor(128,9), x = out.values;
      const shape = name.startsWith('Shape'), rival = name.startsWith('Rival');
      for(let p=0; p<16384; p++) {
        const a=p*9, b=p*6;
        if(!shape) for(let i=0; i<3; i++) x[a+i]=f32(f32(raw[b+i]/255)-f32(.4))*4;
        x[a+6]=f32(raw[b+3]/127.5)-1;
        x[a+7]=(raw[b+4]-128)/128;
        x[a+8]=rival ? raw[b+5]/255 : 0;
      }
      if(!shape) for(let y=0; y<128; y++) for(let z=0; z<128; z++) {
        const y0=Math.max(y-3,0), y1=Math.min(y+4,128), x0=Math.max(z-3,0), x1=Math.min(z+4,128);
        const n=(x1-x0)*(y1-y0), p=(y*128+z)*9;
        for(let i=0; i<3; i++) {
          let sum=0;
          for(let r=y0; r<y1; r++) for(let k=x0; k<x1; k++) sum=f32(sum+x[(r*128+k)*9+i]);
          x[p+3+i]=x[p+i]-f32(sum/n);
        }
      }
      return out;
    }
    function conv(src, co, stride) {
      const {size,channels:ci,values:x}=src, width=size/stride;
      const out=tensor(width,co), y=out.values, row=(size+2)*ci;
      const pad=new Float32Array(row*(size+2));
      for(let r=0;r<size;r++) pad.set(x.subarray(r*size*ci, (r+1)*size*ci), (r+1)*row+ci);
      // [out / 8, ky, kx, in, 8] weight layout, eight accumulators per window.
      const kernel=3*ci;
      for(let b=0; b<co; b+=8) {
        const start=offset+b*9*ci;
        for(let r=0; r<width; r++) for(let col=0; col<width; col++) {
          let v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
          let wi=start;
          const origin=(r*row+col*ci)*stride;
          for(let ky=0; ky<3; ky++) {
            const line=origin+ky*row, end=line+kernel;
            for(let k=line; k<end; k++) {
              const value=pad[k];
              v0+=value*weights[wi];   v1+=value*weights[wi+1]; v2+=value*weights[wi+2]; v3+=value*weights[wi+3];
              v4+=value*weights[wi+4]; v5+=value*weights[wi+5]; v6+=value*weights[wi+6]; v7+=value*weights[wi+7];
              wi+=8;
            }
          }
          const p=(r*width+col)*co+b;
          y[p]=v0;y[p+1]=v1;y[p+2]=v2;y[p+3]=v3;y[p+4]=v4;y[p+5]=v5;y[p+6]=v6;y[p+7]=v7;
        }
      }
      offset+=9*ci*co;
      return out;
    }
    function normSilu(t) {
      const c=t.channels,x=t.values, group=c/4, total=t.size*t.size*group;
      for(let a=0; a<c; a+=group) {
        let sum=0, sq=0;
        for(let i=a; i<x.length; i+=c) for(let k=0;k<group;k++) {
          const u=x[i+k]; sum+=u; sq+=u*u;
        }
        const mean=sum/total, inv=1/Math.sqrt(Math.max(0,sq/total-mean*mean)+1e-5);
        for(let i=a; i<x.length; i+=c) for(let k=0;k<group;k++) {
          const w=offset+a+k;
          const v=(x[i+k]-mean)*inv*weights[w]+weights[w+c];
          x[i+k]=v/(1+Math.exp(-v));
        }
      }
      offset+=2*c;
      return t;
    }
    function block(x,co,num) {
      const y=normSilu(conv(x,co,stride2[num]?2:1));
      return normSilu(conv(y,co,1));
    }
    function join(x,skip) {
      const w=x.size, c=x.channels, d=skip.channels, n=skip.size;
      if(n!==w*2) throw Error("Wrong skip size");
      const y=tensor(n,c+d), src=x.values, dst=y.values;
      // Bilinear 2x interpolation with align_corners=False, border replication.
      for(let i=0; i<n; i++) {
        const u=i*.5-.25, lo=Math.floor(u), a=Math.max(0,lo), b=Math.min(w-1,lo+1), fy=u-lo;
        for(let j=0; j<n; j++) {
          const v=j*.5-.25, k=Math.floor(v), l=Math.max(0,k), r=Math.min(w-1,k+1), fx=v-k;
          const tl=(a*w+l)*c, tr=(a*w+r)*c, bl=(b*w+l)*c, br=(b*w+r)*c;
          const pixel=i*n+j, o=pixel*(c+d);
          for(let q=0; q<c; q++) {
            const top=src[tl+q]*(1-fx)+src[tr+q]*fx, bot=src[bl+q]*(1-fx)+src[br+q]*fx;
            dst[o+q]=top*(1-fy)+bot*fy;
          }
          for(let q=0; q<d; q++) dst[o+c+q]=skip.values[pixel*d+q];
        }
      }
      return y;
    }
    if(weights.length!==228129) throw Error("模型参数数量不符。");
    const x0=block(input(),16,0), x1=block(x0,32,1), x2=block(x1,48,2), x3=block(x2,64,3);
    const u2=block(join(x3,x2),48,4), u1=block(join(u2,x1),32,5), u0=block(join(u1,x0),16,6);
    if(offset+17!==weights.length) throw Error("模型结构不符。");
    const delta=new Float32Array(16384);
    for(let i=0; i<delta.length; i++) {
      let s=weights[offset+16];
      for(let k=0;k<16;k++) s+=u0.values[i*16+k]*weights[offset+k];
      if(!Number.isFinite(s)) throw Error("模型数值异常。");
      delta[i]=s;
    }
    return delta;
  }

  function apply(index,delta,strength=1) {
    if(!Number.isInteger(index) || !samples[index] || delta.length!==pixels || !Number.isFinite(strength)) throw Error("修正值或样本无效。");
    const base=samples[index].prior, mask=new Uint8Array(pixels);
    for(let i=0;i<pixels;i++) mask[i]=+(base[i]+delta[i]*strength>0);
    return mask;
  }
  function iou(a,b) {
    if(a.length!==b.length) throw Error('掩膜尺寸不一致。');
    let intersection=0,union=0;
    for(let i=0;i<a.length;i++) {
      if(a[i]||b[i]) union++;
      if(a[i]&&b[i]) intersection++;
    }
    return union ? intersection/union : NaN;
  }
  async function run(index, name='RGB42') {
    if(!Number.isInteger(index) || !samples[index] || !heads.includes(name)) throw Error("请选择有效样本和模型。");
    const raw=samples[index].features, weight=weights[name];
    // One local worker per request. No requests leave the browser.
    if(typeof Worker!=='undefined' && typeof Blob!=='undefined' && typeof URL.createObjectURL==='function') {
      let worker, url;
      try {
        const source="const forward="+forward.toString()+";\nonmessage=e=>{try{const {raw,weight,name}=e.data,t=performance.now();const delta=forward(raw,weight,name);postMessage({delta,ms:performance.now()-t},[delta.buffer]);}catch(err){postMessage({error:String(err)})}};";
        url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
        worker=new Worker(url);
        const result=await new Promise((resolve,reject)=>{
          worker.onmessage=e=>resolve(e.data);
          worker.onerror=e=>{e.preventDefault();reject(new Error(e.message||'Worker 启动失败'));};
          worker.postMessage({raw,weight,name});
        });
        if(!result.error) return {...result,mask:apply(index,result.delta),execution:'worker'};
      } catch(e) {
        // Some browsers disallow Blob workers for a file:// URL. Reuse the same kernel.
      } finally {
        if(worker) worker.terminate();
        if(url) URL.revokeObjectURL(url);
      }
    }
    await new Promise(resolve=>setTimeout(resolve,0));
    const t=performance.now(), delta=forward(raw, weight, name), ms=performance.now()-t;
    return {delta,ms,mask:apply(index,delta),execution:'sync'};
  }
  globalThis.CarROI=Object.freeze({samples,heads,run,iou,apply,side,sourceHashes:data.sourceHashes});
})();
