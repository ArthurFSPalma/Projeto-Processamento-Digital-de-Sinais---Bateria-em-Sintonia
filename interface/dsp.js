/* STFT: FFT radix-2, janela Hann, amplitude unilateral relativa a full scale. */
(function(root){
const plans=new Map();
function plan(n){
 if(plans.has(n))return plans.get(n);
 if(n<2||(n&(n-1)))throw new Error('FFT requer potência de dois.');
 const window=new Float64Array(n),stages=[];let sum=0;
 for(let i=0;i<n;i++){window[i]=.5-.5*Math.cos(2*Math.PI*i/(n-1));sum+=window[i]}
 for(let len=2;len<=n;len<<=1){const c=new Float64Array(len/2),s=new Float64Array(len/2);for(let j=0;j<len/2;j++){c[j]=Math.cos(-2*Math.PI*j/len);s[j]=Math.sin(-2*Math.PI*j/len)}stages.push({len,c,s})}
 const result={window,sum,stages};plans.set(n,result);return result;
}
function spectrum(input,n=1024){
 const re=new Float64Array(n),im=new Float64Array(n),p=plan(n),sum=p.sum;
 for(let i=0;i<n;i++)re[i]=(input[i]||0)*p.window[i];
 for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)[re[i],re[j]]=[re[j],re[i]]}
 for(const {len,c,s} of p.stages)for(let i=0;i<n;i+=len){for(let j=0;j<len/2;j++){const a=i+j,b=a+len/2,tr=re[b]*c[j]-im[b]*s[j],ti=re[b]*s[j]+im[b]*c[j];re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti}}
 const out=new Float32Array(n/2+1);for(let k=0;k<out.length;k++){const a=Math.hypot(re[k],im[k])*(k===0||k===n/2?1:2)/sum;out[k]=20*Math.log10(Math.max(a,1e-6))}return out;
}
function compareLevels(a,b,start=0,end=Math.min(a.length,b.length)){
 start=Math.max(0,Math.floor(start));end=Math.min(a.length,b.length,Math.floor(end));
 if(end<=start)return null;
 let aa=0,bb=0;for(let i=start;i<end;i++){aa+=a[i]*a[i];bb+=b[i]*b[i]}
 const rmsA=Math.sqrt(aa/(end-start)),rmsB=Math.sqrt(bb/(end-start));
 return {rmsA,rmsB,db:aa>0&&bb>0?10*Math.log10(bb/aa):null,energy:aa>0?100*bb/aa:null};
}
root.BateriaDSP={spectrum,compareLevels};if(typeof module!=='undefined')module.exports=root.BateriaDSP;
})(typeof window!=='undefined'?window:globalThis);
