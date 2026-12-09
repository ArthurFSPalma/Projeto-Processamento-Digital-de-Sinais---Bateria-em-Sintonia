const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync('real-app.js','utf8');const start=source.indexOf('function gainFor('),end=source.indexOf('function updateGains(',start);const context={mode:'separate',gains:{surdo:.5},muted:{surdo:false},solo:null};vm.createContext(context);vm.runInContext(source.slice(start,end),context);assert.equal(context.gainFor('original'),1);assert.equal(context.gainFor('surdo'),.5);context.solo='caixa';assert.equal(context.gainFor('original'),1);assert.equal(context.gainFor('surdo'),0);context.mode='identify';assert.equal(context.gainFor('surdo'),1);
const {spectrum}=require('./dsp.js'),n=1024,k=32,x=Float32Array.from({length:n},(_,i)=>Math.sin(2*Math.PI*k*i/n)),db=spectrum(x);assert(Math.abs(db[k])<.05);assert.equal(db.indexOf(Math.max(...db)),k);assert(spectrum(new Float32Array(n)).every(v=>Number.isFinite(v)&&v< -100));
console.log('8 verificações de ganho e FFT aprovadas.');

const {compareLevels}=require('./dsp.js');
const half=compareLevels([1,-1],[.5,-.5]);assert(Math.abs(half.db+6.020599913)<1e-8);assert.equal(half.energy,25);
assert.equal(compareLevels([0],[0]).db,null);assert.equal(compareLevels([0],[0]).energy,null);
assert.equal(compareLevels([1,1],[1,.5],0,1).db,0);assert.equal(compareLevels([1],[1],1,1),null);
console.log('6 verificações adicionais de nível RMS, silêncio e seleção de trecho aprovadas.');
