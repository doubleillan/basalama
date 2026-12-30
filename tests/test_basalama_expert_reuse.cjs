'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const {test}=require('node:test');
const source=fs.readFileSync(path.join(__dirname,'../app/manager/app.js'),'utf8');
function block(start,end){
 const i=source.indexOf(start),j=source.indexOf(end,i);
 assert.ok(i!==-1&&j>i,start);
 return source.slice(i,j);
}
function dashboard(){
 const api=vm.runInNewContext([
  'let residencyPaused=false,expertLiveReady=false;',
  block('const expertLive={','function isExpertLiveActive('),
  block('function updateExpertReuse(','function orderedLayerExperts('),
  block('function stopExpertLiveLoop(','function startExpertLiveLoop('),
  block('function setExpertLiveScope(','function syncExpertLiveScope('),
  'function renderExpertLiveShell(){} function ensureExpertLiveAnim(){}',
  '({push:ingestExpertActivity,scope:setExpertLiveScope,stop:stopExpertLiveLoop,stat(filter){return expertReuseStat((_,label,value,sub)=>({label,value,sub}),filter);}})',
 ].join('\n'),{performance});
 return api;
}
const row=(layer,freq,extra={})=>({layer,tier:freq.map(()=>0),freq,...extra});
const sample=(a,b,extra={})=>({live:true,source:'live',session_id:'one',layers:[row(2,a),row(3,b)],...extra});
const zero=[0,0,0,0];
function compare(m){
 m.push(sample(zero,zero));
 const first=sample([5,0,0,2],[0,1,0,0]);
 m.push(first);m.push(first);
 assert.equal(m.stat('all').value,'—');
 const next=sample([12,1,0,2],[1,1,0,0]);
 m.push(next);m.push(next);
 assert.equal(m.stat('all').value,'33.33%');
 assert.equal(m.stat('2').value,'50.00%');
 assert.equal(m.stat('3').value,'0.00%');
}
test('compares unique routed IDs within the same layer, skipping duplicate polls',()=>{
 const m=dashboard();compare(m);
 m.push(sample([13,1,0,2],[1,1,0,0]));
 assert.equal(m.stat('all').value,'100.00%');
 assert.equal(m.stat('3').value,'—');
});
test('drops the comparison when the measurement changes or counters reset',()=>{
 for(const event of [{session_id:'two'},{model:'other'},{scope:'remote'},{pid:123},{live:false},{layer_pcs:{2:'other'}}]){
  const m=dashboard();compare(m);
  m.push(sample([13,1,0,2],[2,2,1,1],event));
  assert.equal(m.stat('all').value,'—');
 }
 const m=dashboard();compare(m);
 m.push(sample([1,2,0,2],[2,2,1,1]));
 assert.equal(m.stat('all').value,'—');
 m.stop();compare(m);m.scope('other');
 assert.equal(m.stat('all').value,'—');
});
test('omits dense rows and placement snapshots from both sets',()=>{
 const m=dashboard();
 for(let n=0;n<3;n++)m.push({live:true,layers:[
  row(0,[n,n,n],{dense:true}),row(1,[n,n,n],{snapshot:true}),
  row(2,[n,Math.max(0,n-1),0]),row(3,[n])
 ]});
 assert.equal(m.stat('all').value,'50.00%');
 assert.equal(m.stat('0').value,'—');
 assert.equal(m.stat('1').value,'—');
});
