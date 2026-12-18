import test from 'node:test';
import assert from 'node:assert/strict';
import {placementEngine} from '../assets/ledger.mjs';
import {dense, moe, sparse, packed} from '../scripts/examples.mjs';
import {report} from '../scripts/report.mjs';

const {build, analyze, scales, split, storage, locate, find} = placementEngine();

test('N16 vocabulary remainder and non-contiguous owner order', () => {
  const owners = Array.from({length:120}, (_,i)=>119-i);
  const shards = split([129280,5120],0,owners,16);
  assert.deepEqual(shards[0],{owner:119,rank:0,slice:[[0,1072],[0,5120]]});
  assert.deepEqual(shards.at(-1).slice,[[128192,129280],[0,5120]]);
  assert.equal(shards.filter(x=>x.slice[0][1]-x.slice[0][0]===1088).length,40);
  assert.throws(()=>split([17,8],0,[1,2],16));
});

test('FP4 rounds each physical row and scales cover the partial group', () => {
  assert.equal(storage([3,5],'FP4'),9);
  const t = moe().steps[1].tensors[0];
  assert.deepEqual(scales(t,1,4).shape,[4,2]);
  assert.deepEqual(scales(t,1,4).shards.map(s=>s.owner),[9,2]);
  const crossing = {...t,shards:split(t.shape,1,[9,2])};
  assert.throws(()=>scales(crossing,1,4),/scale group/);
  const spec = moe();
  spec.steps[1].tensors[0].shards[0].physical=[5,2];
  assert.equal(build(spec).records[0].payload,5);
});

test('slices with equal total volume can still overlap or miss a tail', () => {
  const s=dense(), t=s.steps[1].tensors[0];
  t.shards[1].slice[0]=[2,5];
  assert.throws(()=>build(s),/overlapping logical/);
  t.shards[1].slice[0]=[3,5];
  assert.throws(()=>build(s),/incomplete/);
  t.shards[1].slice[0]=[3,11];
  assert.throws(()=>build(s),/out of range/);
});

test('replicas and explicit sharing have different byte costs', () => {
  const s=dense(), t=s.steps[1].tensors[0];
  t.copies=2;
  t.shards.push({owner:1,replica:1,slice:[[0,10],[0,4]]});
  const p=build(s);
  assert.equal(p.pages[1].added,160);
  assert.equal(p.pages[3].added,0);
  assert.deepEqual(p.pages[3].reuse,[{id:'embedding',index:1}]);
  s.steps[3].reuse=['unbound'];
  assert.throws(()=>build(s),/reuse/);
});

test('a card can fit in aggregate and overflow locally, with a quantified remap', () => {
  const {plan:p,trials:[trial]}=analyze(moe());
  assert.equal(p.limit,24);
  assert.equal(p.final.total,56);
  assert.equal(p.pages[1].added,24);
  assert.equal(p.final.peak,28);
  assert.deepEqual(p.final.over,[2,9]);
  assert.deepEqual([p.first.tensor.id,p.first.owner,p.first.index],['L1.shared.scale',2,2]);
  assert.equal(trial.result.peak,16);
  assert.equal(trial.result.total,56);
  assert.equal(trial.result.over.length,0);
  assert.equal(p.records[0].owner,9);
  assert.equal(p.records[2].gap,2);
});

test('reject a missing mitigation or invalid remap, retain an infeasible baseline', () => {
  const s=moe();
  s.candidates[0].maps.shared=[2,2,7,9];
  assert.throws(()=>analyze(s),/permutation/);
  delete s.candidates;
  assert.throws(()=>analyze(s),/quantified/);
  s.remedy={action:'Move L1',owner:2,savedBytes:16,basis:'10 + 2 + 4',cost:'Transfer inputs'};
  assert.equal(analyze(s).plan.final.peak,28);
});

test('deployment intervals count occupied bytes once and keep the highest end', () => {
  const s=dense();
  s.addresses='deployment';
  s.layoutSource='test export';
  for (const [i,step] of s.steps.entries()) {
    for (const shard of step.tensors?.[0].shards ?? []) shard.offset=({1:32,2:0,4:112})[i];
  }
  const p=build(s);
  assert.equal(p.final.total,136);
  assert.equal(p.final.peak,120);
  assert.equal(p.first.index,4);
  const shard=s.steps[2].tensors[0].shards[0];
  shard.offset=33;
  assert.throws(()=>build(s),/misaligned/);
  shard.offset=32;
  assert.throws(()=>build(s),/resident/);
  delete shard.offset;
  assert.throws(()=>build(s),/index/);
});

test('bad owners, repeated allocations and undersized payloads fail closed', () => {
  const s=dense(), shard=s.steps[1].tensors[0].shards[0];
  shard.owner=44;
  assert.throws(()=>build(s),/owner/);
  shard.owner=2;
  shard.bytes=1;
  assert.throws(()=>build(s),/short allocation/);
  shard.bytes=24;
  shard.allocation='a';
  s.steps[2].tensors[0].shards[0].allocation='a';
  assert.throws(()=>build(s),/Repeated allocation/);
});

test('deep links, half-open search, previous rows and repeated navigation', () => {
  const p=build(dense());
  assert.deepEqual(locate(p,'#placement/proj/2'),{index:2,owner:2});
  assert.equal(locate(p,'#layer/0'),null);
  assert.deepEqual(locate(p,'#placement/unknown/8'),{index:0,owner:0});
  for (const i of [2,4,2]) {
    assert.equal(find(p,i,2,'all','0x18')[0].tensor.id,'L0.proj');
    assert.equal(find(p,i,2,'prior','emb').length,1);
  }
  assert.equal(find(p,2,2,'new','0x20').length,0);
  assert.equal(find(p,1,2,'all','L0').length,0);
  assert.deepEqual(p.pages.map(x=>x.total),[0,80,112,112,136,136]);
});

test('standalone output contains one offline module even with hostile labels', () => {
  const s=dense();
  s.steps[0].title='</script><script>throw 1</script>';
  const html=report(s);
  assert.equal(html.split('</script>').length,2);
  assert.ok(!html.includes('src='));
  new Function(html.split('<script type="module">')[1].split('</script>')[0]);
});

test('40 layers on 120 cores retain every layer and the same ordered ranks', () => {
  const s=dense();
  const cores=Array.from({length:120},(_,i)=>i);
  s.topology=Array.from({length:4},(_,i)=>({
    name:'Device '+i,columns:6,cores:cores.slice(i*30,i*30+30)
  }));
  s.capacity=1024*1024;
  s.reserve=4096;
  const owners=[...cores.slice(90),24,25,54,55,84,85];
  const shape=[2304,32];
  const blocks=Array.from({length:40},(_,i)=>({
    id:'L'+i,group:'L'+i,title:'Up',reason:'Ordered output rows',
    tensors:[{id:'L'+i+'.up',shape,axes:['N','K'],dtype:'FP8',source:'Fixture',
      shards:split(shape,0,owners)}]
  }));
  s.steps=[s.steps[0],...blocks,s.steps.at(-1)];
  const plan=build(s);
  assert.equal(plan.final.total,40*2304*32);
  assert.equal(plan.final.high.get(2),0);
  assert.equal(plan.pages[21].used.get(24),21*64*32);
  assert.equal(plan.intervals.get(24).at(-1).shard.rank,30);
  assert.equal(plan.intervals.get(90)[0].shard.rank,0);
  assert.equal(plan.final.hot.length,36);
});

test('an unchanged hotspot cannot count as an improvement', () => {
  const s=moe();
  const original=s.candidates[0];
  s.candidates=[{...original,maps:{shared:[2,5,7,9]}}];
  assert.throws(()=>analyze(s),/improving candidate/);
  s.candidates[0].maps={};
  assert.throws(()=>analyze(s),/improving candidate/);
  s.candidates.push(original);
  assert.equal(analyze(s).trials.length,2);
  s.remedy={savedBytes:-1};
  assert.throws(()=>analyze(s),/quantified/);
});

test('physical holes follow offsets, capacity follows first use, append uses the final region',()=>{
  const {space}=placementEngine();
  const s=dense();
  s.addresses='deployment';
  s.layoutSource='Fixture';
  s.weightRegion={start:0,end:104,alignment:16};
  s.steps=s.steps.slice(0,3);
  for(const r of s.steps[1].tensors[0].shards)r.offset=64;
  for(const r of s.steps[2].tensors[0].shards)r.offset=8;
  const plan=build(s);
  const first=space(plan,1,1), last=space(plan,2,1);
  assert.equal(first.free,80);
  assert.equal(first.append,8);
  assert.equal(space(plan,1,2).append,8); // 88 rounds to 96.
  assert.equal(space(plan,0,1).append,8);
  assert.deepEqual(last.largest,[24,64]);
  assert.equal(last.free,64);
  assert.equal(last.append,8);
  assert.deepEqual(last.bands.map(b=>[b.kind,b.start,b.end]),[
    ['free',0,8],['new',8,24],['free',24,64],['prior',64,96],['free',96,112]
  ]);
  assert.equal(plan.pages[2].used.get(1),48);
  assert.equal(plan.pages[2].high.get(1),96);
  assert.throws(()=>build({...s,weightRegion:{start:0,end:120,alignment:8}}),/region/);
});

test('alignment counts once and overflow only clips the drawing',()=>{
  const {space}=placementEngine();
  const s=dense();
  s.alignment=16;
  const p=build(s);
  assert.equal(space(p,2,2).free,p.limit-p.pages[2].used.get(2));
  assert.deepEqual(space(p,2,2).bands.map(b=>b.kind),['prior','new','free']);
  const over=build(moe());
  const c=over.final.hot[0];
  const layout=space(over,over.final.index,c);
  assert.equal(layout.free,0);
  assert.equal(layout.bands.at(-1).end,over.limit);
  assert.ok(over.final.high.get(c)>over.limit);
});

test('sparse deployment never credits repacking to an empty or identity mapping',()=>{
  const s=sparse(), c=s.candidates[0];
  for(const maps of [{},{B:[0,1]}]){
    c.maps=maps;
    assert.throws(()=>analyze(s),/quantified/);
    s.remedy={owner:0,action:'Relocate B',basis:'Move 40 B to Core 1',savedBytes:40,cost:'Transfer'};
    const {plan,packing,trials:[trial]}=analyze(s);
    assert.deepEqual(plan.records.map(r=>[r.start,r.end]),[[0,40],[80,120]]);
    assert.deepEqual([plan.final.total,plan.final.peak,plan.first.owner],[80,120,0]);
    assert.deepEqual(placementEngine().space(plan,2,0).largest,[40,80]);
    assert.deepEqual([packing.peak,trial.result.peak,trial.gain,trial.improved],[80,80,0,false]);
    delete s.remedy;
  }
  delete s.candidates;
  assert.throws(()=>analyze(s),/quantified/);
});

test('remapping gain uses the same trial allocator on both sides',()=>{
  const {plan,packing,trials:[trial]}=analyze(sparse());
  assert.deepEqual([plan.final.peak,packing.peak,trial.result.peak,trial.gain],[120,80,40,40]);
  assert.equal(trial.improved,true);
  assert.equal(analyze(moe()).trials[0].gain,12);
});

test('remapping keeps independent source allocations distinct on the destination Core',()=>{
  const s=sparse(), [start,a,b,end]=s.steps;
  const c={owner:1,allocation:'B/1',slice:[[0,10]],offset:0};
  const local={id:'C',source:'Fixture',axes:['K'],shape:[10],dtype:'U8',shards:[c]};
  s.steps=[start,{...a,id:'C',tensors:[local]},b,a,end];
  const moved=b.tensors[0].shards[0];
  for(const id of [undefined,'slot0']){
    moved.allocation=id;
    c.allocation=id ?? 'B/1';
    const {plan,packing,trials:[trial]}=analyze(s);
    assert.deepEqual([plan.final.peak,packing.peak,trial.result.peak],[120,80,50]);
    const rows=build(s,s.candidates[0]).intervals.get(1);
    assert.deepEqual(rows.map(r=>[r.start,r.end]),[[0,10],[10,50]]);
    assert.equal(rows[0].allocation,c.allocation);
    assert.notEqual(rows[1].allocation,rows[0].allocation);
    assert.equal(rows[1].shard.allocation,id);
    assert.doesNotThrow(()=>report(s));
  }
  a.tensors[0].shards[0].allocation='slot0';
  assert.throws(()=>build(s,s.candidates[0]),/Repeated allocation/);
});

test('byte-packed FP4 preserves row boundaries, padding, scales and explicit layouts',()=>{
  for(const [cols,bytes] of [[3,4],[4,4],[5,6]]){
    const s=packed(), t=s.steps[1].tensors[0];
    t.shape=[4,cols];
    for(const r of t.shards){
      r.slice[1]=[0,cols];
      r.physical=[2,Math.ceil(cols/2)];
    }
    s.steps[1].tensors[1]=scales(t,1,4);
    const p=build(s);
    assert.equal(p.records[0].payload,bytes);
    delete t.shards[0].physical;
    assert.deepEqual(build(s).records[0].physical,[2,Math.ceil(cols/2)]);
    assert.equal(p.records[2].payload,2*Math.ceil(cols/4));
    const r=t.shards[0];
    r.bytes=bytes-1;
    assert.throws(()=>build(s),/short allocation/);
    delete r.bytes;
    r.physical=[bytes-1];
    assert.throws(()=>build(s),/undersized storage/);
    r.physical=[4,2];
    r.bytes=12;
    assert.deepEqual([build(s).records[0].payload,build(s).records[0].bytes],[8,12]);
    r.bytes=bytes;
    assert.throws(()=>build(s),/short allocation/);
  }
  assert.equal(analyze(packed()).plan.final.total,analyze(moe()).plan.final.total);
  for(const dtype of ['BF16','FP16','FP8']){
    const s=dense(),t=s.steps[1].tensors[0];
    t.dtype=dtype;
    t.shards[0].physical=[4,3];
    assert.equal(build(s).records[0].payload,dtype==='FP8'?12:24);
    t.shards[0].storageDtype='U8';
    assert.throws(()=>build(s),/storage dtype/);
  }
});

test('owner bands retain interleaved lengths and original shard positions',()=>{
  const {allocationGroups}=placementEngine();
  for(const shape of [[10],[10,4],[10,2,2]]){
    const s=dense(),t=s.steps[1].tensors[0],ids=[9,2,7,5];
    s.topology[0].cores=ids;
    s.steps=s.steps.slice(0,2);
    Object.assign(t,{shape,axes:shape.map((_,i)=>'axis'+i),shards:split(shape,0,ids)});
    for(const r of t.shards)r.bytes=32;
    const {records}=build(s),{groups,total}=allocationGroups(records);
    assert.deepEqual(groups.map(g=>g.members.map(m=>m.id)),[[9],[2],[7],[5]]);
    assert.equal(total,128);
    t.copies=2;
    t.shards.push(...t.shards.map((r,i)=>({...r,replica:1,group:'B',owner:ids[3-i]})));
    const p=build(s), bands=allocationGroups(p.records);
    const order=[];
    for(const g of bands.groups)for(const m of g.members){
      assert.equal(m.bytes,p.final.used.get(m.id));
      m.indices.forEach(i=>order[i]=m.id);
    }
    assert.deepEqual(order,t.shards.map(r=>r.owner));
    assert.equal(bands.total,p.final.total);
  }
});

test('owner bands separate replicas, groups and unequal shapes with equal payload',()=>{
  const s=dense(),t=s.steps[1].tensors[0];
  s.steps=s.steps.slice(0,2);
  s.topology[0].cores=[0,1,2,3];
  t.copies=2;
  t.shards=[0,1,2,3].map(owner=>({owner,replica:owner>>1,group:owner===1?'B':'A',
    slice:[[5*(owner%2),5*(owner%2+1)],[0,4]]}));
  const bands=()=>placementEngine().allocationGroups(build(s).records).groups;
  assert.deepEqual(bands().map(g=>g.members.length),[1,1,2]);
  t.shards[3].physical=[4,5];
  assert.equal(bands().length,4);
});

test('the aligned weight tail excludes padding charged to a workspace at the boundary',()=>{
  const s=dense();
  s.capacity=17;
  s.reserve=0;
  s.alignment=1;
  s.weightRegion={start:0,end:16,alignment:1};
  const block=(id,alignment)=>({id,source:'Fixture',shape:[1],axes:['N'],dtype:'U8',
    shards:[{owner:0,slice:[[0,1]],alignment}]});
  s.steps=[s.steps[1],s.steps[4]];
  s.steps[0].tensors=[block('W',1)];
  s.steps[1].tensors=[block('Workspace',16)];
  const {space}=placementEngine();
  const p=build(s);
  assert.equal(p.records[1].gap,15);
  assert.equal(space(p,0,0).append,0);
  const {free,largest,append}=space(p,1,0);
  assert.deepEqual([free,largest,append],[0,[0,0],0]);
  s.addresses='deployment';
  s.layoutSource='Fixed workspace';
  s.steps[0].tensors[0].shards[0].offset=0;
  s.steps[1].tensors[0].shards[0].offset=16;
  const fixed=space(build(s),1,0);
  assert.deepEqual([fixed.free,fixed.largest,fixed.append],[15,[1,16],15]);
});

test('scale shards inherit source group even when rank and owner coincide',()=>{
  const t={id:'W',axes:['N','K'],shape:[2,4],dtype:'FP4',source:'Fixture',
    shards:[0,1].map(i=>({owner:0,rank:0,replica:0,group:'g'+i,slice:[[i,i+1],[0,4]]}))};
  const result=scales(t,1,4);
  assert.deepEqual(result.shards,t.shards.map(s=>({...s,slice:[s.slice[0],[0,1]]})));
});

test('unmapped step IDs ignore inherited properties but accept explicit permutations',()=>{
  for(const id of ['constructor','toString','__proto__']){
    const s=moe();
    s.steps[1].id=id;
    const {trials:[trial]}=analyze(s);
    assert.equal(trial.result.peak,16);
    s.candidates[0].maps={[id]:[5,2,9,7]};
    const moved=build(s,s.candidates[0]);
    assert.deepEqual(moved.pages[1].rows.map(r=>r.owner),[7,5,7,5]);
  }
});
