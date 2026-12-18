import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {mountPlacement} from '../assets/view.mjs';
import {placementEngine} from '../assets/ledger.mjs';
import {report} from '../scripts/report.mjs';
import {dense,moe,sparse,packed} from '../scripts/examples.mjs';

test('offline navigation, two linked maps, reuse, overflow and narrow layout',async t=>{
  const {chromium}=await import(process.argv[2] ? pathToFileURL(process.argv[2]) : 'playwright');
  const dir=await mkdtemp(join(tmpdir(),'placement-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const browser=await chromium.launch({executablePath:process.argv[3]});
  t.after(()=>browser.close());
  const tab=await browser.newPage({offline:true});
  const errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.setDefaultTimeout(3000);
  async function load(spec,hash) {
    const file=join(dir,'report.html');
    await writeFile(file,report(spec));
    await tab.goto('about:blank');
    await tab.goto(pathToFileURL(file).href+hash);
    await tab.waitForSelector('h2');
  }
  async function step(hash, index) {
    await tab.waitForURL('**#placement/'+hash);
    await tab.waitForFunction(value=>document.querySelector('[data-field=step]').value===value,String(index));
  }
  await load(dense(),'');
  await tab.click('[data-go="1"]');
  await step('embed/0',1);
  await tab.goBack();
  assert.equal(new URL(tab.url()).hash,'');
  await tab.waitForFunction(()=>document.querySelector('[data-field=step]').value==='0');
  assert.match(await tab.innerText('h2'),/Initial layout/);
  await tab.goForward();
  await step('embed/0',1);

  const grouped=dense();
  grouped.alignment=1;
  const w={id:'W',axes:['N','K'],shape:[2,4],source:'Fixture',dtype:'FP4',
    shards:[0,1].map(i=>({owner:0,rank:0,group:'g'+i,slice:[[i,i+1],[0,4]]}))};
  grouped.steps=grouped.steps.slice(0,2);
  grouped.steps[1].tensors=[w,placementEngine().scales(w,1,4)];
  await load(grouped,'#placement/embed/0');
  const card=tab.locator('[data-map=weights] [data-core="0"]');
  assert.match(await card.innerText(),/W\.scale\[0:1, :\].*W\.scale\[1:2, :\]/s);
  assert.match(await card.getAttribute('title'),/W\.scale\[0:1, :\] g0 r0.*W\.scale\[1:2, :\] g1 r0/);
  assert.equal(await tab.locator('[data-detail] tbody tr').count(),4);

  const fail=dense();
  Object.assign(fail,{capacity:12,reserve:0,alignment:1,
    remedy:{owner:0,action:'Move two rows',savedBytes:2,basis:'2 rows at 1 B',cost:'Remote reads'}});
  fail.steps=[fail.steps[0],fail.steps[1],fail.steps.at(-1)];
  fail.steps[1].tensors=[{id:'embedding',source:'Fixture',shape:[14],axes:['N'],dtype:'U8',
    shards:placementEngine().split([14],0,Array(14).fill(0))}];
  await load(fail,'#placement/capacity/1');
  await tab.click('[data-map=sram] [data-core="2"]');
  const firstFailure=tab.locator('.summary a').first();
  assert.match(await firstFailure.innerText(),/embedding\/12.*\[0xc, 0xd\)/);
  await firstFailure.click();
  await step('embed/0/overflow',1);
  const badRow=tab.locator('[data-detail] tr[data-overflow]');
  assert.equal(await tab.innerText('[data-page-count]'),'13–14 / 14 segments');
  assert.match(await badRow.innerText(),/embedding\/12.*\[12:13\].*\[0xc, 0xd\)/s);
  await tab.reload();
  await badRow.waitFor();
  await tab.click('[data-prev-page]');
  assert.equal(await badRow.count(),0);
  await tab.click('[data-next-page]');
  await badRow.waitFor();
  await tab.goBack();
  await step('capacity/2',2);
  await tab.goForward();
  await badRow.waitFor();

  const capacity={...fail.steps.at(-1),tensors:fail.steps[1].tensors};
  await load({...fail,steps:[fail.steps[0],capacity]},'#placement/capacity/0');
  await firstFailure.click();
  await badRow.waitFor();
  await tab.click('[data-prev-page]');
  assert.equal(await badRow.count(),0);
  await firstFailure.click();
  assert.equal(await tab.innerText('[data-page-count]'),'13–14 / 14 segments');
  assert.match(await badRow.innerText(),/embedding\/12/);
  await tab.goBack();
  await step('capacity/0',1);

  fail.addresses='deployment';
  fail.layoutSource='Reverse offsets';
  fail.steps[1].tensors[0].shards.forEach((r,i)=>{r.offset=13-i});
  await load(fail,'#placement/capacity/1');
  await firstFailure.click();
  await step('embed/0/overflow',1);
  assert.equal(await tab.innerText('[data-page-count]'),'13–14 / 14 segments');
  assert.match(await badRow.innerText(),/embedding\/0.*\[0:1\].*\[0xd, 0xe\)/s);

  await load(dense(),'#placement/embed/2');
  assert.equal(await tab.locator('[data-core="2"][aria-pressed=true]').count(),2);
  await tab.locator('[data-core="1"]').first().click();
  assert.equal(await tab.locator('[data-core="1"][aria-pressed=true]').count(),2);
  await tab.click('[data-go="2"]');
  await step('proj/1',2);
  assert.equal(await tab.locator('[data-field=scope],input[type=search]').count(),0);
  assert.equal(await tab.locator('[data-go]').count(),2);
  assert.deepEqual(await tab.locator('[data-scope]').allTextContents(),
    ['New · 1 segment','Previous · 1 segment','All · 2 segments']);
  await tab.click('[data-scope=prior]');
  assert.equal(await tab.locator('[data-detail] thead th').count(),5);
  assert.match(await tab.innerText('[data-detail]'),/embedding/);
  await tab.goBack();
  await step('embed/1',1);
  await tab.selectOption('[data-field=group]','3');
  await step('head/1',3);
  await tab.getByText('embedding · Reuse +0 B').click();
  await step('embed/1',1);
  assert.equal(await tab.locator('.stats,[data-mode],[data-field=core]').count(),0);
  assert.match(await tab.innerText('tfoot'),/80 B/);
  assert.equal(await tab.locator('thead').first().locator('th').count(),7);
  assert.match(await tab.innerText('[data-map=weights] [data-core="2"]'),/embedding\[0:3, :\]/);
  assert.match(await tab.innerText('[data-map=sram] [data-core="1"]'),/32 B.*\+32 B/s);
  assert.match(await tab.innerText('[data-budget]'),/80 B.*32 B.*Core 1/s);
  await tab.click('[data-hot]');
  assert.match(await tab.innerText('[data-current]'),/Core 1/);

  await tab.locator('[data-core="2"]').first().press('Enter');
  assert.equal(await tab.locator('[data-core="2"][aria-pressed=true]').count(),2);
  await tab.setViewportSize({width:375,height:800});
  await load({...moe(),lang:'zh'},'#placement/capacity/7');
  assert.match(await tab.innerText('.summary'),/Move shared projection/);
  assert.equal(await tab.locator('.grid .over').count(),2);
  await tab.click('[data-hot]');
  await tab.locator('.summary a').first().click();
  await step('shared/2/overflow',2);
  assert.equal(await tab.locator('[data-core="2"][aria-pressed=true]').count(),2);
  assert.equal(await tab.evaluate(()=>document.documentElement.scrollWidth),375);
  assert.match(await tab.innerText('[data-budget].warning'),/2 核超限，单核最大缺口 4 B/);
  assert.match(await tab.innerText('[data-current]'),/Core 2 · 本核地址明细/);
  assert.match(await tab.innerText('tfoot'),/32 B/);
  await tab.locator('[data-map=sram] [data-core="9"]').click();
  assert.match(await tab.innerText('[data-current]'),/Core 9/);
  assert.equal(await tab.locator('[data-core="9"][aria-pressed=true]').count(),2);
  await tab.reload();
  await tab.waitForSelector('[data-current]');
  assert.match(await tab.innerText('[data-current]'),/Core 9/);
  const imported=dense();
  imported.addresses='deployment';
  imported.layoutSource='Fixture export';
  imported.steps=imported.steps.slice(0,2);
  for (const shard of imported.steps[1].tensors[0].shards) shard.offset=64;
  await load(imported,'#placement/embed/1');
  assert.match(await tab.innerText('[data-budget]'),/Card total 80 B.*Highest end 96 B/s);
  assert.match(await tab.innerText('[data-map=sram] [data-core="1"]'),/32 B.*\+32 B/s);
  assert.match(await tab.innerText('[data-equation]'),/Fixture export.*Tail space 16 B/s);
  assert.match(await tab.innerText('tfoot'),/Added allocations.*80 B/s);
  imported.steps.push(dense().steps[2]);
  imported.weightRegion={start:0,end:104,alignment:16};
  for(const r of imported.steps[2].tensors[0].shards)r.offset=8;
  await load(imported,'#placement/proj/1');
  const bars=selector=>tab.locator(selector+' .meter i').evaluateAll(nodes=>nodes.map(n=>
    [n.className,parseFloat(n.style.left),parseFloat(n.style.width)]));
  assert.deepEqual(await bars('[data-map=sram] [aria-pressed=true]'),
    [['b0',0,25],['b1',25,12.5],['b2',87.5,12.5]]);
  assert.deepEqual(await bars('[data-physical]'),[
    ['sram-free',0,6.25],['b1',6.25,12.5],['sram-free',18.75,31.25],
    ['b0',50,25],['sram-free',75,12.5],['b2',87.5,12.5]]);
  assert.match(await tab.innerText('[data-physical]'),/64 B.*40 B.*8 B/s);
  await tab.click('[data-scope=all]');
  assert.match(await tab.innerText('[data-detail] tbody'),/L0.proj.*embedding/s);
  await tab.click('[data-map=weights] [data-core="2"]');
  assert.match(await tab.innerText('[data-physical]'),/Core 2/);
  assert.equal((await bars('[data-physical]'))[1][2],6.25);
  imported.steps[1].tensors[0].shards[0].offset=80;
  await load(imported,'#placement/proj/0');
  assert.match(await tab.innerText('[data-budget]'),/Peak occupancy 48 B \(Core 1\).*Highest end 104 B \(Core 2\)/s);
  await tab.click('[data-hot]');
  assert.match(await tab.innerText('[data-physical]'),/Core 1/);
  await load(sparse(),'#placement/capacity/0');
  const comparison=await tab.innerText('.summary table');
  assert.match(comparison,/Deployment.*120 B.*Original mapping.*80 B.*Move B.*40 B/s);
  assert.match(await tab.innerText('.summary'),/Repacking.*40 B.*Mapping.*40 B/s);
  const identity=sparse();
  identity.lang='zh';
  identity.candidates[0].maps={};
  identity.remedy={action:'Relocate',owner:0,savedBytes:40,basis:'Move B to Core 1',cost:'Transfer'};
  await load(identity,'#placement/capacity/0');
  assert.match(await tab.innerText('.summary'),/首次超限.*部署基线.*120 B.*原映射.*80 B.*重新打包降低峰值 40 B.*映射降低峰值 0 B.*未达到改善条件/s);
  await load(packed(),'#placement/route/9');
  assert.equal(await tab.innerText('[data-detail] tbody tr:first-child td:nth-child(3)'),'2×3 U8');
  assert.equal(await tab.innerText('[data-detail] tbody tr:first-child td:last-child'),'6');
  await load(dense(),'#placement/capacity/2');
  const input=tab.locator('.plot').last().locator('a').first();
  assert.equal(await input.getAttribute('href'),'#placement/embed/2');
  await tab.click('[data-core="0"]');
  assert.equal(await input.getAttribute('href'),'#placement/embed/0');
  await input.click();
  await step('embed/0',1);
  assert.equal(await tab.locator('[data-core="0"][aria-pressed=true]').count(),2);
  assert.match(await tab.innerText('[data-current]'),/Core 0/);
  await tab.goBack();
  await step('capacity/0',5);
  await tab.goForward();
  await step('embed/0',1);
  await tab.goBack();
  await step('capacity/0',5);
  await tab.locator('.plot').first().locator('a').first().click();
  await step('capacity/1',5);
  await tab.click('[data-core="2"]');
  await tab.click('[data-hot]');
  assert.match(await tab.innerText('[data-current]'),/Core 1/);
  const uneven=dense();
  uneven.steps=uneven.steps.slice(0,2);
  uneven.topology[0].cores=[9,2,7,5];
  uneven.steps[1].tensors[0].shards=placementEngine().split([10,4],0,[9,2,7,5]);
  await load(uneven,'#placement/embed/9');
  const owners=tab.locator('.allocation [data-owners]');
  assert.deepEqual(await owners.allTextContents(),['9','2','7','5']);
  for(const [i,id] of [9,2,7,5].entries()){
    const n=i%2?24:16;
    await tab.click('[data-map=weights] [data-core="'+id+'"]');
    assert.equal(await tab.innerText('[data-detail] tbody td:last-child'),String(n));
    assert.match(await tab.innerText('[data-map=sram] [aria-pressed=true]'),new RegExp(n+' B'));
    assert.equal(await tab.locator('.allocation tbody tr').nth(i).locator('td').nth(i?1:5).innerText(),n+' B');
  }
  const mixed=dense();
  mixed.steps=mixed.steps.slice(0,2);
  mixed.steps[1].tensors[0].shards=placementEngine().split([10,4],0,[2,2,0,1,1]);
  await load(mixed,'#placement/embed/2');
  assert.match(await tab.innerText('[data-map=weights] [data-core="2"]'),/embedding\[0:4, :\]/);
  assert.equal(await tab.locator('[data-detail] tbody tr').count(),2);
  assert.match(await tab.innerText('.allocation tbody tr:first-child'),/4 rows.*2 → 1.*32 B.*80 B/s);
  assert.match(await tab.innerText('.allocation tbody tr:last-child'),/2 rows.*0.*16 B/s);
  assert.equal(await tab.locator('.allocation thead th').count(),7);
  assert.equal(await tab.locator('.allocation tbody td[rowspan="2"]').count(),5);
  const palette=await tab.evaluate(()=>['[data-map=weights] .active','[data-map=sram] [aria-pressed=true]',
    '[data-physical] .meter .b1'].map(q=>getComputedStyle(document.querySelector(q)).backgroundColor));
  assert.deepEqual(palette,['rgb(251, 247, 238)','rgb(240, 248, 244)','rgb(8, 118, 94)']);
  await tab.click('.allocation summary');
  assert.match(await tab.innerText('.allocation details'),/Core 2.*Core 2.*Core 0.*Core 1.*Core 1/s);
  mixed.alignment=32;
  await load(mixed,'#placement/embed/2');
  assert.match(await tab.innerText('[data-map=weights] [data-core="2"]'),/0:2.*2:4/s);
  assert.match(await tab.innerText('[data-equation]'),/alignment padding 16 B/);
  const big=dense(), cores=Array.from({length:120},(_,i)=>i);
  big.topology=Array.from({length:4},(_,i)=>({
    name:'Reticle '+i,columns:6,cores:cores.slice(i*30,i*30+30)
  }));
  big.capacity=1024*1024;
  const shape=[8,128,32];
  big.steps[2].tensors.push({
    id:'GroupedProjection',axes:['group','row','column'],shape,dtype:'FP8',
    source:'Fixture',shards:placementEngine().split(shape,0,[90,91,92,93,24,25,54,55])
  });
  const regular=cores.filter(c=>c%3!==2);
  big.steps[2].tensors.push({
    id:'Sink',axes:['N'],shape:[80],dtype:'FP32',source:'Fixture',
    shards:placementEngine().split([80],0,regular)
  });
  big.steps[2].tensors.push({
    id:'Tail',axes:['N'],shape:[7],dtype:'U8',source:'Fixture',
    shards:placementEngine().split([7],0,[0,1,3,4,6,7,9])
  });
  await load(big,'#placement/proj/90');
  assert.match(await tab.innerText('.allocation'),/0–1 → 3–4 → 6–7 → 9/);
  assert.match(await tab.innerText('[data-map=weights] [data-core="90"]'),/GroupedProjection\[0:1, :, :\]/);
  assert.match(await tab.innerText('.allocation'),/90–93 → 24–25 → 54–55/);
  assert.match(await tab.innerText('.allocation'),/0–119, first 2 of every 3 \(80 cores\)/);
  assert.match(await tab.innerText('[data-map=sram] [data-core="90"]'),/4 KiB.*\+4 KiB/s);
  assert.match(await tab.innerText('[data-map=sram] [data-core="119"]'),/0 B.*\+0 B/s);
  for (const width of [320,375,768,850,1280]) {
    await tab.setViewportSize({width,height:850});
    assert.equal(await tab.evaluate(()=>document.documentElement.scrollWidth),width);
    assert.ok(await tab.locator('.allocation .scroll').evaluate(box=>{
      const right=box.getBoundingClientRect().right;
      return box.scrollWidth<=box.clientWidth+1 &&
        [...box.querySelectorAll('td')].every(cell=>cell.getBoundingClientRect().right<=right+1);
    }));
    for (const kind of ['weights','sram']) {
      const sizes=await tab.locator('[data-map='+kind+'] button').evaluateAll(nodes=>
        nodes.map(n=>[n.offsetWidth,n.offsetHeight,n.scrollWidth-n.clientWidth]));
      assert.equal(sizes.length,120);
      for (const [w,h,overflow] of sizes) {
        assert.ok(Math.abs(w-sizes[0][0])<=1 && Math.abs(h-sizes[0][1])<=1 && overflow<=1);
      }
    }
  }
  const many=dense();
  many.lang='zh';
  many.capacity=4096;
  many.steps[2].tensors=Array.from({length:24},(_,i)=>({
    id:'vector'+i,shape:[1],axes:['N'],dtype:'U8',source:'Fixture',
    shards:placementEngine().split([1],0,[2])
  }));
  await load(many,'#placement/proj/2');
  assert.deepEqual(await tab.locator('[data-scope]').allTextContents(),
    ['本步新增 · 24 段','此前已放 · 1 段','全部 · 25 段']);
  assert.equal(await tab.locator('[data-detail] tbody tr').count(),12);
  assert.match(await tab.innerText('[data-equation]'),/对齐填充 161 B/);
  assert.ok(await tab.isDisabled('[data-prev-page]'));
  await tab.click('[data-next-page]');
  assert.ok(await tab.isDisabled('[data-next-page]'));
  assert.match(await tab.innerText('[data-detail]'),/vector23/);
  await tab.click('[data-scope=all]');
  assert.equal(await tab.innerText('[data-page-count]'),'1–12 / 25 段');
  await tab.click('[data-next-page]');
  await tab.click('[data-next-page]');
  assert.equal(await tab.locator('[data-detail] tbody tr').count(),1);
  assert.equal(await tab.innerText('[data-page-count]'),'25–25 / 25 段');
  await tab.click('[data-prev-page]');
  assert.equal(await tab.innerText('[data-page-count]'),'13–24 / 25 段');
  await tab.click('[data-scope=prior]');
  assert.ok(await tab.isHidden('[data-pager]'));
  await tab.locator('[data-core="0"]').first().click();
  assert.equal(await tab.innerText('[data-scope][aria-pressed=true]'),'本步新增 · 0 段');
  assert.match(await tab.innerText('[data-detail]'),/新增 0 B/);
  await tab.evaluate(()=>{ document.body.innerHTML='<section id="embedded"></section>'; });
  await tab.addScriptTag({content:`{
    const root=document.getElementById('embedded');
    const dispose=(${mountPlacement})(root,${JSON.stringify(dense())},(${placementEngine})(),{
      prefix:'weights',graph(container,id,ids,back) {
        const a=document.createElement('a');
        a.href='#layer/0';
        a.textContent=id+' '+ids.join();
        a.onclick=()=>root.dataset.back=back();
        container.append(a);
        return ()=>{ root.dataset.cleaned='yes'; };
      }
    });
    root.addEventListener('unmount',dispose);
  }`});
  await tab.evaluate(()=>location.hash='weights/proj/2');
  await tab.getByText('layer-0.proj L0.proj').waitFor();
  await tab.locator('#embedded [data-core="1"]').last().click();
  await tab.evaluate(()=>history.pushState(null,'',location.pathname));
  await tab.evaluate(()=>window.dispatchEvent(new HashChangeEvent('hashchange')));
  assert.match(await tab.innerText('#embedded h2'),/Projection/);
  await tab.evaluate(()=>history.replaceState(null,'','#weights/proj/1'));
  await tab.click('#embedded [data-graph] a');
  assert.equal(await tab.getAttribute('#embedded','data-back'),'#weights/proj/1');
  await tab.goBack();
  await tab.waitForSelector('#embedded[data-cleaned=yes]');
  await tab.dispatchEvent('#embedded','unmount');
  await tab.evaluate(()=>location.hash='weights/embed/2');
  await tab.waitForURL('**#weights/embed/2');
  assert.equal(await tab.locator('#embedded h2').count(),0);
  // The host uses one stage with allocations and one computation-only stage.
  for (const graphMode of ['stages','overview']) {
    const spec=dense();
    spec.graphMode=graphMode;
    spec.graphStages=[{group:'L0',stages:[
      {id:'layer-0.proj',title:'Projection'}, {id:'reduce',title:'Reduce'}
    ]}];
    spec.steps[2].phase='proj';
    spec.steps[2].reuse=['embedding','embedding'];
    spec.steps[3].graph='head';
    spec.steps[3].phase='head';
    await tab.evaluate(()=>{ document.body.innerHTML='<section id="test-root"></section>'; });
    await tab.addScriptTag({content:`{
      const root=document.getElementById('test-root');
      const unmount=(${mountPlacement})(root,${JSON.stringify(spec)},(${placementEngine})(),{
        prefix:'demo',
        graph(el,id,ids) {
          el.dataset.stage=id;
          el.dataset.ids=ids.join();
          const dims=id==='reduce'?'2400 400':'964 1570';
          el.innerHTML='<svg viewBox="0 0 '+dims+'" width="2400" height="1570"><text y="20">Stage</text></svg>';
          return ()=>{root.dataset.off=id};
        },
        legend(el) { el.textContent='Tensor categories'; },
        overview(el) {
          el.innerHTML='<svg viewBox="0 0 200 960"><rect width="198" height="956" fill="white"/>'+
            '<rect data-phase="proj" x="5" y="80" width="190" height="180"/>'+
            '<rect data-phase="head" x="5" y="750" width="190" height="180"/></svg>';
        }
      });
      root.addEventListener('unmount',unmount);
    }`});
    await tab.evaluate(()=>location.hash='demo/proj/1');
    await tab.waitForSelector('[data-graph][data-stage="layer-0.proj"]');
    assert.equal(await tab.getAttribute('[data-graph]','data-ids'),'L0.proj,embedding');
    assert.equal(await tab.innerText('[data-legend]'),'Tensor categories');
    async function fits() {
      const ok=await tab.locator('.context svg').evaluateAll(nodes=>nodes.every(svg=>{
        const rect=svg.getBoundingClientRect(), parent=svg.parentElement;
        return rect.height>0 && rect.height<=innerHeight && rect.width<=parent.clientWidth+1 &&
          parent.scrollHeight<=parent.clientHeight+1 && parent.scrollWidth<=parent.clientWidth+1;
      }));
      assert.ok(ok);
    }
    for (const width of [1280,375]) {
      await tab.setViewportSize({width,height:740});
      await fits();
      for(const area of graphMode==='overview'?['graph','locator']:['graph']){
        const target=tab.locator('[data-'+area+']');
        await target.locator('[data-zoom]').click();
        assert.equal(await target.locator('dialog[open] svg').count(),1);
        await tab.keyboard.press('Escape');
        await target.locator(':scope > svg').waitFor();
        assert.equal(await target.locator('svg').count(),1);
        assert.match(tab.url(),/#demo\/proj\/1$/);
      }
      if (graphMode==='overview') {
        assert.equal(await tab.locator('[data-preview]').count(),0);
        assert.equal(await tab.locator('[data-phase=proj][aria-current=step]').count(),1);
        assert.equal(await tab.locator('.context svg').count(),2);
      } else {
        await tab.click('[data-preview=reduce]');
        await fits();
        assert.match(tab.url(),/#demo\/proj\/1$/);
        assert.equal(await tab.getAttribute('[data-graph]','data-stage'),'reduce');
        assert.equal(await tab.getAttribute('[data-graph]','data-ids'),'');
        assert.equal(await tab.getAttribute('#test-root','data-off'),'layer-0.proj');
        assert.match(await tab.innerText('[data-current]'),/Core 1/);
        await tab.click('[data-preview="layer-0.proj"]');
        assert.equal(await tab.getAttribute('[data-graph]','data-ids'),'L0.proj,embedding');
      }
    }
    await tab.click('[data-go="3"]');
    await tab.waitForSelector('[data-graph][data-stage=head]');
    assert.equal(await tab.getAttribute('[data-graph]','data-ids'),'embedding');
    assert.match(await tab.innerText('[data-budget]'),/Added 0 B/);
    if (graphMode==='overview') {
      await tab.waitForSelector('[data-phase=head][aria-current=step]');
      assert.equal(await tab.locator('[data-phase][aria-current]').count(),1);
    }
    await tab.dispatchEvent('#test-root','unmount');
    await tab.evaluate(()=>location.hash='other');
  }
  await tab.evaluate(()=>location.hash='fault/proj/1');
  await tab.addScriptTag({content:`{
    const root=document.getElementById('test-root');
    const mount=(${mountPlacement}), engine=(${placementEngine})();
    const spec=${JSON.stringify(dense())};
    const faults=[];
    for(const phase of ['render','cleanup']){
      try {
        const off=mount(root,spec,engine,{prefix:'fault',graph(){
          if(phase==='render')throw Error(phase);
          return ()=>{throw Error(phase)};
        }});
        off();
      }catch(e){faults.push(e.message)}
    }
    root.dataset.faults=faults.join();
    root.innerHTML='<button data-core="0">Probe</button>';
  }`});
  assert.equal(await tab.getAttribute('#test-root','data-faults'),'render,cleanup');
  await tab.click('#test-root button');
  assert.match(tab.url(),/#fault\/proj\/1$/);
  await tab.evaluate(()=>location.hash='fault/embed/0');
  await tab.waitForURL('**#fault/embed/0');
  assert.equal(await tab.locator('#test-root h2').count(),0);
  assert.deepEqual(errors,[]);
});
