// The host owns chapter visibility and the computation graph renderer.
export function mountPlacement(root, spec, engine, options = {}) {
  const prefix = options.prefix ?? 'placement';
  if (!/^[a-zA-Z0-9_.-]+$/.test(prefix)) throw new Error("Invalid route prefix");
  const {plan, packing, packingGain, trials} = engine.analyze(spec);
  const {owners, pages, limit, final} = plan;
  const tr = (en, zh) => options.labels?.[en] ?? (spec.lang === 'zh' ? zh : en);
  const esc = v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const size = n => n.toLocaleString('en-US') + ' B';
  const hex = n => '0x' + n.toString(16);
  const amount = n => {
    const unit = Math.min(3,Math.floor(Math.log2(Math.max(1,n))/10));
    return (n/1024**unit).toLocaleString('en-US',{maximumFractionDigits:2}) +
      ' ' + ['B','KiB','MiB','GiB'][unit];
  };
  const cut = r => '[' + r.shard.slice.map(([a,b],i) =>
    r.tensor.shape.length>1 && a===0 && b===r.tensor.shape[i] ? ':' : a+':'+b
  ).join(', ') + ']';
  const $ = q => root.querySelector(q);
  const table = (headers, rows, footer='') => `<div class="scroll"><table><thead><tr>${headers.map(h =>
    '<th>' + esc(h) + '</th>').join('')}</tr></thead><tbody>${rows.map(cells =>
    '<tr>' + cells.map((v,i) => '<td data-heading="' + esc(headers[i]) + '">' + esc(v) + '</td>').join('') + '</tr>').join('')}</tbody>${footer}</table></div>`;
  const select = (name, label, pairs, selected) => `<label>${label}
    <select data-field="${name}">${pairs.map(([value,text]) =>
    `<option value="${esc(value)}" ${value === selected ? 'selected' : ''}>${esc(text)}</option>`).join('')}</select></label>`;
  let index = 0, owner = owners[0], dispose;
  const path = (i, c = owner) => '#' + prefix + '/' + pages[i].step.id + '/' + c;
  const jump = (i, title, c, suffix='') =>
    `<a href="${path(i,c)+suffix}" data-jump="${i}" data-target="${c ?? ''}">${esc(title)}</a>`;
  const excess = n => n > limit ? tr('Over by ', '超限 ') + size(n - limit) :
    tr('Tail space ', '尾部余量 ') + size(limit - n);
  // Compress adjacent physical IDs without reordering the shard sequence.
  function ownerList(ids) {
    const ranges = [];
    for (const c of ids) {
      const last = ranges.at(-1);
      if (last && last[1]+1===c) last[1]=c;
      else ranges.push([c,c]);
    }
    // Only describe a repeating prefix when every run and physical group matches.
    if (ranges.length>=3) {
      const [start,last] = ranges[0], take = last-start+1, stride = ranges[1][0]-start;
      const span = ranges.length*stride, end = start+span-1;
      if (stride>take && span<=owners.length &&
          ranges.every(([a,b],i)=>a===start+i*stride && b-a+1===take) &&
          owners.filter(c=>c>=start && c<=end).length===span) {
        const count=ranges.length*take;
        return start+'–'+end+tr(', first '+take+' of every '+stride+' ('+count+' cores)',
          '，每 '+stride+' 核取前 '+take+' 核（共 '+count+' 核）');
      }
    }
    return ranges.map(([a,b])=>a===b?a:a+'–'+b).join(' → ');
  }
  // Display adjacent logical rows together without changing allocation identities.
  function compact(rows) {
    const out=[];
    for(const r of [...rows].sort((a,b)=>a.start-b.start)){
      const p=out.at(-1), [y,x]=r.shard.slice, prev=p?.shard.slice;
      if(p && p.tensor===r.tensor && p.owner===r.owner && p.end===r.start &&
         (p.shard.replica??0)===(r.shard.replica??0) && p.shard.group===r.shard.group &&
         r.shard.slice.length===2 && prev[0][1]===y[0] && prev[1][0]===x[0] && prev[1][1]===x[1]){
        out[out.length-1]={...p,end:r.end,shard:{...p.shard,slice:[[prev[0][0],y[1]],x]}};
      }else out.push(r);
    }
    return out;
  }
  function geometry(parts) {
    return compact(parts).map(({tensor,shard})=>{
      const [[a,b],x]=shard.slice;
      if(tensor.shape.length!==2)return shard.slice.map(([l,h])=>h-l).join('×')+tr(' per core',' /核');
      const [l,h]=x;
      const cols=l===0 && h===tensor.shape[1]?tr('All columns','全列'):tr('Columns ','列 ')+l+':'+h;
      return cols+' · '+(b-a)+tr(' rows/core',' 行/核');
    }).join(' + ');
  }
  function ranks(parts) {
    const lines=parts.map((r,i)=>{
      const s=r.shard;
      return [i,'Rank '+(s.rank??'—'),'Core '+r.owner,cut(r),size(r.bytes),
        tr('Replica ','副本 ')+(s.replica??0),s.group].filter(v=>v!=null).map(esc).join(' · ');
    });
    return '<details><summary>'+tr('Shard order','分片顺序')+'</summary>'+lines.join('<br>')+'</details>';
  }
  function weights(page) {
    const headers = [tr('Weight','权重'),tr('Format','格式'),tr('Logical shape','逻辑形状'),
      tr('Partition or replication','分片或复制方式'),tr('Owners','持有核'),
      tr('Per core','每核占用'),tr('Total','合计')];
    const rows = page.step.tensors.map(t => {
      const parts=page.rows.filter(r=>r.tensor===t);
      const {groups,total,repeated}=engine.allocationGroups(parts);
      const cell=(i,value,span=1,title='')=>'<td data-heading="'+esc(headers[i])+'" rowspan="'+span+
        '" title="'+esc(title)+'">'+esc(value)+(i===3?ranks(parts):'')+'</td>';
      const fields=[t.id,t.dtype,t.axes.join('×')+' ['+t.shape.join(', ')+']',t.rule ?? t.encoding ?? '—'];
      return '<tbody>'+groups.map(({members,bytes},i)=>{
        const order=repeated?'<br>'+tr('Shard #','分片序号 ')+members.map(m=>m.indices.join(',')).join(' → '):'';
        return (i?'<tr class="owner-band">':'<tr>'+fields.map((v,j)=>cell(j,v,groups.length)).join(''))+
          '<td data-heading="'+esc(headers[4])+'">'+esc(geometry(members[0].parts))+
          '<br><span data-owners>'+esc(ownerList(members.map(m=>m.id)))+'</span>'+order+'</td>'+
          cell(5,amount(bytes),1,size(bytes))+(i?'':cell(6,amount(total),groups.length,size(total)))+'</tr>';
      }).join('')+'</tbody>';
    }).join('');
    const label = plan.measured ? tr('Added allocations','本步新增分配') :
      tr('Added including alignment','本步新增 · 含对齐');
    return '<div class="allocation"><div class="scroll"><table><thead><tr>'+
      headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead>'+rows+
      '<tfoot><tr><th scope="row" colspan="6">'+esc(label)+'</th><th title="'+size(page.added)+'">'+
      amount(page.added)+'</th></tr></tfoot></table></div></div>';
  }
  function budget(page) {
    const ties = page.fullest.length;
    const hottest = ties===owners.length && ties>1 ? tr('all cores tied','所有核并列') :
      'Core '+page.fullest[0]+(ties>1?tr(' among ',' 等 ')+ties+tr(' tied cores',' 核并列'):'');
    const over = page.over.length;
    return `<p data-budget class="${over?'warning':''}">
      ${tr('Per core','每核')} ${amount(spec.capacity)} (${tr('reserved','预留')} ${amount(spec.reserve)}) ·
      ${tr('Card total','全卡已计入')} ${amount(page.total)} · ${tr('Added','本步新增')} ${amount(page.added)} ·
      ${tr('Peak occupancy','最高占用')} ${amount(page.occupied)} (${hottest}) ·
      ${plan.measured?tr('Highest end ','最高地址终点 ')+amount(page.peak)+' (Core '+page.hot[0]+') · ':''}
      <strong>${over?over+tr(' over budget, maximum deficit ',' 核超限，单核最大缺口 '):
        tr('Minimum tail space ','最小尾部余量 ')}${amount(Math.abs(limit-page.peak))}</strong></p>`;
  }
  function band(cls,start,end,label=''){
    if(end<=start)return '';
    const title=label?' title="'+esc(label+' · ['+hex(start)+', '+hex(end)+') · '+size(end-start))+'"':'';
    return '<i class="'+cls+'" style="left:'+100*start/spec.capacity+'%;width:'+100*(end-start)/spec.capacity+'%"'+title+'></i>';
  }
  const kinds = {
    prior:['b0',tr('Previous','此前已放')], new:['b1',tr('New','本步新增')],
    free:['sram-free',tr('Unoccupied at this step','本步尚未占用')], reserved:['b2',tr('Reserved','平台预留')]
  };
  function key(title){
    return '<div class="sram-key"><b>'+esc(title)+'</b>'+Object.values(kinds).map(([cls,label])=>
      '<span><i class="'+cls+'"></i>'+esc(label)+'</span>').join('')+'</div>';
  }
  function physical(page,{bands,free,largest,append}){
    const bars=bands.map(({kind,start,end})=>band(kinds[kind][0],start,end,kinds[kind][1])).join('')+
      band('b2',limit,spec.capacity,kinds.reserved[1]);
    const title='Core '+owner+' · '+(plan.measured?tr('Deployment offsets','部署偏移'):tr('Trial offsets','规划偏移'));
    const [a,b]=largest;
    const axis=[0,.5,1].map(p=>'<span>'+amount(Math.floor(spec.capacity*p))+'</span>').join('');
    const high=page.high.get(owner);
    return key(title)+'<div class="meter" role="img" aria-label="'+esc(title)+'">'+bars+'</div>'+
      '<div class="address-axis">'+axis+'</div>'+
      tr('Highest end ','最高地址终点 ')+hex(high)+' · '+tr('Free within budget ','预算内总空闲 ')+size(free)+
      ' · '+tr('Largest gap ','最大连续空档 ')+size(b-a)+(b>a?' ['+hex(a)+', '+hex(b)+')':'')+
      (append==null?'':' · '+tr('Aligned weight tail after all steps ','整网放完后权重区对齐尾部余量 ')+size(append))+
      (high>limit?'<p class="warning">'+excess(high)+tr(' · Chart clipped at budget',' · 图中超限部分已截断')+'</p>':'')+
      '<br><small>'+tr('Later steps may use these gaps. Hover for ranges.','后续步骤可能占用这些空档。悬停查看地址范围。')+'</small>';
  }
  function map(page, cumulative) {
    const byCore = new Map(owners.map(c => [c, []]));
    for (const r of page.rows) byCore.get(r.owner).push(r);
    function card(c) {
      const now = page.delta.get(c), used = page.used.get(c), high = page.high.get(c);
      const rows = byCore.get(c);
      const slices = compact(rows).map(r=>r.tensor.id+cut(r));
      const info = rows.map(r=>[r.tensor.id+cut(r),r.shard.group,
        r.shard.rank==null?'':'r'+r.shard.rank].filter(x=>x!=null && x!=='').join(' '));
      const title = ['Core '+c,tr('Used ','累计 ')+size(used),tr('Added ','本步新增 ')+size(now),
        excess(high),...info].join(' · ');
      const before = Math.min(used-now,limit);
      const bars = cumulative ? band('b0',0,before)+band('b1',before,Math.min(used,limit))+
        band('b2',limit,spec.capacity) : '';
      return `<button data-core="${c}" title="${esc(title)}" aria-label="${esc(title)}"
        aria-pressed="${c===owner}" class="${cumulative && high>limit?'over':now?'active':''}">
        <b>Core ${c}</b>${cumulative?`<span>${amount(used)}</span><span class="meter">${bars}</span>
        <small>+${amount(now)}</small>`:slices.length?slices.map(x=>'<span>'+esc(x)+'</span>').join(''):
          tr('No new weights','无新增权重')}</button>`;
    }
    const columns = Math.max(...spec.topology.map(t=>t.columns));
    const count = Math.max(...spec.topology.map(t=>Math.ceil(t.cores.length/t.columns)));
    return `<div class="tiles" data-map="${cumulative?'sram':'weights'}"
      style="--columns:${columns};--rows:${count}">${spec.topology.map(t =>
      `<section><b>${esc(t.name)}</b><div class="grid" style="--width:${t.columns}">
        ${t.cores.map(card).join('')}</div></section>`).join('')}</div>`;
  }
  function detail() {
    const page = pages[index];
    const layout=engine.space(plan,index,owner), all=layout.rows;
    $('[data-physical]').innerHTML=physical(page,layout);
    const segments = {new:[],prior:[],all};
    for (const r of all) segments[r.index===index?'new':'prior'].push(r);
    let scope = page.rows.length?'new':'all', start = 0;
    const perPage = 12;
    const target=location.hash===path(index)+'/overflow' ? segments.new.indexOf(plan.first) : -1;
    if(target>=0)start=Math.floor(target/perPage)*perPage;
    const gaps = segments.new.reduce((n,r)=>n+r.gap,0);
    $('[data-current]').textContent = 'Core ' + owner + ' · ' + tr('Core address details','本核地址明细');
    $('[data-equation]').textContent = addressMode() + ' · ' +
      size(page.used.get(owner)-page.delta.get(owner)) + ' + ' + size(page.delta.get(owner)) +
      ' = ' + size(page.used.get(owner)) + ' · ' + excess(page.high.get(owner)) +
      (gaps ? tr(' · Added alignment padding ',' · 本步对齐填充 ')+size(gaps) : '');
    const labels = {new:tr('New','本步新增'),prior:tr('Previous','此前已放'),all:tr('All','全部')};
    const tabs = $('[data-scopes]');
    tabs.innerHTML = Object.entries(labels).map(([key,label])=>{
      const count = segments[key].length;
      return `<button data-scope="${key}">${label} · ${count}${tr(count===1?' segment':' segments',' 段')}</button>`;
    }).join('');
    const buttons = tabs.querySelectorAll('button');
    const headers = [tr('Contents','本核内容'),tr('Logical slice','逻辑切片'),
      tr('Physical shape and format','物理形状与格式'),
      (plan.measured?tr('Deployment offset','部署偏移'):tr('Planned address','本核规划地址'))+
        tr(' [start, end)',' [起点, 终点)'),tr('Bytes','字节数')];
    function update() {
      for (const b of buttons) b.setAttribute('aria-pressed',String(b.dataset.scope===scope));
      const rows = segments[scope], end = Math.min(start+perPage,rows.length);
      const visible = rows.slice(start,end);
      const empty = scope==='new'?tr('This core adds 0 B.','本核在这一步新增 0 B。'):
        tr('No allocations in this range.','该范围暂无已计入的区间。');
      $('[data-detail]').innerHTML = visible.length ? table(headers,visible.map(r=>{
        const step = pages[r.index].step;
        const name=r===plan.first ? r.tensor.id+' · '+r.allocation : r.tensor.id;
        return [name+'\n'+step.group+' · '+step.title,cut(r),
          [r.physical.join('×'),r.shard.storageDtype ?? r.tensor.dtype,r.tensor.encoding].filter(Boolean).join(' '),
          '['+hex(r.start)+', '+hex(r.end)+')',r.bytes.toLocaleString('en-US')];
      })) : '<p>'+empty+'</p>';
      const failure=visible.indexOf(plan.first);
      if(failure>=0)$('[data-detail] tbody').rows[failure].setAttribute('data-overflow','');
      $('[data-pager]').hidden = rows.length<=perPage;
      $('[data-prev-page]').disabled = start===0;
      $('[data-next-page]').disabled = end===rows.length;
      $('[data-page-count]').textContent = rows.length ?
        (start+1)+'–'+end+' / '+rows.length+tr(' segments',' 段') : '';
      $('[data-evidence]').innerHTML = visible.length ?
        `<details><summary>${tr('Allocation evidence for this page','本页分配依据')}</summary>
        ${table([tr('Tensor','权重'),tr('Allocation','分配'),tr('Payload','数据量'),
          tr('Alignment gap','对齐间隙'),tr('Evidence','依据')],visible.map(r=>[
          r.tensor.id,r.allocation,size(r.payload),plan.measured?'—':size(r.gap),r.tensor.source]))}</details>` : '';
    }
    for (const b of buttons) b.onclick=()=>{
      if (scope===b.dataset.scope) return;
      scope=b.dataset.scope;
      start=0;
      update();
    };
    $('[data-prev-page]').onclick=()=>{ start-=perPage; update(); };
    $('[data-next-page]').onclick=()=>{ start+=perPage; update(); };
    update();
    if(target>=0)$('[data-detail] [data-overflow]').scrollIntoView({block:'center'});
  }
  function summary() {
    const first = plan.first;
    const rank = owners.slice().sort((a,b) => final.high.get(b)-final.high.get(a));
    const metrics = p => [size(p.total),size(p.peak),p.over.length,excess(p.peak)];
    const labels = [tr('Total','合计'),tr('Peak end','最高终点'),tr('Over budget','超限核数'),tr('Margin','余量')];
    const amounts = new Map();
    for (const r of plan.records) {
      const key = r.tensor.category ?? pages[r.index].step.title;
      const pair = amounts.get(key) ?? [0,0];
      pair[0] += r.added;
      if (r.owner === rank[0]) pair[1] += r.added;
      amounts.set(key,pair);
    }
    const chart = (items, target, value, text, follow=false) => {
      const top = Math.max(limit,final.peak);
      return `<div class="plot" style="--limit:${100*limit/top}%">${items.map(item => {
        const n=value(item), label=esc(text(item)+' · '+size(n));
        return `<a href="${target(item)}" ${follow?`data-jump="${item.index}"`:''} aria-label="${label}" title="${label}"
          style="height:${Math.max(1,100*n/top)}%" class="${n>limit?'over':''}"></a>`;
      }).join('')}</div>`;
    };
    const endPages = [...plan.groups.values()].map(indices => pages[indices.at(-1)]);
    return `<section class="summary"><h3>${tr('Capacity and bottlenecks','容量与瓶颈分析')}</h3>
      <p>${tr('Logical storage','逻辑数据')} ${size(plan.logical)} ·
      ${tr('Card budget','全卡预算')} ${size(limit*owners.length)} ·
      ${tr('Per core','每核')} ${size(spec.capacity)} − ${size(spec.reserve)} = ${size(limit)}</p>
      <p>${first ? tr('First overflow','首次超限')+' · '+jump(first.index,
        pages[first.index].step.group+' / '+first.tensor.id+' · Core '+first.owner+
        ' · '+first.allocation+' ['+hex(first.start)+', '+hex(first.end)+')',first.owner,'/overflow')
        : tr('Recorded objects fit','已登记对象未超限')} · ${esc(spec.coverage)}</p>
      ${table([tr('Mapping','映射'),...labels,tr('Trade-off','代价与限制')],[
        [plan.measured?tr('Deployment','部署基线'):tr('Baseline','原方案'),...metrics(final),addressMode()],
        ...(plan.measured?[[tr('Original mapping · trial','原映射 · 试排'),...metrics(packing),
          tr('Repacking peak reduction ','重新打包降低峰值 ')+size(packingGain)]]:[]),
        ...trials.map(({candidate,result,gain,improved})=>[candidate.name+tr(' · trial',' · 试排'),...metrics(result),
          tr('Mapping peak reduction ','映射降低峰值 ')+size(gain)+' · '+
          (improved?tr('Improved','有效改善'):tr('No qualifying improvement','未达到改善条件'))+' · '+candidate.cost])
      ])}
      ${plan.measured||trials.length?'<p>'+tr(
        'Trial packing uses per-Core alignment from zero. Repacking alone earns no mapping credit. Verify relocations, fixed offsets and transfer costs before deployment.',
        '试排从各核零地址按对齐要求分配。单纯重新打包不计入映射收益。部署前需验证地址迁移、固定区域约束及传输代价。')+'</p>':''}
      ${spec.remedy?`<p>${esc(spec.remedy.action)} · Core ${esc(spec.remedy.owner)} − ${size(spec.remedy.savedBytes)}
      · ${esc(spec.remedy.basis)} · ${esc(spec.remedy.cost)}</p>`:''}
      <h4>${tr('Cores by highest address','各核最高终点排序')}</h4>
      ${chart(rank,c=>path(index,c),c=>final.high.get(c),c=>'Core '+c)}
      ${plan.measured || plan.region ? table(['Core',tr('Occupied','占用'),tr('Highest end','最高终点'),
        tr('Free within budget','预算内总空闲'),tr('Largest gap','最大连续空档'),
        ...(plan.region?[tr('Aligned weight tail','权重区对齐尾部余量')]:[])],rank.map(c=>{
          const {free,largest,append}=engine.space(plan,final.index,c);
          return [c,size(final.used.get(c)),hex(final.high.get(c)),size(free),size(largest[1]-largest[0]),
            ...(append==null?[]:[size(append)])];
        })):''}
      <h4>${tr('Cumulative peak by layer','逐层累计最高终点')}</h4>
      ${chart(endPages,p=>path(p.index),p=>p.peak,p=>p.step.group,true)}
      ${table([tr('Category','类别'),tr('Card','全卡'),'Core '+rank[0]],
        [...amounts].map(([name,[a,b]])=>[name,size(a),size(b)]))}
      </section>`;
  }
  const addressMode = () => plan.measured ? tr('Deployment offsets','部署偏移')+' · '+spec.layoutSource :
    tr('Trial offsets','规划偏移');
  // The host supplies model-specific geometry and stable stage IDs.
  function magnify(host,label){
    const svg=host.querySelector(':scope > svg');
    if(!svg)return;
    const button=document.createElement('button');
    button.type='button';
    button.dataset.zoom='';
    button.textContent=label;
    host.append(button);
    button.onclick=()=>{
      const dialog=document.createElement('dialog'), close=document.createElement('button');
      dialog.setAttribute('aria-label',label);
      close.type='button';
      close.textContent=tr('Close','关闭');
      close.onclick=()=>dialog.close();
      svg.replaceWith(dialog);
      dialog.append(close,svg);
      dialog.onclose=()=>{dialog.replaceWith(svg);button.focus()};
      dialog.showModal();
    };
  }
  function graphContext(step, group) {
    const context = $('[data-context]');
    const left = context.querySelector('[data-locator]');
    const right = context.querySelector('[data-graph]');
    const caption = context.querySelector('[data-caption]');
    const overview = spec.graphMode==='overview';
    let clearStage, clearOverview;
    dispose = () => { try { clearStage?.(); } finally { clearOverview?.(); } };
    function show(id,title) {
      clearStage?.();
      clearStage = undefined;
      right.replaceChildren();
      const current = id===step.graph;
      caption.textContent = current ? title : title+tr(' · Placement remains on ',' · 下方仍显示 ')+step.title;
      const ids = current ? [...new Set([...(step.tensors??[]),...pages[index].reuse].map(t=>t.id))] : [];
      const off = options.graph(right,id,ids,()=>path(index));
      if (typeof off==='function') clearStage=off;
      magnify(right,tr('Enlarge stage','放大阶段图'));
      for (const button of left.querySelectorAll('[data-preview]')) {
        button.setAttribute('aria-pressed',String(button.dataset.preview===id));
      }
    }
    if (overview) {
      if (!options.overview) throw new Error('Provide a complete overview for graphMode overview');
      const phase = step.phase ?? step.graph;
      const off = options.overview(left,phase);
      if (typeof off==='function') clearOverview=off;
      const frames = [...left.querySelectorAll('[data-phase]')].filter(n=>n.dataset.phase===phase);
      if (frames.length!==1) throw new Error('Expected one overview frame for '+phase);
      frames[0].setAttribute('aria-current','step');
      magnify(left,tr('Enlarge overview','放大全网图'));
      show(step.graph,step.title);
    } else {
      const stages = spec.graphStages?.find(entry=>entry.group===step.group)?.stages ??
        group.map(i=>pages[i].step).filter(s=>s.graph).map(s=>({id:s.graph,title:s.title}));
      const unique = new Map(stages.map(s=>[s.id,s.title]));
      if (!unique.has(step.graph)) throw new Error('Missing graph stage '+step.graph);
      left.innerHTML = '<b>'+tr('Layer stages','层内阶段')+'</b>';
      for (const [id,title] of unique) {
        const button = document.createElement('button');
        button.type='button';
        button.dataset.preview=id;
        button.textContent=title;
        button.onclick=()=>{
          show(id,title);
          right.scrollIntoView({block:'nearest',inline:'nearest'});
        };
        left.append(button);
      }
      show(step.graph,unique.get(step.graph));
    }
    options.legend?.(context.querySelector('[data-legend]'));
  }
  function render() {
    dispose?.();
    dispose = undefined;
    const page = pages[index], s = page.step, last = index === pages.length-1;
    const group = plan.groups.get(s.group);
    const groupOptions = [...plan.groups].map(([name,list])=>[list[0],name]);
    const hasGraph = options.graph && s.graph;
    const axes = (s.tensors??[]).filter(t=>t.shape.length>2).map(t=>t.id+'['+t.axes.join(', ')+']');
    root.classList.add('weight-placement');
    root.innerHTML = `<nav>
      ${select('group',tr('Layer','层'),groupOptions,group[0])}
      ${select('step',tr('Step','步骤'),group.map(i=>[i,pages[i].step.title]),index)}
      <button data-go="${index-1}" ${index===0?'disabled':''}>← ${tr('Previous','上一步')}</button>
      <button data-go="${index+1}" ${last?'disabled':''}>${tr('Next','下一步')} →</button>
      ${jump(last?0:pages.length-1,last?tr('Start','回到起点'):tr('Capacity','容量与瓶颈分析'))}</nav>
      <h2>${esc(s.group)} · ${esc(s.title)}</h2>
      ${index===0 && !last?'<p>'+esc(spec.coverage)+'</p>':''}
      ${hasGraph?`<div class="context" data-context>
        <div data-locator></div><section><b data-caption aria-live="polite"></b>
        <div data-legend></div><div data-graph></div></section></div>`:''}
      ${page.rows.length?'<h3>'+tr('Weight allocation','权重分配表')+'</h3>':''}
      <p>${esc(s.reason)}</p>
      ${page.reuse.map(ref=>jump(ref.index,ref.id+' · '+tr('Reuse','复用')+' +0 B')).join(' ')}
      ${page.rows.length?`${weights(page)}
      <h3>${tr('Weight assignment','本步权重分配')} · ${owners.length}${tr(' cores',' 核')}</h3>
      <p>${tr('Matrix[row, column], vector[element].','矩阵[行, 列]，向量[元素]。')}
        ${esc(axes.join(' · '))} ${tr(': selects all. a:b excludes b.',': 表示全部，a:b 从 a 取到 b−1。')}</p>
      ${map(page,false)}`:''}
      ${last?summary():''}
      <div class="sram-heading"><h3>${tr('Local SRAM per core after this step','本步结束后 · 每核 Local SRAM')}</h3>
        <button data-hot>${tr('Highest core','定位最高核')}</button></div>
      ${budget(page)}
      ${key(tr('Cumulative capacity · Select a core for offsets','累计容量 · 点击核查看地址'))}
      ${map(page,true)}
      <h3 data-current aria-live="polite"></h3><p data-equation></p><div data-physical></div>
      <div data-scopes role="group" aria-label="${tr('Address ranges','显示的地址区间')}"></div>
      <div data-detail></div>
      <div data-pager hidden>
        <button data-prev-page>${tr('Previous page','上一页')}</button>
        <span data-page-count aria-live="polite"></span>
        <button data-next-page>${tr('Next page','下一页')}</button>
      </div>
      <div data-evidence></div>`;
    root.querySelectorAll('[data-jump]').forEach(a=>{
      if (+a.dataset.jump===index) a.setAttribute('aria-current','step');
      // Paging leaves the overflow hash in place, so a repeat click has no hashchange.
      if (a.hash.endsWith('/overflow')) a.onclick=e=>{
        if (a.hash!==location.hash || e.defaultPrevented || e.button!==0 ||
            e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        detail();
      };
    });
    if (hasGraph) graphContext(s,group);
    detail();
  }
  function sync() {
    const state = options.standalone && !location.hash
      ? {index:0,owner:owners[0]} : engine.locate(plan,location.hash,prefix);
    if (!state) return;
    ({index,owner}=state);
    render();
  }
  function choose(c) {
    owner=c;
    history.replaceState(null,'',path(index));
    root.querySelectorAll('[data-core]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.core===c)));
    root.querySelectorAll('[data-jump]').forEach(a=>{
      if(!a.dataset.target)a.href=path(+a.dataset.jump);
    });
    detail();
  }
  function click(e) {
    const b=e.target.closest('button');
    if (!b || !root.contains(b)) return;
    if (b.hasAttribute('data-core')) choose(+b.dataset.core);
    if (b.hasAttribute('data-hot')) choose(pages[index].fullest[0]);
    if (b.hasAttribute('data-go')) location.hash=path(+b.dataset.go);
  }
  function change(e) {
    const {field: name}=e.target.dataset;
    if (name==='group' || name==='step') location.hash=path(+e.target.value);
  }
  root.addEventListener('click',click);
  root.addEventListener('change',change);
  window.addEventListener('hashchange',sync);
  function unmount() {
    window.removeEventListener('hashchange',sync);
    root.removeEventListener('click',click);
    root.removeEventListener('change',change);
    try { dispose?.(); } finally { root.replaceChildren(); }
  }
  try {
    if (engine.locate(plan,location.hash,prefix)) sync();
    else render();
    return unmount;
  } catch(error) {
    unmount();
    throw error;
  }
}
