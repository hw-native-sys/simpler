// All ranges are half open. Allocation order is independent of execution time.
export function placementEngine() {
  function check(ok, message) {
    if (!ok) throw new Error(message);
  }
  function integer(n, min = 1) {
    check(Number.isSafeInteger(n) && n >= min, 'Invalid size or index: ' + n);
    return n;
  }
  const product = dims => dims.reduce((a, b) => integer(a * integer(b)), 1);
  const sum = values => values.reduce((a, b) => integer(a + b, 0), 0);
  const align = (n, unit) => Math.ceil(n / unit) * unit;
  const bits = {FP4: 4, FP8: 8, E8M0: 8, U8: 8, BF16: 16, FP16: 16, FP32: 32, I32: 32};
  function storage(shape, dtype) {
    const width = integer(bits[dtype]);
    return integer(product(shape.slice(0, -1)) * Math.ceil(integer(shape.at(-1)) * width / 8));
  }

  // The caller supplies the ordered owners. Sorting changes the tensor.
  function split(shape, axis, owners, unit = 1) {
    integer(unit);
    const n = integer(shape[axis]);
    check(owners.length && n % unit === 0 && n / unit >= owners.length, 'Invalid split');
    const edge = i => Math.floor(i * (n / unit) / owners.length) * unit;
    return owners.map((owner, rank) => ({
      owner, rank, slice: shape.map((d, i) => i === axis ? [edge(rank), edge(rank + 1)] : [0, d])
    }));
  }

  function validateTensor(t) {
    const {shape, shards} = t;
    check(Array.isArray(shape) && Array.isArray(t.axes) && shape.length && shape.length === t.axes?.length && new Set(t.axes).size === shape.length,
      t.id + ': missing or duplicate axes');
    const volume = product(shape);
    const copies = integer(t.copies ?? 1);
    check(shards?.length, t.id + ': missing shards');
    const replicas = new Map();
    for (const s of shards) {
      const replica = integer(s.replica ?? 0, 0);
      check(replica < copies && s.slice?.length === shape.length, t.id + ': bad replica or slice');
      const extents = s.slice.map(([a, b], i) => {
        check(integer(a, 0) < integer(b) && b <= shape[i], t.id + ': out of range');
        return b - a;
      });
      if (!replicas.has(replica)) replicas.set(replica, []);
      const boxes = replicas.get(replica);
      for (const box of boxes) {
        check(!s.slice.every(([a, b], i) => a < box.slice[i][1] && box.slice[i][0] < b),
          t.id + ': overlapping logical slices');
      }
      boxes.push({slice: s.slice, volume: product(extents)});
    }
    check(replicas.size === copies && [...replicas.values()].every(a =>
      sum(a.map(b => b.volume)) === volume), t.id + ': incomplete coverage');
  }

  // Co-located scales use the same replica and owner. A split inside a scale
  // group requires explicit replicated scales instead of this helper.
  function scales(t, axis, group, dtype = 'E8M0') {
    integer(group);
    const n = integer(t.shape[axis]);
    const shape = t.shape.slice();
    shape[axis] = Math.ceil(n / group);
    const shards = t.shards.map(({owner, rank, replica, group: shardGroup, slice}) => {
      const [a, b] = slice[axis];
      check(a % group === 0 && (b === n || b % group === 0), 'Split crosses a scale group');
      return {owner, rank, replica, group: shardGroup, slice: slice.map((r, i) =>
        i === axis ? [a / group, Math.ceil(b / group)] : r)};
    });
    return {id: t.id + '.scale', shape, axes: t.axes, dtype, copies: t.copies,
      source: t.source, encoding: t.axes[axis] + group, shards};
  }

  function build(spec, candidate = null) {
    return layout(spec,candidate,spec.addresses==='deployment' && !candidate);
  }

  function layout(spec,candidate,measured) {
    const {topology, capacity, reserve, alignment, steps} = spec;
    check(typeof spec.coverage === 'string' && spec.coverage.trim(), 'State evidence and exclusions');
    const owners = topology.flatMap(tile => {
      integer(tile.columns);
      check(tile.cores.length, 'Empty topology group');
      return tile.cores;
    });
    owners.forEach(c => integer(c, 0));
    check(owners.length && new Set(owners).size === owners.length, 'Invalid physical owners');
    const limit = integer(capacity) - integer(reserve, 0);
    check(limit > 0 && steps.length, 'Invalid budget or empty plan');
    integer(alignment);
    const region = spec.weightRegion;
    if (region != null) {
      check(integer(region.start,0)<integer(region.end) && region.end<=limit, 'Invalid weight region');
      integer(region.alignment);
    }
    const perCore = () => new Map(owners.map(c => [c, 0]));
    const cursors = perCore(), totals = perCore();
    const ids = new Map(), tensors = new Map();
    const allocationIds = new Map(owners.map(c => [c, new Set()]));
    const groups = new Map(), pages = [], records = [];
    const intervals = new Map(owners.map(c => [c, []]));
    let first = null, logical = 0, prior = 0;
    check(['trial', 'deployment'].includes(spec.addresses), 'Specify address provenance');
    if (measured) check(spec.layoutSource, 'Missing layout source');
    if (candidate) {
      check(candidate.name && candidate.cost && candidate.maps, 'Describe candidate and costs');
      for (const [id, map] of Object.entries(candidate.maps)) {
        check(steps.some(s => s.id === id) && map.length === owners.length &&
          new Set(map).size === owners.length && map.every(c => totals.has(c)),
          'Invalid owner permutation: ' + id);
      }
    }
    for (const step of steps) {
      check(typeof step.id === 'string' && /^[a-zA-Z0-9_.-]+$/.test(step.id) &&
        step.group && step.title && step.reason && !ids.has(step.id), 'Missing or duplicate step');
      const index = pages.length;
      ids.set(step.id, index);
      if (!groups.has(step.group)) groups.set(step.group, []);
      const group = groups.get(step.group);
      check(!group.length || group.at(-1) === index - 1, 'Non-contiguous group');
      group.push(index);
      const delta = perCore(), rows = [];
      const map = candidate && Object.hasOwn(candidate.maps,step.id) ? candidate.maps[step.id] : null;
      const reuse = (step.reuse ?? []).map(id => {
        check(tensors.has(id), 'Unknown or forward reuse: ' + id);
        return tensors.get(id);
      });
      for (const t of step.tensors ?? []) {
        check(t.id && t.source && !tensors.has(t.id), 'Missing tensor, source or duplicate ID');
        validateTensor(t);
        logical = sum([logical, storage(t.shape, t.dtype)]);
        tensors.set(t.id, {id: t.id, index});
        for (const s of t.shards) {
          check(totals.has(s.owner), 'Unknown physical owner');
          const owner = map ? map[owners.indexOf(s.owner)] : s.owner;
          const extent = s.slice.map(([a, b]) => b - a);
          const dtype = s.storageDtype ?? t.dtype;
          const packed = t.dtype==='FP4' && dtype==='U8';
          check(dtype===t.dtype || packed, t.id + ': unsupported storage dtype');
          const minimum = packed ? [...extent.slice(0,-1),Math.ceil(extent.at(-1)/2)] : extent;
          const physical = s.physical ?? minimum;
          // Native shapes count elements, explicit U8 shapes count row-packed bytes.
          check(Array.isArray(physical) && physical.length && product(physical)>=product(minimum),
            t.id + ': undersized storage');
          const payload = storage(physical,dtype);
          const bytes = integer(s.bytes ?? payload);
          check(bytes >= payload, t.id + ': short allocation');
          const cursor = cursors.get(owner), unit = integer(s.alignment ?? alignment);
          check(spec.addresses !== 'trial' || s.offset == null, 'Trial plans cannot supply offsets');
          const start = measured ? integer(s.offset, 0) : align(cursor, unit);
          const end = integer(start + bytes);
          check(start % unit === 0, t.id + ': misaligned');
          const existing = intervals.get(owner);
          if (measured) check(!existing.some(r => r.start < end && start < r.end),
            t.id + ': overlapping resident allocations');
          const gap = measured ? 0 : start - cursor;
          // Explicit IDs belong to the source Core, even when a trial moves the shard.
          const allocation = s.allocation;
          if (allocation != null) {
            const sourceIds = allocationIds.get(s.owner);
            check(!sourceIds.has(allocation), 'Repeated allocation: use reuse');
            sourceIds.add(allocation);
          }
          const row = {index, tensor: t, shard: s, owner, allocation, physical,
            start, end, payload, bytes, gap, added: bytes + gap};
          rows.push(row);
          records.push(row);
          existing.push(row);
          totals.set(owner, totals.get(owner) + row.added);
          delta.set(owner, delta.get(owner) + row.added);
          cursors.set(owner, Math.max(cursor, end));
          if (!first && end > limit) first = row;
        }
      }
      const added = sum([...delta.values()]), total = sum([...totals.values()]);
      check(total === prior + added, 'Inconsistent accumulation');
      prior = total;
      const peak = Math.max(...cursors.values());
      const hot = owners.filter(c => cursors.get(c) === peak);
      const over = owners.filter(c => cursors.get(c) > limit);
      const occupied = Math.max(...totals.values());
      const fullest = owners.filter(c=>totals.get(c)===occupied);
      pages.push({step, index, occupied, fullest, rows, reuse, added, total, peak, hot, over,
        delta, used: new Map(totals), high: new Map(cursors)});
    }
    // Reserve all supplied IDs before naming generated or relocated allocations.
    for (const [owner, rows] of intervals) {
      const used = allocationIds.get(owner);
      for (const [index, row] of rows.entries()) {
        if (row.shard.owner === owner && row.allocation != null) continue;
        let n = index;
        while (row.allocation == null || used.has(row.allocation)) {
          row.allocation = row.tensor.id + '/' + n++;
        }
        used.add(row.allocation);
      }
    }
    return {owners, limit, logical, groups, pages, ids, records, intervals, first,
      final: pages.at(-1), measured, region};
  }

  // Trial padding belongs to the following allocation. Deployment holes remain unassigned.
  function space(plan,index,owner) {
    const {limit,region}=plan, resident=plan.intervals.get(owner);
    const rows=resident.filter(r=>r.index<=index).sort((a,b)=>a.start-b.start);
    const occupiedStart=r=>r.start-r.gap;
    const bands=[];
    let cursor=0, free=0, largest=[0,0];
    function add(kind,end) {
      end=Math.min(end,limit);
      if(end<=cursor)return;
      if(kind==='free'){
        free+=end-cursor;
        if(end-cursor>largest[1]-largest[0])largest=[cursor,end];
      }
      if(bands.at(-1)?.kind===kind)bands.at(-1).end=end;
      else bands.push({kind,start:cursor,end});
      cursor=end;
    }
    for(const r of rows){
      add('free',occupiedStart(r));
      add(r.index===index?'new':'prior',r.end);
    }
    add('free',limit);
    let append;
    if(region){
      const last=resident.reduce((end,r)=>occupiedStart(r)<region.end ? Math.max(end,r.end) : end,region.start);
      append=Math.max(0,region.end-align(last,region.alignment));
    }
    return {rows,bands,free,largest,append};
  }

  function locate(plan, hash, prefix = 'placement') {
    const [name, key, core] = hash.replace(/^#/, '').split('/');
    if (name !== prefix) return null;
    const index = plan.ids.get(key) ?? 0;
    const owner = plan.owners.find(c => String(c) === core) ?? plan.owners[0];
    return {index, owner};
  }
  function find(plan, index, owner, scope, query = '') {
    const q = query.trim().toLowerCase();
    return plan.intervals.get(owner).filter(r => {
      if (r.index > index || (scope === 'new' && r.index !== index) ||
          (scope === 'prior' && r.index === index)) return false;
      if (/^0x[0-9a-f]+$/.test(q)) return +q >= r.start && +q < r.end;
      const s = plan.pages[r.index].step;
      return [s.group, s.title, r.tensor.id, r.allocation].join(' ').toLowerCase().includes(q);
    });
  }
  // Each owner contributes once. The sequence indexes always refer to the original tensor.
  function allocationGroups(rows) {
    const owners=new Map();
    let total=0;
    for(const [index,r] of rows.entries()){
      if(!owners.has(r.owner))owners.set(r.owner,{id:r.owner,parts:[],indices:[],bytes:0});
      const owner=owners.get(r.owner);
      owner.parts.push(r);
      owner.indices.push(index);
      owner.bytes+=r.bytes;
      total+=r.bytes;
    }
    const groups=[];
    const repeated=rows.length!==owners.size;
    for(const owner of owners.values()){
      const key=JSON.stringify(owner.parts.map(({tensor,shard,physical,bytes})=>[
        shard.slice.map(([a,b],i)=>i===0 ? b-a : [a,b]),
        shard.replica??0,shard.group,physical,shard.storageDtype??tensor.dtype,bytes
      ]));
      const last=repeated ? groups.find(g=>g.key===key) : groups.at(-1);
      if(last?.key===key)last.members.push(owner);
      else groups.push({key,bytes:owner.bytes,members:[owner]});
    }
    return {groups,total,repeated};
  }

  function analyze(spec) {
    const plan = build(spec);
    const packing = plan.measured ? layout(spec,null,false).final : plan.final;
    const better = (a,b) => a.peak<b.peak || (a.peak===b.peak && a.over.length<b.over.length);
    const trials = (spec.candidates ?? []).map(candidate => {
      const result=build(spec,candidate).final;
      return {candidate,result,gain:packing.peak-result.peak,
        improved:better(result,packing) && better(result,plan.final)};
    });
    const improved = trials.some(t=>t.improved);
    const r = spec.remedy;
    if (r != null || (plan.first && !improved)) {
      check(r?.action && r?.cost && r?.basis && Number.isSafeInteger(r.savedBytes) &&
        r.savedBytes > 0 && r.savedBytes <= plan.final.peak && plan.final.hot.includes(r.owner),
        'Overflow requires an improving candidate or quantified remedy at a hottest core');
    }
    return {plan, packing, packingGain:plan.final.peak-packing.peak, trials};
  }
  return {allocationGroups, analyze, build, find, locate, scales, space, split, storage};
}
