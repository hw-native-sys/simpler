const $ = (id) => document.getElementById(id)
const esc = (x) =>
  String(x).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')
const plain = (x) =>
  String(x).replaceAll('&quot;', '"').replaceAll('&gt;', '>').replaceAll('&lt;', '<').replaceAll('&amp;', '&')
const link = (url, name) =>
  /^https?:\/\//i.test(url) ? `<a href="${url}" target="_blank" rel="noopener">${name} ↗</a>` : ''
const {
  ranks,
  summary: s,
  transfers: routes,
  title,
  version,
  subtitle,
  checks,
  links,
} = JSON.parse($('payload').textContent, (_, v) => (typeof v === 'string' ? esc(v) : v))
const seq = (n) => Array.from({ length: n }, (_, i) => i)
const fmt = (n) => n.toLocaleString('en-US')
const sum = (values) => values.reduce((a, b) => a + b, 0)
const row = (values) => '<tr>' + values.map((v) => '<td>' + v + '</td>').join('') + '</tr>'
const site = ([d, c]) => 'D' + d + ' · C' + c
const rank = () => ranks[$('device').selectedIndex]
const short = (id) => rank().tasks[id].label
const label = (id) => (short(id).includes('T') ? short(id) : short(id) + ' · T' + id)
for (const r of ranks) {
  const names = r.tasks.map((t) => t.k.map((k) => 'K' + k).join('+') || 'T' + t.id)
  r.tasks = Object.fromEntries(
    r.tasks.map((t, n) => {
      t.label = names[n] + (names.indexOf(names[n]) === names.lastIndexOf(names[n]) ? '' : ' / T' + t.id)
      t.owners = t.blocks.map((q) => q.c)
      const i = t.info
      i.inputs ??= []
      for (const v of i.inputs) v.task = String(v.task)
      i.name ||= '未标注任务'
      t.steps = i.steps || i.summary || '未标注内部流程'
      t.stage = i.stage || i.communication?.map((c) => c.detail).join(' ') || '未核实 Kernel 内部计算与同步'
      return [t.id, t]
    }),
  )
}
$('device').replaceChildren(...ranks.map((r, d) => new Option('D' + d + ' · 物理 ' + r.device)))
let selected,
  mode = 0,
  current
$('heading').textContent = document.title = plain(title) + ' · 层执行分析'
$('subtitle').textContent = plain([version, subtitle].filter(Boolean).join(' · '))
$('summary').innerHTML = [
  ranks.length + ' Device',
  sum(ranks.map((r) => Object.keys(r.tasks).length)) + ' Tasks',
  sum(ranks.flatMap((r) => Object.values(r.tasks).map((t) => t.blocks.length))) + ' Blocks',
  checks == null ? '单设备采集' : checks + ' 项检查通过',
]
  .map((v) => '<strong>' + v + '</strong>')
  .join('')
$('checks').textContent = checks == null ? '单设备 · 未提供整层校验' : '整层校验 · ' + checks + ' 项通过'
$('events').textContent = Object.entries(s)
  .map(([k, v]) => k + ' ' + v)
  .join(' · ')
$('proof').innerHTML = ranks
  .map((r, d) =>
    row([
      'D' + d,
      r.device,
      Object.keys(r.tasks).length,
      sum(Object.values(r.tasks).map((t) => t.blocks.length)),
      r.edges.length,
      r.edges.filter((e) => e.kept).length,
    ]),
  )
  .join('')
$('links').innerHTML = links.map((item) => link(item.url, item.label)).join('　')
function hasHandoff(a, b) {
  return rank().tasks[b].info.inputs.some((x) => x.task === a)
}
function edgeTags(e, compact = false) {
  const tag = (type, label) => `<em class="${type}">${label}</em>`
  const tags = []
  if (e.origins.includes('call')) tags.push(tag('call', '编排'))
  if (hasHandoff(e.a, e.b)) tags.push(tag('data', '张量交接'))
  if (e.origins.includes('core'))
    tags.push(tag('core', '核复用 ' + (compact ? e.cores.length + ' 核' : cores(e.cores))))
  for (const o of e.origins)
    if (!['core', 'call'].includes(o))
      tags.push(
        tag(
          o,
          { explicit_unresolved: '显式来源未拆分', unknown: '来源未知', creator: 'Creator', tensormap: 'TensorMap' }[
            o
          ] || o,
        ),
      )
  return tags.join(' ')
}
const laneUI = (() => {
  const ms = (x) => (x / 1e6).toFixed(3)
  let r,
    tasks,
    m,
    current,
    block,
    edge,
    mode = 'plan'
  const T = (i) => m.get(String(i)),
    K = short
  const inputs = (i) => T(i).info.inputs
  let extent,
    timeView = null,
    drag = null,
    suppressClick = false
  let frame = 0,
    gesture = null,
    wheelZoom = true,
    cursorX = null
  const clamp = (n, a, b) => Math.min(b, Math.max(a, n))
  const timeText = (n) => (n / 1e6).toFixed(6).replace(/0{1,3}$/, '')
  function setTime(lo, hi, smooth = false) {
    const [a, b] = extent,
      width = clamp(hi - lo, Math.min(1, b - a), b - a)
    const x = clamp(lo, a, b - width)
    timeView = width >= b - a - 1e-5 ? null : [x, x + width]
    $('tip').hidden = true
    if (!smooth) draw()
    else if (!frame) frame = requestAnimationFrame(draw)
  }
  function zoom(f, ratio = 0.5, smooth = false, base = timeView || extent) {
    const [lo, hi] = base,
      at = lo + ratio * (hi - lo)
    const width = clamp((hi - lo) * f, 1, extent[1] - extent[0])
    setTime(at - width * ratio, at + width * (1 - ratio), smooth)
  }
  function showWait(t, phase = 'group') {
    const p = t[phase + '_peak'],
      q = t.blocks[p.block],
      ranges = q[phase + 'Ranges']
    if (!ranges?.length) return
    const lo = ranges[0][0],
      hi = ranges.at(-1)[1],
      pad = Math.max(1, Math.min((extent[1] - extent[0]) * 0.04, (hi - lo) * 0.75))
    mode = 'real'
    focus(t.id, q.b)
    setTime(lo - pad, hi + pad)
    $('plot').scrollIntoView({ block: 'start' })
    const hit = $('canvas').querySelector(
      '[data-phase="' + phase + '"][data-t="' + CSS.escape(t.id) + '"][data-b="' + q.b + '"]',
    )
    if (hit && hit.getBoundingClientRect().bottom > innerHeight - 20) hit.scrollIntoView({ block: 'center' })
  }
  function scaleBar(lo, hi) {
    const [a, b] = extent,
      span = hi - lo,
      rest = b - a - span
    $('interval').textContent = timeText(lo) + ' – ' + timeText(hi) + ' ms · ' + ((b - a) / span).toFixed(1) + '×'
    $('zoomIn').disabled = span <= 1
    $('zoomOut').disabled = $('resetTime').disabled = $('pan').disabled = !timeView
    $('pan').value = rest > 0 ? Math.round(((lo - a) * 10000) / rest) : 0
    $('purple').hidden = !r.findings.wait.length
    $('gold').hidden = !r.findings.group.length
    $('taskGold').hidden = !current.group_peak?.ns
    const p = current.group_peak
    $('timeHint').textContent =
      r.level < 3
        ? '当前等级未采集等启动与等前驱。'
        : !r.findings.group.length
          ? '当前设备没有等启动事件。'
          : '金色表示等同步启动。' +
            (p?.ns
              ? K(current.id) +
                ' 峰值在 C' +
                p.core +
                ' / B' +
                p.block +
                ' / PE' +
                p.pe +
                '，累计 ' +
                ms(p.ns) +
                ' ms。'
              : '当前任务无金色事件。') +
            ' 同核重叠块分行。每行上方为 Kernel，下方紫、金两行取各 PE 区间并集。'
  }
  $('purple').onclick = () => showWait(T(r.findings.wait[0]), 'wait')
  $('gold').onclick = () => showWait(T(r.findings.group[0]))
  $('taskGold').onclick = () => showWait(current)
  $('zoomIn').onclick = () => zoom(0.5)
  $('zoomOut').onclick = () => zoom(2)
  $('resetTime').onclick = () => setTime(...extent)
  $('pan').oninput = () => {
    const w = timeView[1] - timeView[0],
      lo = extent[0] + ((extent[1] - extent[0] - w) * $('pan').value) / 10000
    setTime(lo, lo + w)
  }
  const canvas = $('canvas'),
    plot = $('plot')
  $('scrollMode').onclick = () => {
    wheelZoom = !wheelZoom
    $('scrollMode').textContent = wheelZoom ? '滚轮缩放' : '滚轮翻页'
    $('scrollMode').setAttribute('aria-pressed', String(wheelZoom))
  }
  function showCursor(x) {
    cursorX = x
    const tip = $('pointerTime')
    if (!tip) return
    const width = canvas.clientWidth
    tip.hidden = x === null || x < 57 || x > width - 15
    canvas.style.setProperty('--cursor', tip.hidden ? '-3px' : x + 'px')
    if (tip.hidden) return
    const [a, b] = timeView || extent
    tip.textContent = timeText(a + ((b - a) * (x - 57)) / (width - 72)) + ' ms'
    tip.style.left = clamp(x, 62, width - 62) + 'px'
  }
  canvas.addEventListener('pointermove', (ev) => {
    if (mode === 'real' && !drag) showCursor(ev.clientX - canvas.getBoundingClientRect().left)
  })
  canvas.addEventListener('pointerleave', () => showCursor(null))
  function graphPoint(ev) {
    const rect = canvas.getBoundingClientRect()
    const x = ev.clientX - rect.left,
      width = rect.width - 72
    if (
      mode !== 'real' ||
      drag ||
      width <= 0 ||
      x < 57 ||
      x > rect.width - 15 ||
      ev.clientY < $('ruler').getBoundingClientRect().top ||
      ev.clientY > rect.bottom
    )
      return null
    return { x, width, ratio: (x - 57) / width }
  }
  plot.addEventListener(
    'wheel',
    (ev) => {
      const point = graphPoint(ev)
      if (!point) return
      const pinch = ev.ctrlKey || ev.metaKey
      const sideways = !pinch && (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY))
      if (!pinch && !sideways && (!wheelZoom || ev.altKey)) return
      if (!ev.deltaX && !ev.deltaY) return
      ev.preventDefault()
      if (gesture) return
      cursorX = point.x
      const unit = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? point.width : 1
      if (sideways) {
        const [lo, hi] = timeView || extent
        const delta = ((ev.deltaX || ev.deltaY) * unit * (hi - lo)) / point.width
        setTime(lo + delta, hi + delta, true)
      } else {
        const power = ev.deltaY * unit * (pinch ? 0.01 : 0.005)
        zoom(Math.exp(clamp(power, -2, 2)), point.ratio, true)
      }
    },
    { passive: false },
  )
  // WebKit gives the cumulative scale since gesturestart. Chromium sends Ctrl+wheel.
  plot.addEventListener(
    'gesturestart',
    (ev) => {
      const point = graphPoint(ev)
      if (!point) return
      ev.preventDefault()
      gesture = { ...point, base: timeView || extent }
      cursorX = point.x
    },
    { passive: false },
  )
  document.addEventListener(
    'gesturechange',
    (ev) => {
      if (!gesture) return
      ev.preventDefault()
      if (ev.scale > 0 && Number.isFinite(ev.scale)) zoom(1 / ev.scale, gesture.ratio, true, gesture.base)
    },
    { passive: false },
  )
  document.addEventListener(
    'gestureend',
    (ev) => {
      if (gesture) {
        ev.preventDefault()
        gesture = null
      }
    },
    { passive: false },
  )
  window.addEventListener('blur', () => {
    gesture = null
    drag = null
    $('brush')?.remove()
    showCursor(null)
  })
  canvas.ondblclick = () => {
    if (mode === 'real') setTime(...extent)
  }
  canvas.onpointerdown = (ev) => {
    suppressClick = false
    if (mode !== 'real' || gesture || ev.button !== 0 || !ev.isPrimary) return
    showCursor(null)
    const rect = canvas.querySelector('svg').getBoundingClientRect()
    const x = ev.clientX - rect.left
    if (x < 57 || x > rect.width - 15) return
    const [lo, hi] = timeView || extent
    drag = {
      id: ev.pointerId,
      origin: rect.left,
      start: x,
      lo,
      hi,
      width: rect.width - 72,
      pan: ev.shiftKey,
      active: false,
    }
  }
  function pointerX(ev, d) {
    return clamp(ev.clientX - d.origin, 57, d.width + 57)
  }
  canvas.onpointermove = (ev) => {
    const d = drag
    if (!d || d.id !== ev.pointerId) return
    const x = pointerX(ev, d)
    if (!d.active) {
      if (Math.abs(x - d.start) < 4) return
      canvas.setPointerCapture(ev.pointerId)
      d.active = true
      suppressClick = true
      $('tip').hidden = true
      if (!d.pan) canvas.insertAdjacentHTML('beforeend', '<div id="brush"><span></span></div>')
    }
    const dx = ((x - d.start) * (d.hi - d.lo)) / d.width
    if (d.pan) {
      setTime(d.lo - dx, d.hi - dx)
      return
    }
    const band = $('brush')
    band.style.left = Math.min(d.start, x) + 'px'
    band.style.width = Math.abs(d.start - x) + 'px'
    band.firstChild.textContent = timeText(Math.abs(dx)) + ' ms'
  }
  function endDrag(ev) {
    const d = drag
    if (!d || d.id !== ev.pointerId) return
    drag = null
    $('brush')?.remove()
    if (ev.type !== 'pointerup' || !d.active || d.pan) return
    const x = pointerX(ev, d),
      at = (u) => d.lo + ((u - 57) * (d.hi - d.lo)) / d.width
    if (Math.abs(x - d.start) >= 4) setTime(at(Math.min(x, d.start)), at(Math.max(x, d.start)))
  }
  canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = endDrag
  canvas.onpointerleave = () => {
    if (drag && !drag.active) drag = null
  }
  function laneLayout(real) {
    const cores = Array.from({ length: r.cores }, () => [])
    for (const task of tasks) for (const q of task.blocks) cores[q.c].push(q)
    const start = (q) => Math.min(q.a, q.waitRanges?.[0]?.[0] ?? q.a, q.groupRanges?.[0]?.[0] ?? q.a)
    const rows = new Map(),
      offsets = [0]
    for (const blocks of cores) {
      const ends = []
      if (real) blocks.sort((a, b) => start(a) - start(b))
      for (const q of blocks) {
        let index = real ? ends.findIndex((end) => end <= start(q)) : 0
        if (index < 0) index = ends.length
        ends[index] = q.z
        rows.set(q, offsets.at(-1) + index)
      }
      offsets.push(offsets.at(-1) + Math.max(1, ends.length))
    }
    return { rows, offsets }
  }
  function draw() {
    if (frame) {
      cancelAnimationFrame(frame)
      frame = 0
    }
    const real = mode === 'real',
      box = $('canvas')
    $('scale').hidden = !real
    box.classList.toggle('real', real)
    const [min, max] = real ? timeView || extent : [0, Math.max(...tasks.map((t) => t.hi + 1), 1)]
    if (real) scaleBar(min, max)
    const { rows, offsets } = laneLayout(real)
    const pitch = real && r.level >= 3 ? 40 : 22
    const W = real ? Math.max(295, box.clientWidth) : Math.max(box.clientWidth, max * 65 + 80, 790),
      H = 36 + offsets.at(-1) * pitch
    const X = (v) => 57 + ((clamp(v, min, max) - min) / (max - min)) * (W - 72),
      Y = (q) => 38 + pitch * rows.get(q)
    let h = '',
      bars = '',
      links = '',
      bands = '',
      ruler = '',
      ticks = real ? Math.max(2, Math.floor((W - 72) / 110)) : max
    const digits = clamp(Math.ceil(Math.log10((1e6 * ticks) / (max - min))) + 1, 1, 6)
    for (let n = 0; n <= ticks; n += Math.max(1, Math.ceil(ticks / 260))) {
      let time = min + ((max - min) * n) / ticks,
        x = X(time)
      h += '<path d="M' + x + ' ' + (real ? 0 : 22) + 'V' + (H - 7) + '" stroke="#d8e3ed"/>'
      if (real) ruler += '<span style="left:' + x + 'px">' + (time / 1e6).toFixed(digits) + '</span>'
      else if (n < ticks) h += '<text y="15" x="' + x + '"> t' + n + '</text>'
    }
    if (real) {
      $('ruler').innerHTML = ruler + '<output id="pointerTime" hidden></output>'
      showCursor(cursorX)
    }
    for (let c = 0; c < r.cores; c++) {
      let y = 38 + pitch * offsets[c],
        hit = active.some((e) => e.cores.includes(c))
      h +=
        '<rect x="0" width="' +
        W +
        '" y="' +
        (y - 11) +
        '" height="' +
        (pitch * (offsets[c + 1] - offsets[c]) - 1) +
        '" fill="' +
        (hit ? '#fff1dd' : c % 2 ? '#f0f4f9' : 'white') +
        '" opacity=".65"/><text x="5" y="' +
        (y + 4) +
        '" fill="' +
        (hit ? '#a54300' : '#41586b') +
        '">C' +
        c +
        '</text>'
      if (real && edge && measured(edge) && misses(edge).includes(c))
        h += '<circle cx="45" cy="' + y + '" r="3.5" fill="#be2651"/>'
    }
    for (let t of tasks)
      for (let q of t.blocks) {
        let y = Y(q),
          x = X(real ? q.a : q.tick),
          w = Math.max(1, X(real ? q.z : q.tick + 1) - x - (real ? 0 : 13)),
          hot = t === current,
          peer = active.some((e) => t.id === e.a || t.id === e.b)
        if (real)
          for (let key of ['wait', 'group'])
            for (let [a, b] of q[key + 'Ranges'] || []) {
              const lo = X(a),
                hi = X(b)
              if (hi > lo)
                bands +=
                  '<rect data-phase="' +
                  key +
                  '" data-t="' +
                  esc(t.id) +
                  '" data-b="' +
                  q.b +
                  '" data-lo="' +
                  a +
                  '" data-hi="' +
                  b +
                  '" x="' +
                  lo +
                  '" y="' +
                  (y + (key === 'wait' ? 12 : 20)) +
                  '" width="' +
                  Math.max(1, hi - lo) +
                  '" height="7" rx="1" fill="' +
                  (key === 'wait' ? '#9247b3' : '#ffbe16') +
                  '" ' +
                  (q === block ? 'stroke="' + (key === 'group' ? '#805300' : '#482059') + '"' : '') +
                  '/>'
            }
        if (real && (q.z < min || q.a > max)) continue
        bars +=
          '<rect data-t="' +
          esc(t.id) +
          '" data-b="' +
          q.b +
          '" x="' +
          x +
          '" y="' +
          (y - 9) +
          '" width="' +
          w +
          '" height="18" rx="3" fill="' +
          (hot ? '#13786d' : peer ? '#315aaf' : '#d3e0ec') +
          '" ' +
          (q === block ? 'stroke="#0c1f34" stroke-width="2.5"' : '') +
          '/>'
        if (inputs(current.id).some((v) => String(v.task) === t.id))
          bars +=
            '<path d="M' + x + ' ' + (y + 9) + ' h' + w + '" stroke="#009477" stroke-width="3" pointer-events="none"/>'
        if (w > 8 + K(t.id).length * 7)
          bars +=
            '<text text-anchor="middle" x="' +
            (x + w / 2) +
            '" y="' +
            (y + 4) +
            '" fill="' +
            (hot || peer ? 'white' : '#294564') +
            '">' +
            esc(K(t.id)) +
            (w > 83 ? ' B' + q.b : '') +
            '</text>'
      }
    for (const edge of active)
      for (let c of edge.cores) {
        const aa = T(edge.a).blocks.filter((q) => q.c === c),
          bb = T(edge.b).blocks.filter((q) => q.c === c)
        const last = aa.reduce((a, b) => ((real ? a.z > b.z : a.tick > b.tick) ? a : b))
        const first = bb.reduce((a, b) => ((real ? a.a < b.a : a.tick < b.tick) ? a : b))
        const x = X(real ? last.z : last.tick + 1) - (real ? 0 : 13),
          z = X(real ? first.a : first.tick),
          y = Y(first)
        if (real && (last.z > max || first.a < min)) continue
        links +=
          '<path d="M' +
          x +
          ' ' +
          Y(last) +
          ' L' +
          z +
          ' ' +
          y +
          '" stroke="#ce5a0b" stroke-width="2.5"/>' +
          (real && z >= W - 15 ? '' : '<path d="M' + z + ' ' + y + ' l-7 -5 v10 Z" fill="#ce5a0b"/>')
      }
    box.innerHTML =
      '<svg width="' +
      W +
      '" height="' +
      H +
      '" font-size="11">' +
      h +
      bars +
      '<g pointer-events="none">' +
      links +
      '</g>' +
      bands +
      '</svg>'
  }
  $('canvas').addEventListener('click', (ev) => {
    if (suppressClick) {
      suppressClick = false
      return
    }
    const q = ev.target.dataset
    if (q.t !== undefined) focus(q.t, +q.b)
  })
  $('canvas').onmousemove = (ev) => {
    let v = ev.target.dataset,
      tip = $('tip')
    tip.hidden = v.t === undefined || !!drag?.active
    if (tip.hidden) return
    let t = T(v.t),
      q = t.blocks[+v.b]
    tip.textContent =
      label(t.id) +
      ' ' +
      (t.info.name || '') +
      ' · B' +
      q.b +
      ' / C' +
      q.c +
      ' · ' +
      (v.phase
        ? (v.phase === 'group' ? '等同步启动' : '等前驱') +
          ' · ' +
          timeText(+v.lo) +
          '–' +
          timeText(+v.hi) +
          ' ms · 区间 ' +
          timeText(v.hi - v.lo) +
          ' ms'
        : mode === 'plan'
          ? 't' + q.tick
          : timeText(q.a) + '–' + timeText(q.z) + ' ms')
    tip.style.left = Math.max(0, Math.min(innerWidth - 315, ev.clientX + 12)) + 'px'
    tip.style.top = Math.min(innerHeight - 80, ev.clientY + 15) + 'px'
  }
  $('canvas').onmouseleave = () => ($('tip').hidden = true)

  let active = []
  const measured = (e) => e.miss_cores != null,
    misses = (e) => e.miss_cores || []
  const keyed = (x) =>
    ({ local: '本核直读', pull: '接收核主动收集', mixed: '分角色本核读或跨核补读' })[x.read_mode] || '读取方式未核实'
  function focus(id, b) {
    selected = id
    block = T(id).blocks[b]
    render()
  }
  function view(v) {
    mode = v
    update()
  }
  $('plan').onclick = () => view('plan')
  $('real').onclick = () => view('real')
  $('dev').innerHTML = $('device').innerHTML
  $('dev').onchange = () => {
    $('device').selectedIndex = $('dev').selectedIndex
    render()
  }
  $('who').onchange = () => focus($('who').value, 0)
  $('which').onchange = () => focus(current.id, +$('which').value)
  function update() {
    const d = $('device').selectedIndex
    if (r !== rank()) {
      r = rank()
      tasks = Object.values(r.tasks)
      m = new Map(tasks.map((t) => [t.id, t]))
      timeView = null
      // Waiting may start before the first KERNEL_BEGIN (time zero).
      const start = tasks
        .flatMap((t) => t.blocks)
        .reduce((lo, q) => Math.min(lo, q.waitRanges?.[0]?.[0] ?? 0, q.groupRanges?.[0]?.[0] ?? 0), 0)
      extent = [start, Math.max(1, ...tasks.map((t) => t.z))]
      $('who').replaceChildren(...tasks.map((t) => new Option(label(t.id) + ' · ' + plain(t.info.name), t.id)))
    }
    const t = T(selected),
      i = t.info
    if (current !== t) {
      edge = null
      timeView = null
    }
    current = t
    if (!t.blocks.includes(block)) block = t.blocks[0]
    const q = block,
      real = mode === 'real'
    $('dev').selectedIndex = d
    $('who').value = t.id
    $('which').replaceChildren(...t.blocks.map((b) => new Option('B' + b.b + ' / C' + b.c, b.b)))
    $('which').value = q.b
    $('plan').setAttribute('aria-pressed', !real)
    $('real').setAttribute('aria-pressed', real)
    const entering = r.edges.filter((e) => e.b === t.id),
      leaving = r.edges.filter((e) => e.a === t.id)
    active = edge ? [edge] : entering
    const btn = (e, key) =>
      `<button data-index="${r.edges.indexOf(e)}" aria-pressed="${edge === e}">${K(e[key])} ${edgeTags(e, true)}</button>`
    $('rels').innerHTML =
      `<button id="allin" aria-pressed="${!edge}">全部前驱</button>${entering.map((e) => btn(e, 'a')).join('')}<span class="next">后继 ${leaving.map((e) => btn(e, 'b')).join('') || '无'}</span>`
    $('allin').onclick = () => {
      edge = null
      update()
    }
    $('rels')
      .querySelectorAll('[data-index]')
      .forEach(
        (b) =>
          (b.onclick = () => {
            edge = r.edges[b.dataset.index]
            update()
          }),
      )
    $('legend').innerHTML =
      '<b style="color:#13786d">■ 当前任务</b>　<b style="color:#315aaf">■ 关联任务</b>　<b style="color:#b34b05">➜ 同核复用</b>　<span style="color:#00765e">▬ 输入来源任务</span>　' +
      (real
        ? r.level >= 3
          ? '🟣 等前驱　🟡 等同步启动' + (edge ? '　<b style="color:#be2651">● 曾读到该前驱未完成</b>' : '')
          : '仅采集执行区间'
        : '每列为一个计划 tick，不代表耗时')
    const hot = active.reduce((a, e) => a + e.cores.length, 0)
    $('brief').innerHTML = edge
      ? `<b>${K(edge.a)} → ${K(edge.b)}</b>　${!r.tail ? '核复用未核实' : edge.cores.length ? '触发复用 ' + cores(edge.cores) : '无核复用'} · 后继共 ${T(edge.b).blocks.length} 块检查前驱 · ${hasHandoff(edge.a, edge.b) ? '已核对张量交接' : '未标注直接数据交接'}` +
        (real && measured(edge) ? ' · ' + misses(edge).length + ' 核读到未完成 ' + cores(misses(edge)) : '')
      : `${K(t.id)} 有 ${entering.length} 个直接前驱，${r.tail ? hot + ' 处同核交接' : '核复用未核实'}。点上方单个前驱或后继查看对应核。等待按 Task 生效。`
    draw()
    const role = i.roles?.[r.device]?.[q.c],
      only = i.sync_only?.[r.device]?.includes(q.c)
    const outs = tasks.flatMap((u) =>
      inputs(u.id)
        .filter((x) => x.task === t.id)
        .map((x) => [u, x]),
    )
    const src = inputs(t.id)
      .map(
        (x) =>
          `<p><b>${K(x.task)} · ${x.tensor}</b><br>${keyed(x)}。上游 · ${x.producer_action || '未核实'}。<br>${x.shape || ''}</p>`,
      )
      .join('')
    const dest = outs
      .map(([u, x]) => `<p><b>${K(u.id)} · ${x.tensor}</b><br>${x.producer_action || '未核实'}。下游${keyed(x)}。</p>`)
      .join('')
    const head = `<div class="line"><h3>${label(t.id)}　${i.name}　·　D${d} C${q.c} / B${q.b}</h3><a href="#dag">返回计算流程 ↑</a></div>`
    $('goto').textContent = real ? '看执行记录 ↓' : '看任务内部 ↓'
    const vals = (obj) =>
      Object.entries(obj)
        .map(([pe, n]) => 'PE' + pe + '　' + ms(n) + ' ms')
        .join('<br>') || '无记录'
    const peak = (t, key) => {
      const p = t[key + '_peak']
      return p ? `<b>${K(t.id)} · C${p.core} / B${p.block} / PE${p.pe}</b>　${ms(p.ns)} ms` : '无记录'
    }
    const checks = entering
      .map((e) => {
        const read = Object.entries(e.first || {}).filter(([k]) => k.split('/')[0] === String(q.b))
        return (
          '<p><b>' +
          K(e.a) +
          '</b>　' +
          (read
            .map(
              ([k, v]) =>
                'PE' +
                k.split('/')[1] +
                ' ' +
                v[1] +
                '/' +
                v[2] +
                ' · 未完成 ' +
                (measured(e) ? (e.miss[k] || 0) + ' 次' : '次数未知'),
            )
            .join('<br>') || '无记录') +
          '</p>'
        )
      })
      .join('')
    const explain = q.explain
    const last = tasks
      .flatMap((u) => u.blocks.filter((b) => b.c === q.c && b.tick < q.tick).map((b) => ({ u, b })))
      .sort((a, b) => b.b.tick - a.b.tick)[0]
    const prev = last ? K(last.u.id) + ' B' + last.b.b + ' → ' + K(t.id) + ' B' + q.b : '本核首块'
    const waitInfo = t.order.map(K).join('、') || '无'
    const why = `<p class="why"><b>同核顺序</b>　${prev}　 ·　<b>启动前检查</b>　${waitInfo}　 ·　同步启动${t.sync ? '开启' : '关闭'} <button id="traceBlock">查看该块实测</button></p>`
    const titles = ['输入从哪里来', '本核计算与同步', '结果交给谁']
    const specific = explain
      ? `<p class="process">${explain.steps}</p><p>${explain.name}　·　按部署绑定推导</p>
 <div class="track">${explain.cards.map((card, n) => '<article><b>0' + (n + 1) + '　' + titles[n] + '</b>' + card.map((x) => '<p>' + x + '</p>').join('') + (n === 1 ? '<small>' + explain.note + '</small>' : '') + '</article>').join('')}</div>
 <p>源码依据　${explain.refs.map(([name, path]) => link(path, name)).join('　')}</p>
 <small>字节数按有效数据计算。Kernel 内步骤来自源码，未采集逐步骤耗时。</small>`
      : ''
    $('inside').innerHTML =
      head +
      (real
        ? `<p>执行区间 ${timeText(q.a)} – ${timeText(q.z)} ms · Block 包络 ${ms(q.z - q.a)} ms</p>${r.level < 3 ? '<p>当前等级未完整记录逐 PE 等待。</p>' : `<div class="track"><article><b>等前驱 · 全部前驱累计</b><p>${vals(q.wait)}</p></article><article><b>等同步启动 · 累计</b><p>${vals(q.group)}</p></article><article><b>首次读数 / 目标 · 未完成次数</b>${checks || '<p>无前驱</p>'}</article></div>`}`
        : specific ||
          `<p class="process">${only ? '该核仅参与组同步，跳过接收与写入。' : t.steps}</p>
 <p>${role || '以下为 Task 整体流程，本核细分角色未单独标注。'}　${link(i.source, 'Kernel 源码')}</p>
 <div class="track"><article><b>01　输入从哪里来</b>${only ? '<p>本核不收集分片。</p>' : (src || '未标注层内来源') + (i.external ? '<p>外部输入 · ' + i.external + '</p>' : '')}</article>
 <article><b>02　计算与同步</b><p>${only ? '本核仅参与同步，具体阶段见源码。' : t.stage}</p><small>Runtime 同步启动 · ${t.sync ? '开启' : '关闭'}</small></article>
 <article><b>03　怎么交给下游</b>${only ? '<p>本核不提供本次收集结果。</p>' : dest || '<p>未标注下游消费者。</p>'}</article></div>
 <small>流程和交接按任务源码与绑定归纳，具体分工以核角色为准。Kernel 内同步按源码标注，金色仅代表 Runtime 同步启动等待。未采集步骤耗时。</small>`)
    if (!real) {
      $('inside').insertAdjacentHTML('beforeend', why)
      $('traceBlock').onclick = () => {
        view('real')
        $('inside').scrollIntoView({ block: 'center' })
      }
    }
    const ticks = Math.max(...tasks.map((t) => t.hi)) + 1
    const extra = r.edges.filter(
      (e) => e.origins.length === 1 && e.origins[0] === 'core' && !inputs(e.b).some((x) => x.task === e.a),
    )
    const diag = (key, title, advice) => {
      const id = r.findings[key][0]
      return id
        ? `<article><b>${title} · 单 PE 累计峰值</b><p>${peak(T(id), key)}</p>${advice} <button data-diag="${key}">定位</button></article>`
        : ''
    }
    $('diag').innerHTML =
      `<h3>D${d} · 排查建议</h3><div class="track"><article><b>计划 ${ticks} tick · 最忙核 ${r.load} 块</b><p>${ticks === r.load ? '已达固定落核的单位时长下界。' : '检查空槽和分支汇合。'}${r.tail && r.known ? extra.length + ' 条纯核复用边未标注数据交接。' : '缺少完整编排或核复用证据。'}先核查地址复用和同步域，再评估拆分与重新落核。</p></article>` +
      (r.level < 3
        ? '<article><b>等待归因缺少证据</b><p>当前等级缺少完整等待记录，需 Level 3 才能区分等前驱与等同步启动。</p></article>'
        : diag('wait', '等前驱', '看首次读数，再查前驱最晚完成的块。') +
          diag('group', '等同步启动', '比较同组各核到达时间，检查负载差异。')) +
      '</div>'
    $('diag')
      .querySelectorAll('button')
      .forEach((b) => (b.onclick = () => showWait(T(r.findings[b.dataset.diag][0]), b.dataset.diag)))
    return block
  }
  window.addEventListener('resize', update)
  return { update, focus, view }
})()
function cores(cs) {
  let parts = []
  for (let i = 0; i < cs.length; i++) {
    let a = cs[i]
    while (cs[i + 1] === cs[i] + 1) i++
    parts.push('C' + a + (cs[i] === a ? '' : '–' + cs[i]))
  }
  return parts.join('、')
}
function detail() {
  const d = $('device').selectedIndex,
    id = selected,
    r = rank(),
    t = r.tasks[id],
    i = t.info
  const block = laneUI.update(),
    list = Object.values(r.tasks),
    inputs = i.inputs
  const incoming = r.edges.filter((e) => e.b === id),
    outgoing = r.edges.filter((e) => e.a === id)
  const button = (x) => `<button data-jump="${x}">${short(x)}</button>`
  const jump = link
  const read = (x) =>
    ({ local: '本核读', pull: '接收核主动收集', mixed: '本核读 + 按角色跨核补读' })[x.read_mode] || '读取方式未核实'
  const data = hasHandoff
  function waits(es, key) {
    return es.map((e) => `<div class="line">${button(e[key])} ${edgeTags(e)}</div>`).join('') || '无'
  }
  function path(a, b) {
    const q = [[a]],
      seen = new Set([a])
    for (const p of q)
      for (const e of r.edges)
        if (e.a === p.at(-1) && !seen.has(e.b)) {
          if (e.b === b)
            return p.length === 1
              ? ''
              : '经 ' +
                  p
                    .slice(1)
                    .map((n) => short(n))
                    .join(' → ') +
                  ' 间接等待'
          seen.add(e.b)
          q.push([...p, e.b])
        }
    return '未找到等待路径'
  }
  const outputs = list.flatMap((u) => u.info.inputs.filter((x) => x.task === id).map((x) => [u.id, x]))
  function hand(x, n, inward) {
    const note = inward ? path(n, id) : path(id, n)
    return `<div class="line">${inward ? '从' : '给'} ${button(n)} <b>${x.tensor}</b> · ${inward ? read(x) : '下游' + read(x)}${note ? '<em>' + note + '</em>' : ''}</div>`
  }
  const route = routes.find((x) => x.task === selected),
    roles = i.roles?.[r.device] || {}
  const receivers = inputs[0]?.receivers?.[r.device],
    sync = [...new Set(t.owners)].filter((c) => i.sync_only?.[r.device]?.includes(c))
  const desc = inputs
    .map(
      (x) =>
        `<p><b>${short(x.task)} · ${x.shape || x.tensor}</b><br>${x.producer_action || ''}。<br>${x.read_detail || ''}<br>${jump(x.writer, '写入')}　${jump(x.binding, '绑定')}　${jump(x.reader, '读取')} ${(x.evidence || []).map((ref) => link(ref.url, ref.label)).join(' ')}</p>`,
    )
    .join('')
  $('detail').innerHTML = `<div class="line"><h3>${short(selected)}　${i.name}</h3>　${jump(i.source, 'Kernel')}</div>
 <small>D${d} · Task ${id} · ${t.blocks.length} Blocks · ${new Set(t.owners).size} 核 · B${block.b} · ${Object.keys(block.pe).length} PE</small>


 <div class="route"><b>数据交接</b>　<small>按源码和张量绑定</small>
 ${inputs.map((x) => hand(x, x.task, true)).join('')}${i.external ? '<div>外部输入 · ' + i.external + '</div>' : ''}
 ${outputs.map(([n, x]) => hand(x, n, false)).join('') || '未标注后续消费任务'}
 ${sync.length && receivers ? `<div>${receivers.length} 核接收 · ${sync.length} 核只同步</div>` : ''}
 ${route ? '<a id="maplink" href="#traffic">查看各核从哪里读 ↓</a>' : ''}</div>
 <h4>直接前驱 · 等谁</h4>${waits(
   incoming.sort((a, b) => Number(data(b.a, id)) - Number(data(a.a, id))),
   'a',
 )}
 <h4>直接后继 · 谁等我</h4>${waits(
   outgoing.sort((a, b) => Number(data(id, b.b)) - Number(data(id, a.b))),
   'b',
 )}
 <small>橙色核号表示触发复用的核。等待边作用于整个 Task。</small>
 <details id="more"><summary>分片、核角色与源码依据</summary>
 <p>${i.summary || ''}</p>${desc}${(i.communication || []).map((c) => '<p>' + jump(c.source, c.operation) + ' ' + jump(c.deployment, '部署') + ' · ' + c.scope + '<br>' + c.detail + '</p>').join('')}
 <p>Block 顺序 → 本地核<br>${t.owners.join(' ')}</p>
 <select id="pick">${t.blocks.map((q) => '<option value="' + q.b + '" ' + (q === block ? 'selected' : '') + '>B' + q.b + ' / C' + q.c + '</option>').join('')}</select>
 <p id="role"></p><small>步骤按 Kernel 源码概括，各核按角色执行。未采集逐步骤耗时。</small></details>
 <p><a href="#lane" id="see">查看计划与实测泳道 ↓</a></p>`
  const match = () => route.rows.findIndex((x) => x[1][0] === d && x[3] === +$('pick').value)
  $('pick').onchange = () => {
    const c = t.blocks[+$('pick').value].c
    const ex = t.blocks[+$('pick').value].explain
    $('role').textContent = plain(ex ? ex.name + ' · ' + ex.steps : roles[c] || '') || '未标注该核的细分角色'
    if (route) {
      const row = route.rows[match()]
      $('maplink').textContent = row
        ? 'C' + c + ' · ' + row[2].length + ' 片 × ' + fmt(route.size) + ' B · 查看来源核 ↓'
        : '查看其他接收核的映射 ↓'
    }
  }
  $('pick').onchange()
  $('see').onclick = () => {
    laneUI.view('plan')
    laneUI.focus(id, +$('pick').value)
    $('lane').scrollIntoView()
  }
  if (route)
    $('maplink').onclick = () => {
      selectRoute(route)
      const n = match()
      $('receiver').selectedIndex =
        n >= 0
          ? n
          : Math.max(
              0,
              route.rows.findIndex((x) => x[1][0] === d),
            )
      showReceiver()
    }
  $('detail')
    .querySelectorAll('button')
    .forEach(
      (b) =>
        (b.onclick = () => {
          selected = b.dataset.jump
          render()
        }),
    )

  $('detail').parentElement.scrollTop = 0
}
function matrix() {
  const ids = Object.keys(rank().tasks)
  const hot = new Set(rank().edges.map((e) => [e.a, e.b].join(',')))
  const head = ids.map((i) => '<th>' + short(i) + '</th>').join('')
  return (
    '<table class="matrix"><tr><th>↓ →</th>' +
    head +
    '</tr>' +
    ids
      .map(
        (i) =>
          `<tr><td><button data-jump="${i}">${short(i)}</button></td>` +
          ids
            .map((j) =>
              hot.has(i + ',' + j) ? `<td class="hot" title="${short(i)} → ${short(j)}">●</td>` : '<td>·</td>',
            )
            .join('') +
          '</tr>',
      )
      .join('') +
    '</table>'
  )
}

function diagram(box) {
  const r = rank(),
    tasks = Object.values(r.tasks),
    current = r.tasks[selected]
  const inputs = (id) => r.tasks[id].info.inputs
  const K = short
  const pairs =
    mode === 0
      ? tasks.flatMap((t) => inputs(t.id).map((v) => ({ a: v.task, b: t.id, v })))
      : r.edges.filter((e) => mode === 1 || e.kept)
  const groups = new Map(),
    depth = new Map()
  const flow = tasks.flatMap((t) => inputs(t.id).map((v) => ({ a: String(v.task), b: t.id })))
  const base = flow.length ? flow : r.edges
  for (const t of [...tasks].sort((a, b) => a.lo - b.lo)) {
    const parents = base.filter((e) => e.b === t.id).map((e) => depth.get(e.a) ?? -1)
    const n = 1 + Math.max(-1, ...parents)
    depth.set(t.id, n)
    if (!groups.has(n)) groups.set(n, [])
    groups.get(n).push(t)
  }
  // Place short terminal branches next to their siblings at the join.
  for (const t of tasks) {
    const ends = base.filter((e) => e.a === t.id)
    if (ends.length !== 1) continue
    const old = depth.get(t.id),
      later = depth.get(ends[0].b) - 1
    if (later <= old || groups.get(old).length < 2 || !groups.has(later)) continue
    groups.set(
      old,
      groups.get(old).filter((v) => v !== t),
    )
    groups.get(later).push(t)
    depth.set(t.id, later)
  }
  const pos = new Map(),
    num = Math.max(...[...groups.values()].map((g) => g.length), 2)
  const W = Math.max(758, num * 246 + 252, box.clientWidth - 6),
    H = groups.size * 78 + 12
  function upstream(t) {
    const parents = base
      .filter((e) => e.b === t.id)
      .map((e) => pos.get(e.a)?.x)
      .filter((x) => x !== undefined)
    return parents.length ? parents.reduce((a, b) => a + b) / parents.length : W / 2
  }
  for (const [i, g] of groups) {
    g.sort((a, b) => upstream(a) - upstream(b))
    g.forEach((t, j) => {
      const x =
        g.length === 1 && base.filter((e) => e.b === t.id).length === 1
          ? upstream(t)
          : W / 2 + (j - (g.length - 1) / 2) * 246
      pos.set(t.id, { x, y: i * 78 + 34 })
    })
  }
  const palette = {
    data: '#007666',
    pull: '#ac570f',
    call: '#305f9b',
    extra: '#bd590e',
    auto: '#774799',
    other: '#5b7185',
  }
  let svg =
    '<svg class="full" viewBox="0 0 ' +
    W +
    ' ' +
    H +
    '" width="' +
    W +
    '" height="' +
    H +
    '" text-anchor="middle"><defs>' +
    Object.entries(palette)
      .map(
        ([k, c]) =>
          '<marker id="arr' +
          k +
          '" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="' +
          c +
          '"/></marker>',
      )
      .join('') +
    '</defs>'
  let left = 0,
    right = 0,
    center = 0
  for (const e of pairs) {
    const p = pos.get(e.a),
      q = pos.get(e.b),
      hot = [e.a, e.b].includes(current.id)
    const tone = e.v
      ? e.v.read_mode === 'local'
        ? 'data'
        : 'pull'
      : e.cores.length && !e.call
        ? 'extra'
        : e.origins.some((o) => ['creator', 'tensormap'].includes(o))
          ? 'auto'
          : e.call
            ? 'call'
            : 'other'
    const color = palette[tone],
      name = e.v ? plain(e.v.tensor) : e.origins.join(' + ')
    let path, tx, ty
    if (q.y === p.y) {
      const sign = Math.sign(q.x - p.x)
      path = 'M' + (p.x + sign * 88) + ' ' + p.y + 'H' + (q.x - sign * 90)
    } else if (
      q.y - p.y === 78 ||
      (q.x === p.x && q.y > p.y && ![...pos.values()].some((v) => v.y > p.y && v.y < q.y && Math.abs(v.x - p.x) < 89))
    ) {
      path = 'M' + p.x + ' ' + (p.y + 22) + 'V' + (p.y + 37) + 'H' + q.x + 'V' + (q.y - 24)
      tx = pairs.filter((x) => x.b === e.b).length > 1 ? p.x : q.x
      ty = p.y + 43
    } else if (
      p.x !== q.x &&
      Math.abs(p.x - q.x) === 246 &&
      ![...pos.values()].some((v) => v.y > p.y && v.y < q.y && Math.abs(v.x - (p.x + q.x) / 2) < 98)
    ) {
      const sign = Math.sign(q.x - p.x)
      const offset = 14 - 14 * (center++ % 3)
      const x = (p.x + q.x) / 2 + sign * offset
      path =
        'M' +
        (p.x + sign * 88) +
        ' ' +
        p.y +
        'H' +
        x +
        'V' +
        (q.y - 37 + offset / 2) +
        'H' +
        (q.x - (56 - offset) * sign) +
        'V' +
        (q.y - 24)
      tx = x
      ty = p.y + 39
    } else {
      const dir = p.x + q.x < W ? -1 : p.x + q.x > W ? 1 : left <= right ? -1 : 1
      const x = dir < 0 ? 64 + 11 * (left++ % 6) : W - 64 - 11 * (right++ % 6)
      const start = p.x + dir * 88,
        end = q.x + dir * 90
      const from = pairs.filter((v) => v.a === e.a && pos.get(v.b).y - p.y > 78)
      const to = pairs.filter((v) => v.b === e.b && q.y - pos.get(v.a).y > 78)
      const skew = (rows) => (rows.length > 1 ? (rows.indexOf(e) / (rows.length - 1) - 0.5) * 26 : 0)
      path = 'M' + start + ' ' + (p.y + skew(from)) + 'H' + x + 'V' + (q.y + skew(to)) + 'H' + end
      tx = x
      ty = p.y + 40
    }
    svg +=
      '<g ' +
      (e.v ? 'data-jump="' + esc(e.b) + '"' : 'data-e="' + r.edges.indexOf(e) + '"') +
      '><title>' +
      esc(label(e.a) + ' → ' + label(e.b) + ' · ' + name + (e.cores?.length ? ' · ' + cores(e.cores) : '')) +
      '</title><path d="' +
      path +
      '" stroke="' +
      color +
      '" fill="none" stroke-width="' +
      (hot ? 2.8 : 1.45) +
      '" opacity="' +
      (hot ? 1 : 0.7) +
      '" marker-end="url(#arr' +
      tone +
      ')"/>'
    if (e.v && tx)
      svg +=
        '<text x="' +
        tx +
        '" y="' +
        ty +
        '" fill="' +
        color +
        '" stroke="white" stroke-width="5" paint-order="stroke" font-size="11">' +
        esc(name.length > 13 ? name.slice(0, 12) + '…' : name) +
        '</text>'
    svg += '</g>'
  }
  for (const t of tasks) {
    const { x, y } = pos.get(t.id),
      hot = t === current,
      comm = t.info.kind === 'communication'
    svg +=
      '<g role="button" tabindex="0" data-jump="' +
      esc(t.id) +
      '" transform="translate(' +
      x +
      ' ' +
      y +
      ')"><title>' +
      label(t.id) +
      ' ' +
      t.info.name +
      '</title><rect x="-88" y="-22" width="176" height="44" rx="8" stroke="' +
      (hot ? '#123b5c' : comm ? '#dfac76' : '#91b6d4') +
      '" fill="' +
      (hot ? '#133e5f' : comm ? '#fff4e5' : '#eff6fb') +
      '"/><text y="-3" fill="' +
      (hot ? 'white' : '#183149') +
      '" font-weight="650">' +
      esc(plain(t.info.name || K(t.id)).slice(0, 18)) +
      '</text><text y="14" font-size="11" fill="' +
      (hot ? '#c6e7ee' : '#46607a') +
      '">' +
      esc(label(t.id)) +
      ' · ' +
      t.blocks.length +
      ' Blocks</text></g>'
  }

  return svg + '</svg>'
}
function render() {
  const r = rank()
  if (!Object.hasOwn(r.tasks, selected)) selected = Object.keys(r.tasks)[0]
  const data = Object.values(r.tasks).some((t) => t.info.inputs.length)
  if (!data && mode === 0) mode = 1
  $('modes').firstElementChild.disabled = !data
  $('key').textContent = [
    '绿色同核 · 橙色跨核、混合或未分类',
    '全部直接等待 · 点击边查看关联核',
    '传递约简仅用于阅读',
    '全部直接等待 · 行 → 列',
  ][mode]
  Array.from($('modes').children).forEach((b, i) => b.setAttribute('aria-pressed', i === mode))
  const box = $('graph')
  box.innerHTML = mode === 3 ? matrix() : diagram(box)
  for (const n of box.querySelectorAll('[data-jump],[data-e]')) {
    n.onclick = () => {
      const e = r.edges[n.dataset.e]
      selected = e ? e.b : n.dataset.jump
      render()
      if (e) {
        $('rels')
          .querySelector('[data-index="' + n.dataset.e + '"]')
          .click()
        $('lane').scrollIntoView()
      }
    }
    n.onkeydown = (ev) => {
      if (['Enter', ' '].includes(ev.key)) {
        ev.preventDefault()
        n.onclick()
      }
    }
  }
  detail()
}
const colors = ['local', 'near', 'far']
$('moves').innerHTML = routes
  .map((r) =>
    row([
      `<button>${short(r.task)}　${r.label}</button>`,
      r.rows.length,
      ...r.split.map(fmt),
      fmt(sum(r.split)),
      '<div class="bar">' +
        r.split.map((n, i) => `<i class="${colors[i]}" style="width:${(100 * n) / sum(r.split)}%"></i>`).join('') +
        '</div>',
    ]),
  )
  .join('')

function showReceiver() {
  const [, [d, c], sources] = current.rows[$('receiver').selectedIndex]
  $('slice').textContent =
    `${sources.length} 片 × ${fmt(current.size)} B → ${site([d, c])} · 共 ${fmt(sources.length * current.size)} B`
  $('maps').innerHTML = ranks
    .map(
      (r, i) =>
        `<div>D${i} · 物理 ${r.device}<div class="chip">` +
        seq(r.cores)
          .map((j) => {
            const dest = i === d && j === c
            const src = sources.some(([a, b]) => a === i && b === j)
            const color = i !== d ? 'far' : dest ? 'local' : 'near'
            return `<span title="${site([i, j])}" class="cell ${dest ? 'dest' : ''} ${src ? 'src ' + color : ''}">${j}</span>`
          })
          .join('') +
        '</div></div>',
    )
    .join('')
}

function selectRoute(route) {
  $('rule').textContent = plain(route.rule)
  current = route
  $('route').textContent = short(route.task) + '　' + plain(route.label)
  $('moves')
    .querySelectorAll('button')
    .forEach((b, i) => {
      b.setAttribute('aria-pressed', routes[i] === route)
      b.closest('tr').classList.toggle('active', routes[i] === route)
    })
  $('receiver').replaceChildren(...route.rows.map(([label, dst]) => new Option(plain(label) + ' · ' + site(dst))))
  $('bytes').innerHTML =
    row(['源／目标', ...ranks.map((_, i) => 'D' + i)]) +
    route.matrix.map((values, i) => row(['D' + i, ...values.map(fmt)])).join('')
  showReceiver()
}
Array.from($('modes').children).forEach(
  (b, i) =>
    (b.onclick = () => {
      mode = i
      render()
    }),
)
$('device').onchange = render
$('moves')
  .querySelectorAll('button')
  .forEach((b, i) => (b.onclick = () => selectRoute(routes[i])))
$('receiver').onchange = showReceiver
const query = new URLSearchParams(location.search)
const device = Number(query.get('d'))
if (ranks[device]) $('device').selectedIndex = device
const matching = Object.values(rank().tasks).filter((t) => t.k.join(',') === query.get('k'))
selected = query.get('t') ?? (matching.length === 1 ? matching[0].id : undefined)
render()
if (query.has('b') && rank().tasks[selected].blocks[Number(query.get('b'))])
  laneUI.focus(selected, Number(query.get('b')))
if (routes.length) selectRoute(routes.find((x) => x.task === selected) || routes[0])
else $('traffic').innerHTML = '<h2><span>03</span>　跨算子搬运与核映射</h2><p>未提供已核实的分片来源与接收角色。</p>'
