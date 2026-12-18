// Inline once in the report. Native details elements preserve keyboard behavior.
// For a vertical flow, each path names two persistent HTML boundary anchors.
// The overlay covers the whole graph, with one SVG user unit per CSS pixel.
function routeGraphEdges(root) {
  for (const edge of root.querySelectorAll('path[data-from][data-to]')) {
    const source = document.getElementById(edge.dataset.from);
    const target = document.getElementById(edge.dataset.to);
    if (!source || !target || !root.contains(source) || !root.contains(target)) {
      throw new Error('Missing graph port on ' + edge.dataset.from + ' -> ' + edge.dataset.to);
    }
    if (!source.getClientRects().length || !target.getClientRects().length) {
      edge.removeAttribute('d');
      continue;
    }
    const box = edge.ownerSVGElement.getBoundingClientRect();
    const a = source.getBoundingClientRect();
    const b = target.getBoundingClientRect();
    const x = a.left + a.width / 2 - box.left;
    const y = a.bottom - box.top;
    const u = b.left + b.width / 2 - box.left;
    const v = b.top - box.top;
    const middle = (y + v) / 2;
    edge.setAttribute('d', `M ${x} ${y} C ${x} ${middle}, ${u} ${middle}, ${u} ${v}`);
  }
}

function bindGraphFrames(root, routeEdges = routeGraphEdges) {
  if (!root.id) throw new Error('Give the graph a unique root ID');
  const frames = [...root.querySelectorAll('details[data-call]')];
  const byId = new Map(frames.map(frame => [frame.dataset.call, frame]));
  if (byId.size !== frames.length || frames.some(frame => !frame.dataset.call)) {
    throw new Error('Each graph frame needs a unique call ID');
  }

  // Cloned SVG markers must not resolve into another call or a hidden sibling.
  for (const frame of frames) {
    if (!frame.dataset.op) continue;
    if (frame.dataset.op === 'projection') {
      throw new Error('Use MatMul in the graph and link the scalar projection separately');
    }
    const definition = document.getElementById(frame.dataset.op + '-graph');
    const slot = frame.querySelector(':scope > [data-body]');
    if (!definition?.content || !slot || definition.dataset.op !== frame.dataset.op) {
      throw new Error('Missing graph definition or body for ' + frame.dataset.call);
    }
    const copy = definition.content.cloneNode(true);
    for (const marker of copy.querySelectorAll('marker[id]')) {
      const old = marker.id;
      marker.id = root.id + '-' + frame.dataset.call + '-' + old;
      for (const path of copy.querySelectorAll('[marker-end]')) {
        if (path.getAttribute('marker-end') === 'url(#' + old + ')') {
          path.setAttribute('marker-end', 'url(#' + marker.id + ')');
        }
      }
    }
    slot.replaceChildren(copy);
  }

  // Let the browser finish layout before measuring the outside ports.
  let pending;
  function schedule() {
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = undefined;
      routeEdges(root);
    });
  }
  const resize = new ResizeObserver(schedule);
  resize.observe(root);
  for (const frame of frames) {
    frame.addEventListener('toggle', schedule);
    resize.observe(frame);
  }
  schedule();
  return {
    snapshot: () => frames.filter(f => f.open).map(f => f.dataset.call),
    restore(ids) {
      const selected = new Set(ids);
      for (const id of selected) {
        if (!byId.has(id)) throw new Error('Unknown graph call ' + id);
      }
      for (const frame of frames) frame.open = selected.has(frame.dataset.call);
      schedule();
    },
    expandAll() {
      for (const frame of frames) frame.open = true;
      schedule();
    },
    destroy() {
      resize.disconnect();
      for (const frame of frames) frame.removeEventListener('toggle', schedule);
      cancelAnimationFrame(pending);
    }
  };
}
