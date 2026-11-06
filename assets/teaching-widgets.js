/* Small, offline teaching examples. No plotting library or remote service. */
(() => {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const palette = ["#2563a6", "#167d8d", "#bd5b16"];
  const ink = "#193247", gray = "#617584";
  const letters = ["a", "b", "c", "d"];
  function element(tag, attrs = {}, text = "") {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    if (text) el.textContent = text;
    return el;
  }
  function add(svg, tag, attrs, text) {
    const el = element(tag, attrs, text); svg.append(el); return el;
  }
  function text(svg, x, y, value, attrs = {}) {
    return add(svg, "text", { x, y, fill: ink, "font-size": 14, ...attrs }, value);
  }
  function line(svg, x1, y1, x2, y2, color = gray, attrs = {}) {
    return add(svg, "line", { x1, y1, x2, y2, stroke: color, "stroke-width": 2, ...attrs });
  }
  function dot(svg, x, y, color = ink, radius = 6, attrs = {}) {
    return add(svg, "circle", { cx: x, cy: y, r: radius, fill: color, ...attrs });
  }
  function clear(svg, id, title, description) {
    svg.replaceChildren();
    add(svg, "title", { id: `${id}-title` }, title);
    add(svg, "desc", { id: `${id}-desc` }, description);
    text(svg, 18, 25, title, { "font-weight": 700, "font-size": 15 });
  }
  function components(vertices, edges) {
    const remaining = new Set(vertices), groups = [];
    while (remaining.size) {
      const first = remaining.values().next().value;
      remaining.delete(first);
      const group = [first], queue = [first];
      while (queue.length) {
        const v = queue.shift();
        for (const [a, b] of edges) {
          const next = a === v ? b : b === v ? a : null;
          if (next !== null && remaining.has(next)) {
            remaining.delete(next); queue.push(next); group.push(next);
          }
        }
      }
      groups.push(group.sort((a, b) => a - b));
    }
    return groups;
  }
  // F2 rank by bit-column elimination; at most six edges in this example.
  function binaryRank(columns) {
    const pivots = new Map();
    for (let column of columns) {
      while (column) {
        const pivot = 31 - Math.clz32(column);
        if (pivots.has(pivot)) column ^= pivots.get(pivot);
        else { pivots.set(pivot, column); break; }
      }
    }
    return pivots.size;
  }
  function ripsState(scale) {
    const points = [[0, 0], [1, 0], [1, 1], [0, 1]], edges = [], faces = [];
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) {
      if (Math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]) <= scale) edges.push([i, j]);
    }
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) for (let k = j + 1; k < 4; k++) {
      if ([[i, j], [i, k], [j, k]].every(([a, b]) => edges.some(([c, d]) => a === c && b === d))) faces.push([i, j, k]);
    }
    const columns = faces.map(face => edges.reduce((bits, [a, b], index) =>
      face.includes(a) && face.includes(b) ? bits | (1 << index) : bits, 0));
    const beta0 = components([0, 1, 2, 3], edges).length;
    return { edges, faces, tetrahedra: edges.length === 6 ? 1 : 0, beta0,
      beta1: edges.length - 4 + beta0 - binaryRank(columns) };
  }
  function setupRips(root) {
    const input = root.querySelector("input"), value = root.querySelector("output");
    const complex = root.querySelector('[data-view="complex"]');
    const barcode = root.querySelector('[data-view="barcode"]');
    function render() {
      const scale = Number(input.value), state = ripsState(scale);
      const { edges, faces, tetrahedra, beta0, beta1 } = state;
      value.value = scale.toFixed(2);
      input.setAttribute("aria-valuetext", `${scale.toFixed(2)}; ${beta0} ${beta0 === 1 ? "component" : "components"} and ${beta1} ${beta1 === 1 ? "loop class" : "loop classes"}`);
      const description = `${edges.length} edges, ${faces.length} filled triangles, ${tetrahedra} solid ${tetrahedra === 1 ? "tetrahedron" : "tetrahedra"}.`;
      clear(complex, "rips-complex", tetrahedra ? "Complex: solid tetrahedron" : "Complex on four vertices", description);
      const xy = tetrahedra ? [[50, 240], [300, 240], [175, 65], [175, 160]] : [[75, 240], [285, 240], [285, 65], [75, 65]];
      if (tetrahedra) {
        for (const face of [[0, 1, 3], [1, 2, 3], [2, 0, 3]]) {
          add(complex, "polygon", { points: face.map(i => xy[i].join(",")).join(" "), fill: palette[2], opacity: .16 + face[0] * .08 });
        }
      }
      for (const [i, j] of edges) line(complex, ...xy[i], ...xy[j], palette[2], { "stroke-width": 3 });
      xy.forEach(([x, y], i) => { dot(complex, x, y); text(complex, x + 10, y - 8, letters[i], { "font-size": 17 }); });
      text(complex, 180, 284, tetrahedra ? "Interior included; new display coordinates" : "Original square: side 1, diagonal √2", { "text-anchor": "middle", "font-size": 13 });
      clear(barcode, "rips-barcode", "Barcode and current scale", `At epsilon ${scale.toFixed(2)}, ${beta0} H0 intervals and ${beta1} H1 intervals are alive.`);
      const sx = t => 48 + t * 127;
      const bars = [[0, 1], [0, 1], [0, 1], [0, Infinity], [1, Math.SQRT2]];
      [1, Math.SQRT2].forEach(t => line(barcode, sx(t), 43, sx(t), 257, "#cbd5df", { "stroke-dasharray": "4 4", "stroke-width": 1 }));
      bars.forEach(([birth, death], i) => {
        const y = 65 + i * 38, color = i === 4 ? palette[2] : palette[0];
        const end = Number.isFinite(death) ? death : 2.1;
        text(barcode, 15, y + 4, i === 4 ? "H₁" : "H₀", { "font-size": 13 });
        line(barcode, sx(birth), y, sx(end), y, color, { "stroke-width": 4 });
        dot(barcode, sx(birth), y, color, 4);
        if (Number.isFinite(death)) dot(barcode, sx(death), y, "white", 5, { stroke: color, "stroke-width": 2 });
        else { text(barcode, sx(end) + 7, y + 5, "∞"); }
        if (birth <= scale && scale < death) dot(barcode, sx(scale), y, ink, 6, { stroke: "white", "stroke-width": 2 });
      });
      line(barcode, sx(scale), 40, sx(scale), 255, ink, { "stroke-width": 1.5 });
      line(barcode, sx(0), 258, sx(2), 258);
      for (const [t, label, y] of [[0, "0", 278], [1, "1", 278], [Math.SQRT2, "√2", 278], [2, "2", 278]]) text(barcode, sx(t), y, label, { "text-anchor": "middle", "font-size": 13 });
      text(barcode, 180, 305, "Filtration scale ε", { "text-anchor": "middle", "font-size": 13 });
      root.querySelector("[data-status]").textContent = `ε = ${scale.toFixed(2)} · β₀ = ${beta0} · β₁ = ${beta1}. ${description}`;
      root.dataset.state = JSON.stringify({ scale, ...state });
    }
    input.addEventListener("input", render);
    root.querySelectorAll("[data-scale]").forEach(button => button.addEventListener("click", () => { input.value = button.dataset.scale; render(); }));
    render(); root.hidden = false;
  }
  function mapperState(expansion, radius) {
    const intervals = [0, 1, 2].map(i => [Math.max(0, i - expansion), Math.min(3, i + 1 + expansion)]);
    const pullbacks = intervals.map(([lo, hi]) => [0, 1, 2, 3].filter(x => lo <= x && x <= hi));
    const nodes = [], groups = [];
    pullbacks.forEach((members, cover) => {
      const localEdges = [];
      members.forEach((a, i) => members.slice(i + 1).forEach(b => { if (b - a <= radius) localEdges.push([a, b]); }));
      const local = components(members, localEdges);
      groups.push(local);
      local.forEach((members, i) => nodes.push({ members, cover, name: String.fromCharCode(65 + cover) + (local.length > 1 ? String(i + 1) : "") }));
    });
    const edges = [];
    nodes.forEach((a, i) => nodes.slice(i + 1).forEach((b, offset) => {
      const shared = a.members.filter(v => b.members.includes(v));
      if (shared.length) edges.push({ a: i, b: i + 1 + offset, shared });
    }));
    return { intervals, pullbacks, nodes, groups, edges,
      components: components(nodes.map((_, i) => i), edges.map(e => [e.a, e.b])).length,
      memberships: nodes.reduce((n, node) => n + node.members.length, 0) };
  }
  function setupMapper(root) {
    const input = root.querySelector("input"), radiusInput = root.querySelector("select");
    const cover = root.querySelector('[data-view="cover"]'), graph = root.querySelector('[data-view="graph"]');
    const membersText = members => `{${members.map(i => letters[i]).join(",")}}`;
    function render() {
      const expansion = Number(input.value), radius = Number(radiusInput.value);
      const state = mapperState(expansion, radius);
      root.querySelector("output").value = expansion.toFixed(2);
      input.setAttribute("aria-valuetext", `${expansion.toFixed(2)} data units of expansion on each side`);
      clear(cover, "mapper-cover", "Cover and observed memberships", state.intervals.map((range, i) => `Interval ${i+1}: ${range.map(x => x.toFixed(2)).join(" to ")}, observations ${membersText(state.pullbacks[i])}`).join(". "));
      const sx = x => 50 + x * 88;
      letters.forEach((label, i) => { dot(cover, sx(i), 65, ink, 5); text(cover, sx(i), 51, label, { "text-anchor": "middle" }); });
      state.intervals.forEach(([lo, hi], index) => {
        const y = 124 + index * 56, color = palette[index];
        add(cover, "rect", { x: sx(lo), y: y - 12, width: sx(hi) - sx(lo), height: 24, fill: color, opacity: .14 });
        line(cover, sx(lo), y - 14, sx(lo), y + 14, color);
        line(cover, sx(hi), y - 14, sx(hi), y + 14, color);
        text(cover, 15, y + 5, String.fromCharCode(65 + index), { fill: color, "font-weight": 700 });
        state.pullbacks[index].forEach(i => { dot(cover, sx(i), y, color); text(cover, sx(i), y - 20, letters[i], { "text-anchor": "middle", "font-size": 12 }); });
      });
      line(cover, sx(0), 277, sx(3), 277);
      [0, 1, 2, 3].forEach(i => text(cover, sx(i), 295, String(i), { "text-anchor": "middle", "font-size": 13 }));
      text(cover, 180, 317, "Filter value f(x) = x", { "text-anchor": "middle", "font-size": 12 });
      clear(graph, "mapper-graph", "Graph of shared observations", state.edges.map(e => `${state.nodes[e.a].name} to ${state.nodes[e.b].name}, shared ${membersText(e.shared)}`).join(". "));
      // Fixed cover columns and membership rows keep the layout interpretable.
      const xy = state.nodes.map(node => [62 + node.cover * 118,
        radius > 1 ? (node.cover === 1 ? 95 : 205) : 55 + node.members[0] * 67]);
      state.edges.forEach(edge => {
        const [x1, y1] = xy[edge.a], [x2, y2] = xy[edge.b];
        // A–C singleton edges must remain visible above the A–B–C path.
        if (radius < 1 && Math.abs(x2 - x1) > 150) {
          add(graph, "path", { d: `M ${x1} ${y1} Q ${(x1+x2)/2} ${y1-50} ${x2} ${y2}`,
            stroke: gray, "stroke-width": 2, fill: "none" });
        } else line(graph, x1, y1, x2, y2, gray);
        if (radius > 1) text(graph, (x1+x2)/2, (y1+y2)/2 - 9, edge.shared.map(i => letters[i]).join(","), { "text-anchor": "middle", "font-size": 13 });
      });
      state.nodes.forEach((node, i) => {
        const [x, y] = xy[i];
        dot(graph, x, y, palette[node.cover], 16);
        text(graph, x, y + 5, node.name, { fill: "white", "text-anchor": "middle", "font-size": 12, "font-weight": 700 });
        text(graph, x, y + 33, membersText(node.members), { "text-anchor": "middle", "font-size": 12 });
      });
      text(graph, 180, 312, "Positions organize nodes; they are not data distances.", { "text-anchor": "middle", "font-size": 11 });
      const tbody = root.querySelector("tbody"); tbody.replaceChildren();
      state.intervals.forEach((range, i) => {
        const row = document.createElement("tr");
        const values = [`${String.fromCharCode(65+i)}: [${range.map(x => x.toFixed(2)).join(", ")}]`, membersText(state.pullbacks[i]),
          state.nodes.filter(node => node.cover === i).map(node => `${node.name} = ${membersText(node.members)}`).join("; ")];
        values.forEach(value => { const cell = document.createElement("td"); cell.textContent = value; row.append(cell); });
        tbody.append(row);
      });
      const beta1 = state.edges.length - state.nodes.length + state.components;
      root.querySelector("[data-status]").textContent = `${state.nodes.length} nodes · ${state.edges.length} edges · ${state.components} connected ${state.components === 1 ? "component" : "components"} · ${beta1} independent graph ${beta1 === 1 ? "cycle" : "cycles"}. All 4 observations are covered; ${state.memberships} memberships count shared observations more than once.`;
      root.querySelector("[data-interpretation]").textContent = radius < 1 ?
        "The local radius is below the distance 1 between different observations. Every local cluster is a singleton. Edges join repeated copies of the same observation, so the graph has four components. Any triangles made from three copies are filled in the full nerve." : expansion >= 1 ?
        "Observations b and c now belong to all three nodes. The graph gains an A–C edge and has one cycle. In the full nerve, their common membership supplies a filled triangle, so this graph cycle is not a hole in the full nerve." :
        "The nodes contain {a,b}, {b,c}, {c,d}. Shared b and c give a path. The graph stays unchanged until an interval boundary reaches another observation. At δ = 0, the closed intervals already share b and c at their endpoints.";
      root.dataset.state = JSON.stringify({ expansion, radius, ...state, beta1 });
    }
    input.addEventListener("input", render); radiusInput.addEventListener("change", render);
    root.querySelectorAll("[data-expansion]").forEach(button => button.addEventListener("click", () => { input.value = button.dataset.expansion; render(); }));
    render(); root.hidden = false;
  }
  document.querySelectorAll(".teaching-widget").forEach(root => {
    if (root.dataset.initialized) return;
    if (root.dataset.widget === "rips") setupRips(root);
    if (root.dataset.widget === "mapper") setupMapper(root);
    root.dataset.initialized = "true";
  });
})();
