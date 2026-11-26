"use strict";

// Every chapter has outputs; the basin has no chapter page, because the Overview and Data pages present it.
const chapters = Array.from(document.querySelectorAll("template[data-outputs]"), outputsTemplate => {
  const { outputs: id, title, sourceLabel } = outputsTemplate.dataset;
  const template = document.querySelector(`template[data-chapter="${id}"]`);
  return { id, title, sourceLabel, template, templates: template?.content.querySelectorAll("template[data-view]"), outputsTemplate };
});
// The Overview, the Introduction and the pages nested under it; they have no state of their own.
const plainPages = new Map([["overview", { article: document.querySelector("#page article"), title: "Overview" }]]);
for (const { dataset, content } of document.querySelectorAll("template[data-page]")) {
  plainPages.set(dataset.page, { article: content.firstElementChild, title: dataset.title });
}

const kinds = { figure: "Figure", table: "Table", report: "Report", explorer: "Explorer" };
// Topics that document or index results sit after the topics that hold them.
const supportTopics = new Set(["Indicators and metadata", "Reports and supporting files"]);
// Topics such as "Subbasin 101" repeat one context; they collapse into a single topic with a selector.
const repeatedContext = /^(subbasin|sub-basin|location|station|gauge)\s+(\S.*)$/i;
const viewNames = { indicators: "Indicators", surfaces: "Response surfaces", runs: "Simulation runs", results: "Results" };

const main = document.querySelector("main");
const page = document.getElementById("page");
const navigation = document.querySelector(".sidebar");
const status = document.getElementById("status");

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

// Browsers shrink these large figures too coarsely to recognise; redraw thumbnails at the displayed size.
function redrawThumbnail(image) {
  const { clientWidth, clientHeight, naturalWidth, naturalHeight } = image;
  if (!clientWidth || !naturalWidth) return;
  const canvas = element("canvas", "", image.className);
  canvas.width = clientWidth * window.devicePixelRatio;
  canvas.height = clientHeight * window.devicePixelRatio;
  canvas.setAttribute("aria-hidden", "true");
  const scale = Math.max(canvas.width / naturalWidth, canvas.height / naturalHeight);
  const width = canvas.width / scale;
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(image, (naturalWidth - width) / 2, 0, width, canvas.height / scale, 0, 0, canvas.width, canvas.height);
  image.replaceWith(canvas);
}

// Decoding full figures is slow. Thumbnails wait for the large figure and take turns, so that it appears first.
let redrawn = Promise.resolve();
function queueThumbnail(image) {
  redrawn = redrawn
    .then(() => page.querySelector(".figure-main img")?.decode().catch(() => {}))
    .then(() => new Promise(resolve => { setTimeout(resolve); }))
    .then(() => redrawThumbnail(image));
}

document.addEventListener("load", event => {
  if (event.target.matches?.("img.thumb")) queueThumbnail(event.target);
}, true);

const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;

// ---- Products: links, figures, tables --------------------------------------------------------

function productHref(href) {
  // The producer provides an encoded relative path. Parent segments support output overrides.
  if (typeof href !== "string" || !href || /[\\:#?\u0000- ]/.test(href) || href.startsWith("/")) {
    return null;
  }
  return href;
}

function productLink(item, href, className) {
  const link = element("a", item.label, className);
  link.setAttribute("href", href);
  if (item.kind === "figure" && item.caption) link.setAttribute("aria-description", item.caption);
  if (item.kind === "table") {
    const type = href.toLowerCase().endsWith(".tsv") ? "TSV" : "CSV";
    const desktop = typeof window.openCatalogueTable === "function";
    link.textContent = item.label + (desktop ? " · Open " : " · Download ") + type;
    link.download = "";
    if (desktop) link.addEventListener("click", async event => {
      event.preventDefault();
      try {
        await window.openCatalogueTable(href);
      } catch {
        const message = element("span", "Could not open the file. Check its location and default application.", "reason");
        message.setAttribute("role", "alert");
        if (link.isConnected && !link.parentElement.querySelector('[role="alert"]')) link.after(message);
      }
    });
  }
  return link;
}

function figurePreview(item, href) {
  const figure = element("figure");
  const image = element("img");
  image.alt = item.alt || item.label;
  image.loading = "lazy";
  image.src = href;
  const link = productLink(item, href);
  link.replaceChildren(image);
  figure.append(link);
  return figure;
}

function productRow(item) {
  const row = element("li");
  const href = productHref(item.href);
  const className = item.kind === "explorer" ? "product-label explorer" : "product-label";
  row.append(href ? productLink(item, href, className) : element("span", item.label, "product-label"));
  if (item.kind !== "explorer" && item.kind !== "table" && Object.hasOwn(kinds, item.kind)) {
    row.append(element("span", kinds[item.kind], "kind"));
  }
  if (!href) row.append(element("p", item.reason || "Result unavailable", "reason"));
  else if (item.kind !== "figure" && item.caption) row.append(element("p", item.caption, "reason"));
  return row;
}

function productList(...items) {
  const list = element("ul", "", "products");
  list.append(...items.map(productRow));
  return list;
}

function productChoiceName(item, items) {
  let label = item.label;
  if (item.href && items.some(other => other !== item && other.label === label)) {
    label += " · " + item.href.split("/").slice(-2).join("/");
  }
  return item.href ? label : label + " · unavailable";
}

const decimalFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 3, useGrouping: false });
const smallNumberFormat = new Intl.NumberFormat("en", { notation: "scientific", maximumSignificantDigits: 3 });

function numericColumn(header, entries) {
  if (/(^|[_\s])(id|code|name|version|location|member|scenario)([_\s]|$)/i.test(header)) return false;
  const values = entries.filter(value => value && !/^(?:nan|na|null|n\/a)$/i.test(value));
  // Keep zero-padded identifiers and mixed text columns exactly as saved.
  return values.length > 0 && values.every(value => /^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value));
}

function displayNumber(value) {
  if (!/[.e]/i.test(value)) return value;
  const number = Number(value);
  if (!Number.isFinite(number) || Math.abs(number) > Number.MAX_SAFE_INTEGER) return value;
  if (number === 0) return /[1-9]/.test(value.split(/e/i)[0]) ? value : "0";
  return Math.abs(number) < 0.001 ? smallNumberFormat.format(number) : decimalFormat.format(number);
}

function tableView(item) {
  const content = element("div");
  content.append(productList(item));
  if (!item.tablePreview?.length) return content;
  const scroll = element("div", "", "table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", item.label + " preview");
  const table = element("table");
  table.append(element("caption", "Preview: up to 5 rows and 10 columns. The full file keeps the original precision."));
  const [headers, ...rows] = item.tablePreview;
  const numeric = headers.map((header, index) => numericColumn(header, rows.map(row => row[index])));
  const heading = table.createTHead().insertRow();
  for (const [index, header] of headers.entries()) {
    const cell = element("th", header, numeric[index] ? "numeric" : "");
    cell.scope = "col";
    heading.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const [index, value] of values.entries()) {
      const cell = row.insertCell();
      const display = numeric[index] ? displayNumber(value) : value;
      if (numeric[index]) cell.className = "numeric";
      if (display !== value) cell.title = value;
      cell.textContent = display;
    }
  }
  scroll.append(table);
  content.append(scroll);
  return content;
}

// Append a labelled dropdown to `host` when there are several entries, then show the first one.
function pickOne(host, label, entries, nameOf, display) {
  if (entries.length > 1) {
    const field = element("label", "", "field");
    field.append(element("span", label));
    const select = element("select");
    select.setAttribute("aria-label", label);
    entries.forEach((entry, index) => {
      const option = element("option", nameOf(entry));
      option.value = String(index);
      select.append(option);
    });
    select.addEventListener("change", () => {
      display(entries[select.selectedIndex]);
      status.textContent = `${label}: ${nameOf(entries[select.selectedIndex])}`;
    });
    field.append(select);
    host.append(field);
  }
  display(entries[0]);
}

// One card per kind of product; a dropdown above the preview chooses among several.
function showProducts(products, host) {
  for (const [kind, label] of Object.entries(kinds)) {
    const items = products.filter(item => item.kind === kind);
    if (!items.length) continue;
    const card = element("div", "", "panel");
    const target = element("div");
    host.append(card);
    pickOne(card, label, items, item => productChoiceName(item, items), item => {
      const href = productHref(item.href);
      if (kind === "table" && href) target.replaceChildren(tableView(item));
      else if (kind === "figure" && item.preview && href) target.replaceChildren(figurePreview(item, href));
      else target.replaceChildren(productList(item));
    });
    card.append(target);
  }
}

// ---- Catalogue model: chapter -> context nodes (selectors) -> leaf -> topics ------------------

function topicsOf(products) {
  const byName = new Map();
  for (const item of products) {
    const name = item.subsection || "Results";
    if (!byName.has(name)) byName.set(name, []);
    byName.get(name).push(item);
  }
  const topics = [];
  const grouped = new Map();
  for (const [name, items] of byName) {
    const match = repeatedContext.exec(name);
    if (!match) {
      topics.push({ key: name, name, items });
      continue;
    }
    const word = match[1][0].toUpperCase() + match[1].slice(1).toLowerCase();
    if (!grouped.has(word)) {
      const topic = { key: word + "s", name: word + "s", childLabel: word, children: [], items: [] };
      grouped.set(word, topic);
      topics.push(topic);
    }
    const topic = grouped.get(word);
    topic.children.push({ key: match[2], name: match[2], items });
    topic.items.push(...items);
  }
  return [...topics.filter(topic => !supportTopics.has(topic.name)), ...topics.filter(topic => supportTopics.has(topic.name))];
}

function groupName(group) {
  if (group.latestUpdateFailure) return group.label + " · latest update failed";
  if (!group.groups?.length && group.products?.length && group.products.every(item => !item.href)) {
    return group.label + " · unavailable";
  }
  return group.label;
}

function leafNode(group, tag) {
  const products = group.products || [];
  return {
    key: group.label,
    name: groupName(group),
    leaf: {
      tag,
      summary: group.summary,
      failure: group.latestUpdateFailure,
      explorers: products.filter(item => item.kind === "explorer"),
      topics: topicsOf(products.filter(item => item.kind !== "explorer")),
    },
  };
}

// An experiment offers its indicator sets, annual response surfaces and simulation runs as views.
function experimentNode(group) {
  const surfaces = (group.products || []).filter(item => item.kind === "explorer");
  const sets = (group.groups || []).map(set => {
    for (const item of (set.products || []).filter(item => item.kind === "explorer")) {
      surfaces.push({ ...item, label: `${set.label} · ${item.label}` });
    }
    return { ...set, products: (set.products || []).filter(item => item.kind !== "explorer") };
  });
  const own = (group.products || []).filter(item => item.kind !== "explorer");
  const views = [];
  if (own.length) views.push({ ...leafNode({ ...group, products: own }), key: "results", name: viewNames.results });
  if (sets.length) {
    views.push({ key: "indicators", name: viewNames.indicators, childLabel: "Indicator set", children: sets.map(set => leafNode(set, "set")) });
  }
  if (surfaces.length) {
    const summary = "Annual response surfaces for each indicator set, in the response surface explorer.";
    views.push({ key: "surfaces", name: viewNames.surfaces, leaf: { tag: "surface", summary, explorers: surfaces, topics: [] } });
  }
  if (group.runs?.length) {
    views.push({ key: "runs", name: viewNames.runs, childLabel: "Run", children: group.runs.map(run => leafNode(run, "run")) });
  }
  return { key: group.label, name: groupName(group), childLabel: "View", tabs: true, hideSingle: true, children: views };
}

function buildTree(chapter, groups) {
  const children = groups.map(group => (group.groups?.length || group.runs?.length ? experimentNode(group) : leafNode(group)));
  return { childLabel: chapter.sourceLabel, children: uniqueKeys(children) };
}

function uniqueKeys(nodes) {
  const seen = new Set();
  for (const node of nodes) {
    let key = node.key;
    for (let n = 2; seen.has(key); n += 1) key = `${node.key} (${n})`;
    seen.add(key);
    node.key = key;
    if (node.children) uniqueKeys(node.children);
  }
  return nodes;
}

function leavesOf(node, keys = []) {
  if (!node.children) return [{ keys, leaf: node.leaf }];
  return node.children.flatMap(child => leavesOf(child, [...keys, child.key]));
}

// Follow the requested keys, falling back to the first child at each level.
function resolve(root, keys) {
  const chain = [];
  const chosen = [];
  let node = root;
  while (node.children) {
    const child = node.children.find(entry => entry.key === keys[chosen.length]) || node.children[0];
    chain.push({ parent: node, child });
    chosen.push(child.key);
    node = child;
  }
  return { chain, keys: chosen, leaf: node.leaf };
}

// ---- Routing ------------------------------------------------------------------------------------
// #overview, #introduction, #data, #workflows, #models
// #<chapter>?view=<group>&figure=<title>&variant=<name>
// #all-outputs[/<chapter>[/<context>...]][?topic=<topic>&location=<item>]

const OUTPUTS = "all-outputs";

function parseHash() {
  const [path, query = ""] = location.hash.slice(1).split("?");
  const segments = path.split("/").filter(Boolean).map(segment => {
    try { return decodeURIComponent(segment); } catch { return segment; }
  });
  return { id: segments[0] || "overview", keys: segments.slice(1), params: new URLSearchParams(query) };
}

function formatHash(segments, entries) {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(entries)) if (value !== null && value !== undefined) params.set(name, value);
  const query = params.toString();
  return "#" + segments.map(encodeURIComponent).join("/") + (query ? "?" + query : "");
}

const outputsHash = ({ id, keys = [], topic = null, location: place = null }) =>
  formatHash([OUTPUTS, id, ...keys], { topic, location: place || null });

function syncUrl(next, userSelection = false) {
  if (location.hash === next) return;
  if (userSelection) history.pushState(null, "", next);
  else history.replaceState(null, "", next);
}

// ---- Chapter pages: one view, one large figure ---------------------------------------------------

let open = null;   // the open chapter: { chapter, article, view, figure, wanted }; `wanted` is the last chosen variant

// Links carry names, not positions, so that they survive a regenerated catalogue.
const nameViews = views => {
  for (const view of uniqueKeys(views)) {
    for (const figure of view.figures) {
      figure.key = figure.title;
      for (const variant of figure.variants) variant.key = variant.name || variant.label;
      uniqueKeys(figure.variants);
    }
    uniqueKeys(view.figures);
  }
  return views;
};

const byKey = (entries, key) => Math.max(0, entries.findIndex(entry => entry.key === key));
const variantOf = (figure, wanted) => figure.variants[byKey(figure.variants, wanted)];
const figureName = (figure, variant) => variant.name ? `${figure.title}, ${variant.name}` : figure.title;

function chapterHash(chapter, view, figure, wanted) {
  return formatHash([chapter.id], {
    view: chapter.views.length > 1 ? view.key : null,
    figure: view.figures.length > 1 ? figure.key : null,
    variant: figure && figure.variants.length > 1 ? variantOf(figure, wanted).key : null,
  });
}

const openState = () => {
  const view = open.chapter.views[open.view];
  return { view, figure: view.figures[open.figure] };
};

function openChapter(chapter) {
  const article = chapter.template.content.querySelector("article").cloneNode(true);
  open = { chapter, article, view: -1, figure: -1, wanted: null };
  article.querySelector(".controls")?.addEventListener("change", event => {
    const { name, value } = event.target;
    const { view, figure } = openState();
    if (name === "view") return choose({ view: chapter.views[Number(value)].key, figure: figure?.key });
    choose({ view: view.key, figure: figure.key, variant: figure.variants[Number(value)].key });
  });
}

// Show the named view, figure and variant; a missing or stale name means the first one.
function select({ view: viewKey, figure: figureKey, variant }) {
  const { chapter, article } = open;
  if (!chapter.views.length) return;
  const view = byKey(chapter.views, viewKey);
  if (variant) open.wanted = variant;
  if (view !== open.view) {
    open.view = view;
    showView(article.querySelector(".view"), chapter.templates[view], chapter.views[view]);
  }
  open.figure = chapter.views[view].figures.length ? byKey(chapter.views[view].figures, figureKey) : -1;
  setControl(article, "view", view);
  if (open.figure >= 0) showFigure();
}

function choose(names) {
  select(names);
  const { view, figure } = openState();
  syncUrl(chapterHash(open.chapter, view, figure, open.wanted), true);
  status.textContent = figure ? `${view.name}: ${figureName(figure, variantOf(figure, open.wanted))}` : view.name;
}

function setControl(root, name, position) {
  for (const control of root.querySelectorAll(`[name="${name}"]`)) {
    if (control.type === "radio") control.checked = Number(control.value) === position;
    else control.value = String(position);
  }
}

function showView(host, template, view) {
  host.replaceChildren(template.content.cloneNode(true));
  host.querySelector(".key-table")?.append(tableView({ ...view.table, kind: "table" }));
  const button = host.querySelector(".enlarge");
  if (!button) return;
  button.addEventListener("click", () => {
    const { chapter } = open;
    enlarge(view.figures, open.figure, open.wanted, button, index => {
      if (open?.chapter === chapter && index !== open.figure) choose({ view: view.key, figure: view.figures[index].key });
    });
  });
  const image = button.querySelector("img");
  const missing = host.querySelector(".figure-missing");
  const hint = host.querySelector(".hint");
  const loaded = found => {
    button.hidden = hint.hidden = !found;
    missing.hidden = found;
  };
  image.addEventListener("load", () => loaded(true));
  image.addEventListener("error", () => loaded(false));
}

function showFigure() {
  const { chapter, article } = open;
  const { view, figure } = openState();
  const variant = variantOf(figure, open.wanted);
  const button = article.querySelector(".enlarge");
  article.querySelector(".figure-missing a").href = variant.href;
  button.setAttribute("aria-label", `Enlarge figure: ${figureName(figure, variant)}`);
  button.querySelector("img").src = variant.href;
  article.querySelector(".figure-title").textContent = figure.title;
  const label = article.querySelector(".figure-label");
  label.textContent = variant.label;
  label.hidden = variant.label.toLowerCase() === figure.title.toLowerCase();
  const caption = article.querySelector(".figure-caption");
  caption.textContent = variant.caption || "";
  caption.hidden = !variant.caption;
  article.querySelectorAll(".film a").forEach((link, index) => {
    link.href = chapterHash(chapter, view, view.figures[index], open.wanted);
    if (index === open.figure) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  const shown = `${open.view}-${open.figure}`;
  for (const holder of article.querySelectorAll("[data-variants]")) holder.hidden = holder.dataset.variants !== shown;
  setControl(article, `variant-${shown}`, figure.variants.indexOf(variant));
}

function showChapter(chapter, { params }) {
  if (open?.chapter !== chapter) openChapter(chapter);
  select({ view: params.get("view"), figure: params.get("figure"), variant: params.get("variant") });
  if (chapter.views.length) {
    const { view, figure } = openState();
    syncUrl(chapterHash(chapter, view, figure, open.wanted));
  }
  return { article: open.article, title: chapter.title };
}

// ---- Enlarged figure ----------------------------------------------------------------------------

const dialog = document.getElementById("enlarged");
let enlarged = null;   // { figures, index, wanted, opener, done }

function enlarge(figures, index, wanted, opener, done) {
  enlarged = { figures, index, wanted, opener, done };
  for (const name of ["previous", "next"]) dialog.querySelector(`[data-enlarged="${name}"]`).hidden = figures.length < 2;
  drawEnlarged();
  dialog.showModal();
}

function drawEnlarged() {
  const { figures, index, wanted } = enlarged;
  const figure = figures[index];
  const variant = variantOf(figure, wanted);
  dialog.querySelector("h2").textContent = figureName(figure, variant);
  dialog.querySelector(".enlarged-count").textContent = figures.length > 1 ? `${index + 1} of ${figures.length}` : "";
  dialog.querySelector(".enlarged-file").href = variant.href;
  dialog.querySelector(".enlarged-caption").textContent = variant.caption || variant.label;
  const image = dialog.querySelector("img");
  image.src = variant.href;
  image.alt = variant.label;
}

function step(change) {
  enlarged.index = (enlarged.index + change + enlarged.figures.length) % enlarged.figures.length;
  drawEnlarged();
}

// Leaving the page for another route drops the enlarged figure without choosing it.
function dismissEnlarged() {
  enlarged = null;
  if (dialog.open) dialog.close();
}

// The close event is queued and can arrive late, so closing keeps the chosen figure at once.
function closeEnlarged() {
  if (!enlarged) return;
  const { index, opener, done } = enlarged;
  enlarged = null;
  dialog.close();
  done?.(index);
  opener.focus({ preventScroll: true });
}

dialog.addEventListener("close", () => {
  if (dialog.open) return;   // a late event after the next figure opened
  closeEnlarged();
  dialog.querySelector("img").removeAttribute("src");
});
dialog.addEventListener("click", event => {
  const action = event.target.closest("[data-enlarged]")?.dataset.enlarged;
  if (action === "close") closeEnlarged();
  else if (action) step(action === "next" ? 1 : -1);
});
dialog.addEventListener("keydown", event => {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    step(event.key === "ArrowRight" ? 1 : -1);
  } else if (event.key === "Escape") {
    event.preventDefault();
    closeEnlarged();
  } else if (event.key === "Tab") {
    // Keep the focus inside, instead of letting it reach the browser's own controls.
    const stops = [...dialog.querySelectorAll("a, button")].filter(stop => !stop.hidden);
    const edge = event.shiftKey ? stops[0] : stops[stops.length - 1];
    if (document.activeElement !== edge) return;
    event.preventDefault();
    stops[event.shiftKey ? stops.length - 1 : 0].focus();
  }
});

// ---- All outputs: the exhaustive browser ---------------------------------------------------------

let outputs = null;       // the article and its index, built on first use
let browse = null;        // the open selection: { id, keys, topic, location }
let pendingFocus = null;

function navigate(route, focusId) {
  pendingFocus = focusId || null;
  const next = outputsHash(route);
  if (location.hash === next) show(parseHash());
  else location.hash = next;
}

function contextControls(chapter, resolved, picker) {
  resolved.chain.forEach(({ parent, child }, level) => {
    const count = parent.children.length;
    if (count < 2 && parent.hideSingle) return;
    const label = parent.childLabel;
    const controlId = `control-${level}`;
    if (count < 2) {
      const field = element("div", "", "field fixed");
      field.append(element("span", label), element("strong", child.name));
      picker.append(field);
    } else if (parent.tabs) {
      const field = element("div", "", "field wide");
      const tabs = element("div", "", "picker-tabs");
      field.append(element("span", label), tabs);
      tabs.setAttribute("role", "group");
      tabs.setAttribute("aria-label", label);
      parent.children.forEach((entry, index) => {
        const link = element("a", entry.name);
        link.id = `${controlId}-${index}`;
        link.href = outputsHash({ id: chapter.id, keys: [...resolved.keys.slice(0, level), entry.key] });
        if (entry === child) link.setAttribute("aria-current", "true");
        link.addEventListener("click", () => { pendingFocus = link.id; });
        tabs.append(link);
      });
      picker.append(field);
    } else {
      const field = element("label", "", "field");
      field.append(element("span", label));
      const select = element("select");
      select.id = controlId;
      select.setAttribute("aria-label", label);
      for (const entry of parent.children) {
        const option = element("option", entry.name);
        option.value = entry.key;
        option.selected = entry === child;
        select.append(option);
      }
      select.addEventListener("change", () => navigate(
        { id: chapter.id, keys: [...resolved.keys.slice(0, level), select.value], topic: browse.topic },
        controlId,
      ));
      field.append(select);
      picker.append(field);
    }
  });
}

function fillTopic(topic, panel) {
  panel.replaceChildren();
  if (!topic.children) return showProducts(topic.items, panel);
  const holder = element("div");
  const showChild = child => {
    holder.replaceChildren();
    showProducts(child.items, holder);
  };
  const chosen = topic.children.find(child => child.key === browse.location) || topic.children[0];
  if (topic.children.length > 1) {
    const field = element("label", "", "field");
    field.append(element("span", topic.childLabel));
    const select = element("select");
    select.setAttribute("aria-label", topic.childLabel);
    for (const child of topic.children) {
      const option = element("option", child.name);
      option.value = child.key;
      option.selected = child === chosen;
      select.append(option);
    }
    select.addEventListener("change", () => {
      browse.location = select.value;
      showChild(topic.children.find(child => child.key === select.value));
      syncUrl(outputsHash(browse), true);
      status.textContent = `${topic.childLabel}: ${select.value}`;
    });
    field.append(select);
    panel.append(field);
  }
  showChild(chosen);
  panel.append(holder);
}

function topicList(leaf, requested) {
  const list = element("div", "", "topics");
  const sections = leaf.topics.map((topic, index) => {
    const head = element("h3", "", "topic-head");
    const button = element("button");
    button.type = "button";
    button.append(element("span", topic.name, "topic-name"));
    const counts = [];
    for (const kind of ["figure", "table"]) {
      const count = new Set(topic.items.filter(item => item.kind === kind && item.href).map(item => item.href)).size;
      if (count) counts.push(plural(count, kind, kind + "s"));
    }
    if (counts.length) button.append(element("span", counts.join(" · "), "topic-counts"));
    const panel = element("div", "", "topic-panel");
    panel.id = `topic-${index}`;
    panel.setAttribute("role", "region");
    panel.setAttribute("aria-labelledby", `topic-button-${index}`);
    panel.hidden = true;
    button.id = `topic-button-${index}`;
    button.setAttribute("aria-controls", panel.id);
    button.setAttribute("aria-expanded", "false");
    head.append(button);
    list.append(head, panel);
    return { topic, head, button, panel };
  });
  function setOpen(entry, open) {
    entry.button.setAttribute("aria-expanded", String(open));
    entry.panel.hidden = !open;
    if (open) fillTopic(entry.topic, entry.panel);
    else entry.panel.replaceChildren();   // closed topics hold no images or tables
  }
  for (const entry of sections) {
    entry.button.addEventListener("click", () => {
      const opening = entry.button.getAttribute("aria-expanded") !== "true";
      browse.topic = opening ? entry.topic.name : "";
      browse.location = null;
      sections.forEach(other => setOpen(other, opening && other === entry));
      syncUrl(outputsHash(browse), true);
    });
  }
  // topic=null opens the first topic; topic="" keeps every topic closed.
  const wanted = requested === null ? leaf.topics[0]?.name : requested;
  const initial = sections.find(entry => entry.topic.name === wanted) || (requested === "" ? null : sections[0]);
  browse.topic = initial ? initial.topic.name : leaf.topics.length ? "" : null;
  if (initial) setOpen(initial, true);
  return { list, initial };
}

function chapterOutputs(chapter, route) {
  const section = chapter.outputsTemplate.content.firstElementChild.cloneNode(true);
  const root = chapter.tree;
  if (!root.children.length) return { section };
  const resolved = resolve(root, route.keys.slice(1));
  browse = { id: chapter.id, keys: resolved.keys, topic: null, location: route.params.get("location") };
  const picker = element("div", "", "picker");
  picker.setAttribute("role", "group");
  picker.setAttribute("aria-label", `${chapter.title} selection`);
  contextControls(chapter, resolved, picker);
  const stage = element("div", "", "stage");
  const { leaf } = resolved;
  if (leaf.summary) stage.append(element("p", leaf.summary, "meta"));
  if (leaf.failure) {
    const notice = element("p", "", "notice");
    notice.append(element("strong", "Latest update failed"), " · ", leaf.failure);
    stage.append(notice);
  }
  if (leaf.explorers.length) {
    const card = element("div", "", "panel");
    card.append(productList(...leaf.explorers));
    stage.append(card);
  }
  let opened = null;
  if (leaf.topics.length) {
    const topics = topicList(leaf, route.params.get("topic"));
    stage.append(topics.list);
    opened = topics.initial;
  } else if (!leaf.explorers.length) section.querySelector(".empty").hidden = false;
  if (picker.childElementCount) section.append(picker);
  section.append(stage);
  return { section, opened };
}

// Topic links for the index, grouped by what they open; each opens the first context that owns the topic.
function entryGroups(chapter, leaves) {
  const groups = new Map();
  const headings = { set: "Indicators by variable", run: "Simulation runs", surface: "Response surfaces" };
  for (const { keys, leaf } of leaves) {
    const heading = headings[leaf.tag] || "";
    if (!groups.has(heading)) groups.set(heading, new Map());
    const links = groups.get(heading);
    const entries = leaf.topics.length
      ? leaf.topics.map(topic => [topic.name, { id: chapter.id, keys, topic: topic.name }])
      : leaf.explorers.length ? [["Response surface explorer", { id: chapter.id, keys }]] : [];
    for (const [name, route] of entries) if (!links.has(name)) links.set(name, route);
  }
  return groups;
}

function addTopicLinks(host, chapter) {
  for (const [name, links] of entryGroups(chapter, leavesOf(chapter.tree))) {
    const group = element("div", "", "entry-group");
    if (name) group.append(element("span", name));
    const chips = element("ul", "", "chips");
    for (const [label, route] of links) {
      const item = element("li");
      const anchor = element("a", label);
      anchor.href = outputsHash(route);
      item.append(anchor);
      chips.append(item);
    }
    group.append(chips);
    host.append(group);
  }
}

function showOutputs(route) {
  if (!outputs) {
    const article = document.getElementById("outputs-page").content.firstElementChild.cloneNode(true);
    outputs = { article, body: article.querySelector(".outputs-body"), index: article.querySelector(".contents") };
    for (const chapter of chapters) {
      if (chapter.tree.children.length) addTopicLinks(outputs.index.querySelector(`[data-id="${chapter.id}"]`), chapter);
    }
    article.querySelector(".chooser").addEventListener("click", event => {
      pendingFocus = event.target.closest("a")?.id || null;
    });
  }
  const chapter = chapters.find(entry => entry.id === route.keys[0]);
  const { section = outputs.index, opened } = chapter ? chapterOutputs(chapter, route) : {};
  outputs.body.replaceChildren(section);
  for (const link of outputs.article.querySelectorAll(".chooser a")) {
    if (link.id === `outputs-${chapter ? chapter.id : "index"}`) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  if (browse) syncUrl(outputsHash(browse));
  return {
    article: outputs.article,
    title: chapter ? `All outputs, ${chapter.title}` : "All outputs",
    part: chapter?.id,
    heading: chapter ? section.querySelector("h2") : undefined,
    opened: route.params.get("topic") ? opened : null,
  };
}

// ---- Page rendering -----------------------------------------------------------------------------

let projectName = "";
let lastPage = null;

function show(route, initial = false) {
  dismissEnlarged();
  browse = null;
  const chapter = chapters.find(entry => entry.template && entry.id === route.id);
  const id = chapter || route.id === OUTPUTS || plainPages.has(route.id) ? route.id : "overview";
  if (open && open.chapter !== chapter) open = null;
  const shown = chapter ? showChapter(chapter, route)
    : id === OUTPUTS ? showOutputs(route) : plainPages.get(id);
  const { article, title, opened } = shown;
  const current = [id, shown.part].join("/");
  const changed = initial || current !== lastPage;
  lastPage = current;
  if (page.firstElementChild !== article) page.replaceChildren(article);
  // Images that loaded before this page was shown fire no further event.
  for (const image of article.querySelectorAll("img.thumb")) if (image.complete) queueThumbnail(image);
  for (const link of navigation.querySelectorAll("a")) {
    if (link.dataset.id === id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${title} | ${projectName} | BlueEarth CST`;
  if (changed) status.textContent = title;
  // Keep the current entry visible when the list itself scrolls.
  const active = navigation.querySelector('[aria-current="page"]');
  if (active && navigation.scrollHeight > navigation.clientHeight) {
    navigation.scrollTop = active.offsetTop - (navigation.clientHeight - active.offsetHeight) / 2;
  }
  const focusTarget = pendingFocus && document.getElementById(pendingFocus);
  pendingFocus = null;
  if (focusTarget) focusTarget.focus({ preventScroll: true });
  else if (changed) {
    if (opened) {
      // The sticky selectors would otherwise cover the topic.
      opened.head.style.scrollMarginTop = `${article.querySelector(".picker").offsetHeight}px`;
      opened.head.scrollIntoView();
    } else window.scrollTo(0, 0);
    if (!initial) (shown.heading || article.querySelector("h1")).focus({ preventScroll: true });
  }
}

function renderViewer(data, views) {
  if (data.version !== 1 || typeof data.project !== "string" || !data.sections) {
    throw new Error("Unsupported project viewer data");
  }
  projectName = data.project;
  for (const chapter of chapters) {
    const groups = data.sections[chapter.id];
    if (!Array.isArray(groups)) throw new Error("Expected a list of result groups");
    chapter.tree = buildTree(chapter, groups);
    chapter.views = nameViews(views[chapter.id]);
  }
  const maps = chapters.find(chapter => !chapter.template).views.flatMap(view => view.figures);
  for (const { article } of plainPages.values()) {
    const buttons = [...article.querySelectorAll(".enlarge")];
    const figures = buttons.map(button => maps[Number(button.dataset.figure)]);
    buttons.forEach((button, index) => {
      button.addEventListener("click", () => enlarge(figures, index, null, button));
    });
  }
  // A local page cannot look into another one, so the embedded explorer reports its height itself.
  window.addEventListener("message", event => {
    const frame = page.querySelector(".embedded-explorer iframe");
    const height = event.data?.explorerHeight;
    if (frame && event.source === frame.contentWindow && height > 0) frame.style.height = `${Math.ceil(height) + 2}px`;
  });
  // The skip link moves focus without adding a history entry or changing the route.
  document.querySelector(".skip").addEventListener("click", event => {
    event.preventDefault();
    main.focus();
  });
  window.addEventListener("hashchange", () => {
    if (location.hash !== "#results") show(parseHash());
  });
  show(parseHash(), true);
}

try {
  const embedded = id => JSON.parse(document.getElementById(id).textContent);
  renderViewer(embedded("project-viewer-data"), embedded("project-viewer-views"));
} catch (error) {
  page.append(element("p", "Project results could not be loaded. Build the catalogue again with scripts/view_results.py.", "error"));
  console.error(error);
}
