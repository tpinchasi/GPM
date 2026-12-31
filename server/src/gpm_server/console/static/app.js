"use strict";
/* The GPM console.
 *
 * One more client of the control API: every button here is a call the `pool` CLI can also
 * make. No framework and no build step — the whole page is this file, index.html,
 * console.css and provider-icons.js (the providers' marks, as data), served by the supervisor.
 *
 * The admin key goes out as an Authorization header on each call, never in a URL or a cookie.
 * It is kept for this tab (sessionStorage: a reload keeps it, closing the tab forgets it), or —
 * when the operator ticks "Keep me signed in" — for this browser until Sign out (localStorage).
 * The page's Content-Security-Policy lets no script run here but the console's own (D137).
 */

let ADMIN_KEY = null;
const state = { status: null, events: [], lastEventId: 0, config: null, screen: "overview" };

// --- the API ---

async function call(method, path, body) {
  const response = await fetch(path, {
    method,
    headers: {
      Authorization: `Bearer ${ADMIN_KEY}`,
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let payload = null;
  try { payload = await response.json(); } catch { /* some answers have no body */ }
  if (!response.ok) {
    const detail = payload?.detail || payload?.error || `${response.status}`;
    const failure = new Error(detail);
    failure.status = response.status;
    failure.code = payload?.error;  // the pool's own name for what went wrong, where it gives one
    if (payload?.changes) failure.changes = payload.changes;  // a refused plan explains itself
    failure.body = payload;
    throw failure;
  }
  return payload;
}

const api = {
  status: () => call("GET", "/pool/status"),
  events: (limit = 100) => call("GET", `/pool/events?limit=${limit}`),
  leases: () => call("GET", "/pool/leases"),
  plan: () => call("GET", "/pool/plan"),
  account: () => call("GET", "/pool/account"),
  // The server searches only when asked to, by name (D120, D122); without it, the settings.
  // What to search narrows by the market's chips: which providers, which kinds (providers.md §7.2).
  market: (hours = 4, policy, search = true) => {
    const narrow = `&kinds=${marketView.kinds}` + (marketView.connections
      ? `&connections=${[...marketView.connections].map(encodeURIComponent).join(",")}` : "");
    return policy
      ? call("POST", `/pool/market/preview?hours=${hours}${narrow}&search=true`, policy)
      : call("GET", `/pool/market/preview?hours=${hours}${narrow}&search=${search ? "true" : "false"}`);
  },
  openLease: (body) => call("POST", "/pool/leases", body),
  closeLease: (id) => call("DELETE", `/pool/leases/${id}`),
  tightenLease: (id, body) => call("PATCH", `/pool/leases/${id}`, body),
  prepare: (body) => call("POST", "/pool/hosts/prepare", body),
  hostAction: (id, action) => call("POST", `/pool/hosts/${id}/${action}`),
  // Trained models (S15, D178–D182).
  inspectModel: (source) => call("POST", "/pool/models/inspect", source),
  testModel: (build, rented = false) => call("POST", "/pool/models/test", { build, rented }),
  clearFailedImage: (image) => call("DELETE", `/pool/containers/failed-images?image=${encodeURIComponent(image)}`),
  addTrained: (body) => call("POST", "/pool/models/trained", body),
  setContainers: (enabled, confirm) => call("PATCH", "/pool/containers", { enabled, confirm }),
  // Logins to private registries, for rented container hosts (D183): never answered back.
  registryLogins: () => call("GET", "/pool/containers/registry-logins"),
  saveRegistryLogin: (body) => call("PUT", "/pool/containers/registry-logins", body),
  removeRegistryLogin: (registry) => call("DELETE", `/pool/containers/registry-logins/${encodeURIComponent(registry)}`),
  // The model hub's tokens (D182, D184): whether each is saved, never a token; a token goes out once.
  hubTokens: () => call("GET", "/pool/models/hub-credential"),
  saveHubToken: (role, token) => call("PUT", "/pool/models/hub-credential", { [`${role}_token`]: token }),
  removeHubToken: (role) => call("DELETE", `/pool/models/hub-credential?role=${encodeURIComponent(role)}`),
  // A file goes as itself, not as JSON: the pool keeps it by its own hash.
  uploadModel: async (file) => {
    const response = await fetch("/pool/models/uploads", {
      method: "POST", headers: { Authorization: `Bearer ${ADMIN_KEY}` }, body: file,
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) throw new Error(payload?.detail || payload?.error || `${response.status}`);
    return payload;
  },
  down: () => call("POST", "/pool/down"),
  getConfig: () => call("GET", "/pool/config"),
  validateConfig: (text) => call("POST", "/pool/config/validate", { text }),
  planConfig: (text) => call("POST", "/pool/config/plan", { text }),
  applyConfig: (text, version, confirm) => call("PUT", "/pool/config", { text, version, ...(confirm ? { confirm } : {}) }),
  configHistory: () => call("GET", "/pool/config/history"),
  rollbackConfig: (version, confirm) => call("POST", "/pool/config/rollback", { version, ...(confirm ? { confirm } : {}) }),
  testHost: (host) => call("POST", "/pool/hosts/test", host),
  hostDetail: (id) => call("GET", `/pool/hosts/${encodeURIComponent(id)}`),
  setSearch: (body) => call("PATCH", "/pool/config/rented", body),
  setEngine: (body) => call("PATCH", "/pool/config/engine", body),
  modelSize: (repo) => call("GET", `/pool/models/size?${new URLSearchParams({ repo })}`),
  searchModels: (q) => call("GET", `/pool/models/search?${new URLSearchParams({ q })}`),
  refreshDirectory: () => call("POST", "/pool/directory/refresh"),
  setHostService: (id, disabled) => call("PATCH", `/pool/config/hosts/${encodeURIComponent(id)}`, { disabled }),
  hostModels: (id) => call("GET", `/pool/config/hosts/${encodeURIComponent(id)}/models`),
  setHostModels: (id, body) => call("PUT", `/pool/config/hosts/${encodeURIComponent(id)}/models`, body),
  removeHost: (id, confirm) => call("DELETE", `/pool/config/hosts/${encodeURIComponent(id)}`, confirm === undefined ? {} : { confirm }),
  restartEngine: (hostId, applySettings) =>
    call("POST", `/pool/hosts/${hostId}/engine/restart`, { confirm: hostId, apply_settings: applySettings }),
  switchEngine: (hostId, what) => call("POST", `/pool/hosts/${hostId}/engine/${what}`, { confirm: hostId }),
  deleteModel: (hostId, tag) => call("POST", `/pool/hosts/${hostId}/models/delete`, { tag, confirm: tag }),
  workloads: () => call("GET", "/pool/workloads"),
  spending: () => call("GET", "/pool/spending"),
  fundsRestored: (id) => call("POST", `/pool/hosts/${encodeURIComponent(id)}/funds-restored`),
  planWorkload: (body) => call("POST", "/pool/workloads/plan", body),
  createWorkload: (body) => call("POST", "/pool/workloads", body),
  extendWorkload: (name, body) => call("POST", `/pool/workloads/${encodeURIComponent(name)}/extend`, body),
  endWorkload: (name) => call("POST", `/pool/workloads/${encodeURIComponent(name)}/end`),
  rotateWorkloadKey: (name) => call("POST", `/pool/workloads/${encodeURIComponent(name)}/keys`),
  setWorkloadPolicy: (name, body) => call("POST", `/pool/workloads/${encodeURIComponent(name)}/policy`, body),
  // The plan chat (D204): asked, read back once, or cancelled.
  askPlanChat: (body) => call("POST", "/pool/workloads/plan-assistant", body),
  readPlanChat: (id) => call("GET", `/pool/workloads/plan-assistant/${encodeURIComponent(id)}`),
  cancelPlanChat: (id) => call("DELETE", `/pool/workloads/plan-assistant/${encodeURIComponent(id)}`),
  // Named app keys for the shared pool (D193): a key shown once, only its hash kept.
  apps: () => call("GET", "/pool/apps"),
  createAppKey: (app) => call("POST", "/pool/apps", { app }),
  revokeApp: (app) => call("DELETE", `/pool/apps/${encodeURIComponent(app)}`),
  revokeAppKey: (app, keyId) => call("DELETE", `/pool/apps/${encodeURIComponent(app)}/keys/${encodeURIComponent(keyId)}`),
  stats: (query) => call("GET", `/pool/stats?${new URLSearchParams(query)}`),
  provisioners: () => call("GET", "/pool/provisioners"),
  createProvisioner: (body) => call("POST", "/pool/provisioners", body),
  revokeProvisioner: (name, end) => call("DELETE", `/pool/provisioners/${encodeURIComponent(name)}?end_workloads=${end ? "true" : "false"}`),
  // Provider accounts (D130, D134-D136). A credential goes out once, in a body, and never comes back.
  providers: (fresh = false) => call("GET", `/pool/providers${fresh ? "?fresh=true" : ""}`),
  plugin: (type) => call("GET", `/pool/providers/plugins/${encodeURIComponent(type)}`),
  testProvider: (body) => call("POST", "/pool/providers/test", body),
  addProvider: (body) => call("POST", "/pool/providers", body),
  changeProvider: (name, body) => call("PATCH", `/pool/providers/${encodeURIComponent(name)}`, body),
  removeProvider: (name, confirm) => call("DELETE", `/pool/providers/${encodeURIComponent(name)}`, confirm === undefined ? {} : { confirm }),
  setCredential: (name, credential) => call("PUT", `/pool/providers/${encodeURIComponent(name)}/credential`, { credential }),
  removeCredential: (name) => call("DELETE", `/pool/providers/${encodeURIComponent(name)}/credential`),
  // Hosted model APIs (S13, D171). A key goes out once, in a body, and never comes back.
  hosted: () => call("GET", "/pool/hosted"),
  testHosted: (body) => call("POST", "/pool/hosted/test", body),
  addHosted: (body) => call("POST", "/pool/hosted", body),
  changeHosted: (id, body) => call("PATCH", `/pool/hosted/${encodeURIComponent(id)}`, body),
  removeHosted: (id, confirm) => call("DELETE", `/pool/hosted/${encodeURIComponent(id)}`, confirm === undefined ? {} : { confirm }),
  setHostedKey: (id, credential) => call("PUT", `/pool/hosted/${encodeURIComponent(id)}/credential`, { credential }),
  removeHostedKey: (id) => call("DELETE", `/pool/hosted/${encodeURIComponent(id)}/credential`),
  setHostedBudget: (body) => call("PATCH", "/pool/hosted-budget", body),
  // What is left in each provider account (D188): read from the provider, or typed and counted down.
  balances: () => call("GET", "/pool/balances"),
  readBalances: (account) => call("POST", "/pool/balances/read", account ? { account } : {}),
  setBalance: (kind, id, usd) => call("PUT", `/pool/balances/${kind}/${encodeURIComponent(id)}`, { usd }),
  clearBalance: (kind, id) => call("DELETE", `/pool/balances/${kind}/${encodeURIComponent(id)}`),
  // Voices apps registered (S24, D254): listed without a name or a sample, removed by id.
  voices: (includeDeleted) => call("GET", `/pool/voices?include_deleted=${includeDeleted ? "true" : "false"}`),
  removeVoice: (id) => call("DELETE", `/pool/voices/${encodeURIComponent(id)}`),
  // Video jobs and the clips kept for them (S25, D259): never a prompt, a picture or a clip.
  videos: () => call("GET", "/pool/videos"),
  removeVideo: (id) => call("DELETE", `/pool/videos/${encodeURIComponent(id)}`),
  // Renting, set up once an account is in (S14, D172).
  renting: () => call("GET", "/pool/renting"),
  setUpRenting: (body) => call("POST", "/pool/renting/setup", body),
};

// --- small helpers ---

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  return fill(node, ...children);
};
// Appends what is there and skips null, undefined and false — a node's own append() and
// replaceChildren() would write "null" on the page for a part left out.
function fill(node, ...children) {
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}
// What a node holds, replaced: as replaceChildren(), but a part left out is skipped, as in el().
function refill(node, ...children) {
  node.replaceChildren();
  return fill(node, ...children);
}
const money = (n) => (n === null || n === undefined ? "—" : `$${Number(n).toFixed(4)}`);
const rate = (n) => (n === null || n === undefined ? "—" : `$${Number(n).toFixed(3)}/h`);
const clock = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString() : "—");
const pill = (text, kind) => el("span", { class: `pill ${kind || text || ""}` }, text ?? "—");

// Following one host while it is prepared: its own timeline, what its engine holds right now,
// and how far each download has got. Assembling this by hand from three places is what an
// operator otherwise does while a host sits at "preparing" with nothing to look at.
const hostLink = (id) =>
  el("a", { href: "#", class: "mono", onclick: (e) => { e.preventDefault(); openHost(id); } }, id);

const hostWatch = { id: null, timer: null };

function openHost(id) {
  const dialog = document.getElementById("host-dialog");
  hostWatch.id = id;
  document.getElementById("host-dialog-title").textContent = id;
  refill(document.getElementById("host-dialog-body"), el("p", { class: "muted" }, "Loading…"));
  if (!dialog.open) dialog.showModal();
  document.getElementById("host-dialog-close").onclick = () => closeHost();
  dialog.addEventListener("close", closeHost, { once: true });
  drawHost();
  clearInterval(hostWatch.timer);
  // While a host is being prepared its state changes every few seconds; this is the one view
  // worth following closely, and it is the operator's own machine or their rented one.
  hostWatch.timer = setInterval(drawHost, 3000);
}

function closeHost() {
  clearInterval(hostWatch.timer);
  hostWatch.timer = null;
  hostWatch.id = null;
  const dialog = document.getElementById("host-dialog");
  if (dialog.open) dialog.close();
}

async function drawHost() {
  const id = hostWatch.id;
  if (!id) return;
  let detail;
  try {
    detail = await api.hostDetail(id);
  } catch (error) {
    if (hostWatch.id !== id) return;  // closed or switched while we were asking
    clearInterval(hostWatch.timer);
    // A host released while its window was open answers "unknown_host": it is gone, not the
    // view. Only a route the supervisor does not have says it is older than this console.
    const gone = error.code === "unknown_host";
    refill(document.getElementById("host-dialog-body"), ...[
      gone
        ? el("p", {}, `${id} is not in the pool's host table any more — most often released, or its workload ended. `,
          "What happened to it is on the ", el("a", { href: "#decisions", onclick: () => closeHost() }, "Decisions"), " screen.")
        : el("p", { class: "error" }, error.message),
      !gone && error.status === 404
        ? el("p", { class: "muted" }, "A pool running an older supervisor has no per-host view; restart it to get one.")
        : null,
    ].filter(Boolean));
    return;
  }
  if (hostWatch.id !== id) return;  // closed or switched while we were asking
  // Filtered: replaceChildren turns a null argument into the text "null".
  refill(document.getElementById("host-dialog-body"), ...hostPanel(detail).filter(Boolean));
}

// Each card's heat and clock as its agent last said them, and what the pool made of them (D396).
function cardsHeat(cards) {
  const said = (value, unit) => (value === null || value === undefined ? null : `${value}${unit}`);
  return el("div", {},
    cards.slowed ? el("div", { class: "error" },
      `A card has slowed itself down since ${clock(cards.slowed_since)}: ${cards.slowed_why || ""}. The machine works on, slower.`) : null,
    ...(cards.cards || []).map((c) => el("div", {}, `${c.card}: `,
      [said(c.temperature_c, " °C"), said(c.junction_temperature_c, " °C at its hottest point"),
        c.core_clock_mhz == null ? null : `${c.core_clock_mhz}${c.core_clock_max_mhz == null ? "" : ` of ${c.core_clock_max_mhz}`} MHz`,
        said(c.busy_percent, "% busy")].filter(Boolean).join(" · "),
      (c.held_by || []).length ? el("span", { class: "muted" }, ` · clock held by ${c.held_by.join(", ").replaceAll("_", " ")}`) : null)));
}

function hostPanel(d) {
  const engine = d.engine || {};
  const progress = Object.entries(d.progress || {});
  const facts = [
    ["stage", el("strong", {}, d.stage_detail || d.state)],
    ["state", pill(d.state, d.state === "ready" ? "ok" : "warn")],
    ["kind", `${d.kind}${d.hardware ? " · " + d.hardware : ""}`],
    ["workers", String(d.workers ?? "—")],
  ];
  if (d.bid_hourly !== undefined) {
    facts.push(["rented as", (PRICED[pricedOf(d)] || PRICED.bid)[2]
      + (d.connection ? ` · through ${d.connection}` : "")]);
    facts.push(["cost", `${rate(d.bid_hourly)} · held ${((d.hours_held || 0) * 60).toFixed(0)} min · spent ${money(d.estimated_spend)} (provider says ${money(d.reported_spend)})`]);
    facts.push(["lease", d.lease_id || "—"]);
  }
  if (d.provider) facts.push(["the provider says", `${d.provider.state}${d.provider.detail ? " · " + d.provider.detail : ""}`]);
  if (d.cards) facts.push(["cards", cardsHeat(d.cards)]);
  if (d.tunnel) facts.push(["tunnel", `${d.tunnel.up ? "up" : "down"} on :${d.tunnel.local_port} · ${d.tunnel.restarts} restart(s)`]);
  facts.push(["engine", engine.answers
    ? `answers · ${(engine.on_disk || []).length} on disk, ${(engine.loaded || []).length} loaded`
    // Silent on purpose (D105): an engine started once its weights have landed is not a fault
    // while the agent fetches them, and was read as one when it said "ReadError" here.
    : engine.expected ? el("span", { class: "muted" }, engine.detail || "not started yet")
    : el("span", { class: "error" }, `not answering: ${engine.detail || "?"}`)]);

  // One row per model the host must hold, with its state from everything the pool knows
  // (D105): downloading with its bar, on disk, loading, loaded, failed with the reason.
  const MODEL_PILL = { loaded: "ok", loading: "warn", "on disk": "warn", downloading: "warn", failed: "bad", "not here yet": "bad",
    "set aside": "warn" };
  const modelRows = (d.models || []).map((m) => el("tr", {},
    el("td", { class: "mono" }, m.tag),
    el("td", {}, pill(m.state, MODEL_PILL[m.state] || "warn")),
    el("td", {}, m.detail || "",
      m.state === "downloading" && m.total
        ? el("div", { class: "burn" }, el("div", { style: `width:${(Math.min(1, m.completed / m.total) * 100).toFixed(1)}%` }))
        : null)));

  return [
    el("div", { class: "kv" }, ...facts.flatMap(([k, v]) => [el("div", { class: "k" }, k), el("div", {}, v)])),
    modelRows.length ? el("div", {},
      el("h2", {}, "The model set on this host"),
      el("table", {}, el("tbody", {}, modelRows))) : null,
    // From a supervisor that does not report per-model states yet: the old view, from the
    // engine's own lists and the pool's downloads.
    !d.models && progress.length ? el("div", {},
      el("h2", {}, "Downloads"),
      ...progress.map(([tag, p]) => {
        const share = p.total ? Math.min(1, p.completed / p.total) : 0;
        return el("div", {},
          el("div", { class: "mono" }, `${tag} — ${gigabytes(p.completed)} of ${gigabytes(p.total)}`,
            // Measured here, not the offer's claim — a machine advertising gigabits and
            // delivering a crawl is exactly what gets a host given up.
            p.mbps != null && p.completed < p.total ? el("span", { class: "muted" }, ` · ${p.mbps.toFixed(0)} Mbps`) : null,
            p.attempt > 1 ? el("span", { class: "muted" }, ` · attempt ${p.attempt}`) : null),
          el("div", { class: "burn" }, el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
      })) : null,
    engine.answers && !d.models ? el("div", {},
      el("h2", {}, "The model set on this host"),
      el("table", {}, el("tbody", {}, (d.required_tags || []).map((tag) => el("tr", {},
        el("td", { class: "mono" }, tag),
        el("td", {}, (engine.loaded || []).includes(tag) ? pill("loaded", "ok")
          : (engine.on_disk || []).includes(tag) ? pill("on disk", "warn")
          : pill("not here yet", "bad")))))),
    ) : null,
    el("h2", {}, "What has happened to this host"),
    (d.events || []).length
      ? el("div", { class: "panel feed" }, (d.events || []).map((e) => el("div", { class: "ev" },
          el("span", { class: "k" }, `${clock(e.ts)}  ${e.kind}  `), e.summary)))
      : el("p", { class: "muted" }, "Nothing recorded for this host yet."),
  ];
}

function confirmAction({ title, body, retype, retypeLabel, okLabel }) {
  const dialog = document.getElementById("confirm-dialog");
  document.getElementById("confirm-title").textContent = title;
  const holder = document.getElementById("confirm-body");
  refill(holder, typeof body === "string" ? el("p", {}, body) : body);
  const retypeBox = document.getElementById("confirm-retype");
  const input = document.getElementById("confirm-input");
  const ok = document.getElementById("confirm-ok");
  document.getElementById("confirm-retype-label").textContent = retypeLabel || "Type the value again to confirm";
  ok.textContent = okLabel || "Confirm";
  retypeBox.hidden = !retype;
  input.value = "";
  // Loosening is harder than tightening: the new value must be typed again (spec §1). A number
  // matches however it is written: "$0.57", "0.57" and ".57" are the same budget.
  const same = (typed) => {
    const bare = typed.trim().replace(/^\$/, "");
    const want = String(retype);
    return /^\d*\.?\d+$/.test(bare) && /^\d*\.?\d+$/.test(want) ? Number(bare) === Number(want) : bare === want;
  };
  const check = () => { ok.disabled = retype ? !same(input.value) : false; };
  check();
  input.oninput = check;
  // A dialog keeps the answer it last closed with, and Escape does not replace it: without this,
  // Escape after any confirmed dialog confirmed the next one, retype and all.
  dialog.returnValue = "";
  dialog.showModal();
  if (retype) input.focus();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "ok" && (!retype || same(input.value))), { once: true });
  });
}

async function run(button, work) {
  const label = button?.textContent;
  if (button) { button.disabled = true; button.textContent = "working…"; }
  try {
    await work();
    await refresh();
  } catch (error) {
    alert(error.message);
  } finally {
    if (button) { button.disabled = false; button.textContent = label; }
  }
}

// --- screens ---

const screens = {};

screens.overview = (status) => {
  const tiers = new Map();
  for (const host of status.hosts) {
    const key = host.priority ?? 0;
    if (!tiers.has(key)) tiers.set(key, []);
    tiers.get(key).push(host);
  }
  for (const host of status.rented) {
    if (!tiers.has(20)) tiers.set(20, []);
    tiers.get(20).push({
      ...host,
      kind: host.interruptible === false ? "rented-on-demand" : "rented-interruptible",
      rented: true,
    });
  }
  // Rented hosts serve like any other once ready, so they count toward capacity. A host that
  // is not ready yet serves nothing, so neither do its workers.
  const serving = [...status.hosts, ...status.rented].filter((h) => h.state === "ready");
  const ready = serving.length;
  const workers = serving.reduce((n, h) => n + (h.workers || 0), 0);
  const busy = serving.reduce((n, h) => n + (h.busy || 0), 0);
  const burn = status.rented.reduce((n, h) => n + (h.bid_hourly || 0), 0);

  return [
    el("h1", {}, "Overview"),
    el("div", { class: "grid" },
      el("div", { class: "panel" }, el("h2", {}, "Capacity"),
        el("div", { class: "stat" }, `${busy} / ${workers}`),
        el("div", { class: "muted" }, `workers busy · ${ready} host(s) ready`)),
      el("div", { class: "panel" }, el("h2", {}, "Rented"),
        el("div", { class: "stat" }, status.rented.length),
        el("div", { class: "muted" }, status.limits.max_hourly_burn == null
          ? `burning ${rate(burn)} · at most ${rate(status.limits.worst_case_hourly)} (${status.limits.max_rented_hosts} × ${rate(status.limits.per_host_ceiling)})`
          : `burning ${rate(burn)} · cap ${rate(status.limits.max_hourly_burn)}`)),
      el("div", { class: "panel" }, el("h2", {}, "Open leases"),
        el("div", { class: "stat" }, status.open_leases.length),
        el("div", { class: "muted" }, status.open_leases.length ? "spending is authorised" : "nothing may be rented")),
    ),
    ...[...tiers.entries()].sort((a, b) => a[0] - b[0]).flatMap(([priority, hosts]) => [
      el("div", { class: "tier" }, `tier ${priority} — ${hosts[0].kind}`),
      el("table", {},
        el("thead", {}, el("tr", {},
          el("th", {}, "Host"), el("th", {}, "State"), el("th", { class: "num" }, "Busy / total"),
          el("th", {}, "Resident"), el("th", { class: "num" }, "Cost"), el("th", {}, ""))),
        el("tbody", {}, hosts.map((host) =>
          el("tr", {},
            el("td", { class: "mono" }, hostLink(host.host_id)),
            el("td", {}, pill(host.state), host.last_error ? el("div", { class: "muted" }, host.last_error) : null,
              notReadyLines(host)),
            el("td", { class: "num" }, `${host.busy ?? 0} / ${host.workers ?? 0}`),
            el("td", { class: "muted mono" }, (host.resident || []).join(", ") || (host.rented ? host.hardware : "—")),
            el("td", { class: "num" }, host.rented ? `${rate(host.bid_hourly)} · ${money(host.estimated_spend)}` : "—"),
            el("td", {}, host.rented
              ? el("div", { class: "row" },
                  el("button", { class: "small", onclick: (e) => run(e.target, () => api.hostAction(host.host_id, "park")) }, "Park"),
                  el("button", { class: "small danger", onclick: (e) => run(e.target, () => api.hostAction(host.host_id, "release")) }, "Release"))
              : null))))),
    ]),
    el("h2", {}, "Leases"), leaseTable(status.open_leases),
    el("h2", {}, "Live feed"), feed(),
  ];
};

// Where a lease stops, per provider (D318): one figure where they agree, else each provider's,
// highest first. The sentence saying why is the line's title.
const stopsText = (stops) => {
  const entries = Object.entries(stops).sort((a, b) => b[1] - a[1]);
  return new Set(entries.map(([, v]) => money(v))).size === 1 ? money(entries[0][1])
    : entries.map(([name, v]) => `${money(v)} on ${name}`).join(", ");
};

const leaseTable = (leases) => leases.length
  ? el("table", {},
      el("thead", {}, el("tr", {},
        el("th", {}, "Lease"), el("th", { class: "num" }, "Workers"), el("th", { class: "num" }, "Hours left"),
        el("th", { class: "num" }, "Spent"), el("th", { class: "num" }, "Cap"), el("th", {}, "Burn-down"), el("th", {}, ""))),
      el("tbody", {}, leases.map((lease) => {
        const fraction = lease.max_spend ? Math.min(1, (lease.spent_enforced_on || 0) / lease.max_spend) : 0;
        return el("tr", {},
          el("td", { class: "mono" }, lease.lease_id, lease.allow_rent ? null : el("div", { class: "muted" }, "may not rent")),
          el("td", { class: "num" }, lease.workers),
          el("td", { class: "num" }, (lease.hours_left ?? 0).toFixed(2)),
          el("td", { class: "num" }, money(lease.spent_enforced_on), lease.estimated_spend !== undefined
            ? el("div", { class: "muted" }, `est ${money(lease.estimated_spend)}`) : null),
          el("td", { class: "num" }, money(lease.max_spend), lease.stops_at && Object.keys(lease.stops_at).length
            ? el("div", { class: "muted", title: lease.stop_line }, `stops at ${stopsText(lease.stops_at)}`) : null),
          el("td", {}, el("div", { class: `burn ${fraction > 0.8 ? "bad" : fraction > 0.5 ? "warn" : ""}` },
            el("div", { style: `width:${(fraction * 100).toFixed(1)}%` }))),
          el("td", {}, leaseActions(lease)));
      })))
  : el("p", { class: "muted" }, "No open lease, so nothing can be rented.");

// The same three actions wherever a lease is shown — the overview and the Leases screen —
// because an operator who can see a lease should be able to act on it there.
const leaseActions = (lease) => (lease.state && lease.state !== "open") ? null : el("div", { class: "row" },
  el("button", { class: "small", onclick: async (e) => {
    const value = prompt("Tighten the dollar cap to:", String(lease.max_spend));
    if (value === null) return;
    run(e.target, () => api.tightenLease(lease.lease_id, { max_spend: Number(value) }));
  } }, "Tighten"),
  el("button", { class: "small", onclick: (e) => extendLease(e, lease) }, "Extend"),
  el("button", { class: "small", onclick: (e) => run(e.target, () => api.closeLease(lease.lease_id)) }, "Close"));

// Extending a lease in flight: more hours for a host worth keeping, more dollars to pay for
// them, more workers for load the lease is holding back. Raising a limit is loosening wherever
// it appears, so it is typed again (D49) — and the worst case is stated first, because that is
// what the operator is really agreeing to.
//
// **Workers belongs here** (D80). Under dynamic allocation the lease's worker count is the
// ceiling on measured demand, so it is the number that decides whether another host is ever
// rented — and it was the one field this dialog could not change. Live, a pool refusing 70% of
// its requests sat at "the load has cleared" because its lease allowed 5 workers and one
// rented host already supplied 6; the only way to raise it was the CLI.
async function extendLease(event, lease) {
  // One form, not a chain of prompts (D86). Three browser prompts in a row is how the worker
  // ceiling stayed invisible for an hour: an operator answering "hours?" then "dollars?" has
  // no way to see what the lease holds now, or that a third question is coming.
  const field = (label, value, step, why) => {
    const input = el("input", { type: "number", value: String(value), step, style: "width:8rem" });
    return { input, row: el("div", { class: "row" },
      el("label", { style: "min-width:11rem" }, label), input,
      el("span", { class: "muted" }, `now ${value}${why}`)) };
  };
  const hours = field("Run for, in total", lease.max_hours, "0.5", "h");
  const dollars = field("Dollar cap, in total", lease.max_spend, "0.01", "");
  const workers = field("Workers it may reach", lease.workers, "1", "");

  const raisedNote = el("p", { class: "muted" }, "");
  const redraw = () => {
    const raised = [];
    if (Number(hours.input.value) > lease.max_hours) raised.push("hours");
    if (Number(dollars.input.value) > lease.max_spend) raised.push("dollars");
    if (Number(workers.input.value) > lease.workers) raised.push("workers");
    raisedNote.textContent = raised.length
      ? `Raising ${raised.join(", ")} — worst case becomes ${money(Number(dollars.input.value))} over ${hours.input.value}h, up to ${workers.input.value} workers.`
      : "Tightening only. This needs no confirmation.";
  };
  [hours, dollars, workers].forEach((f) => { f.input.oninput = redraw; });
  redraw();

  const raisedValues = () => {
    const out = [];
    if (Number(hours.input.value) > lease.max_hours) out.push(["max_hours", Number(hours.input.value)]);
    if (Number(dollars.input.value) > lease.max_spend) out.push(["max_spend", Number(dollars.input.value)]);
    if (Number(workers.input.value) > lease.workers) out.push(["workers", Number(workers.input.value)]);
    return out;
  };

  // The retype guard has to know the value before the dialog opens, so a raise is confirmed in
  // a second step — the form first, then the retype, which is also where the number is stated.
  const ok = await confirmAction({
    title: `Change ${lease.lease_id}`,
    body: el("div", {}, hours.row, dollars.row, workers.row, raisedNote),
  });
  if (!ok) return;

  const body = {
    max_hours: Number(hours.input.value),
    max_spend: Number(dollars.input.value),
    workers: Number(workers.input.value),
  };
  if (![body.max_hours, body.max_spend, body.workers].every((n) => Number.isFinite(n) && n > 0)) return;

  const raised = raisedValues();
  if (raised.length) {
    const agreed = await confirmAction({
      title: "This loosens a limit",
      body: el("div", {},
        el("p", {}, `Worst case becomes ${money(body.max_spend)} over ${body.max_hours}h, up to ${body.workers} workers — it is spending authority, and hosts held under it keep running.`),
        el("p", { class: "muted" }, raised.map(([k, v]) =>
          k === "max_spend" ? `${k}: ${money(lease[k])} → ${money(v)}`
          : k === "workers" ? `${k}: ${lease[k]} → ${v}`
          : `${k}: ${lease[k]}h → ${v}h`).join(" · "))),
      retype: String(raised[0][1]),
    });
    if (!agreed) return;
    body.confirm = String(raised[0][1]);
  }
  run(event.target, () => api.tightenLease(lease.lease_id, body));
}

const feed = () => el("div", { class: "panel feed" }, state.events.slice(0, 40).map((event) =>
  el("div", { class: "ev" },
    el("span", { class: "k" }, `${clock(event.ts)}  ${event.kind}  `),
    event.summary)));

// A host's models that cannot be served now, one line each (D277): a ready host serves the rest,
// so the one still downloading, loading or failed is said by itself — "voice: downloading 7.0 of
// 34.2 GB" — never as the host's error.
function notReadyLines(host) {
  const waiting = Array.isArray(host.models_not_ready) ? host.models_not_ready : [];
  // A host not ready says why in its error; these lines are for one serving the rest.
  if (!waiting.length || host.state !== "ready") return null;
  return el("div", { class: "muted" }, ...waiting.map((m) => {
    const name = (m.models && m.models.length ? m.models.join(", ") : m.tag);
    const words = m.state === "downloading" ? `downloading ${m.detail || ""}`
      : m.state === "failed" ? `failed — ${m.detail || ""}` : (m.detail || m.state);
    return el("div", { class: m.state === "failed" ? "error" : null, title: m.tag }, `${name}: ${words}`);
  }));
}

// Out of service, where the machine's memory stands (D306): given back once its agent has unloaded
// its models (each kept on disk), being given back once the requests on it end, or kept, and why.
const MEMORY_WORDS = { given_back: "memory given back", giving_back: "giving its memory back",
  waiting: "memory given back once its requests end", unknown: "memory not given back yet", kept: "memory kept",
  left_out: "still out of service on its machine" };
const MEMORY_TONE = { given_back: "ok", giving_back: "warn", waiting: "warn", unknown: "warn", kept: "bad", left_out: "warn" };
function memoryLine(host) {
  const memory = host.memory_out_of_service;
  if (!memory || typeof memory !== "object" || !MEMORY_WORDS[memory.memory]) return null;
  return el("div", { class: "muted", title: memory.detail || "" },
    pill(MEMORY_WORDS[memory.memory], MEMORY_TONE[memory.memory]), " ", memory.detail || "");
}

// Under `auto` its agent chose from the machine (D161): said, with why not vLLM. Read with care —
// a choice missing or partial is said as such — and, while the agent is silent, the engine the
// pool still takes this host to run.
function autoEngineLine(host) {
  const choice = host.engine_choice && typeof host.engine_choice === "object" ? host.engine_choice : null;
  const reasons = Array.isArray(choice && choice.reasons) ? choice.reasons.filter((r) => typeof r === "string") : [];
  let text;
  if (!choice || typeof choice.engine !== "string") text = "auto: its agent has not chosen yet";
  else if (choice.said_now === false) text = `auto: ${choice.engine}, as its agent last said — it is silent now`;
  // A reason under vLLM is why the agent kept it (its cards could not be read as it started), not
  // why it is not vLLM.
  else if (!reasons.length) text = "auto";
  else text = choice.engine === "ollama" ? `auto: not vLLM — ${reasons[0]}` : `auto — ${reasons[0]}`;
  return el("div", { class: "muted", title: reasons.join("\n") }, text);
}

screens.hosts = async (status) => [
  el("h1", {}, "Hosts"),
  el("p", { class: "muted" }, "Hosts you configured, rather than rented. Choose the models each of your machines holds, take one out of service or remove it here; hosted model APIs are added on Providers, and other hosts on the Configuration screen. Rented hosts are released from Rented capacity."),
  el("table", {},
    el("thead", {}, el("tr", {},
      el("th", {}, "Host"), el("th", {}, "Kind"), el("th", {}, "Engine"), el("th", {}, "Transport"), el("th", {}, "State"),
      el("th", { class: "num" }, "Workers"), el("th", {}, "Capabilities"), el("th", {}, "Residency"), el("th", {}, "Tunnel"), el("th", { class: "num" }, "Served"), el("th", {}, ""))),
    el("tbody", {}, status.hosts.map((host) => el("tr", {},
      el("td", { class: "mono" }, hostLink(host.host_id)),
      el("td", {}, host.kind),
      // A pool may run a different engine on each machine (D93), and which models this one
      // holds is now a per-host fact too (D89).
      el("td", { class: "mono" }, host.engine || "—",
        host.engine_configured === "auto" ? autoEngineLine(host) : null,
        (host.holds || []).length ? el("div", { class: "muted" }, `holds ${host.holds.join(", ")}`) : null),
      el("td", {}, host.transport),
      el("td", {}, pill(host.state), host.last_error ? el("div", { class: "muted" }, host.last_error) : null,
        notReadyLines(host), memoryLine(host), host.out_of_funds ? outOfFundsLine(host) : null),
      el("td", { class: "num" }, host.workers),
      el("td", { class: "muted" }, (host.capabilities || []).join(", ") || "—"),
      el("td", { class: "muted", title: host.residency === "on_demand"
          ? "each model routable once it is on disk; the engine loads a model on first use and may evict it"
          : "each model routable only while it is loaded — or, where the engine loads on first use, while its agent loads it (D283)" },
        host.residency === "on_demand" ? "on demand" : "pinned"),
      el("td", {}, host.tunnel ? pill(host.tunnel.up ? "up" : "down", host.tunnel.up ? "ok" : "bad") : "—",
        host.tunnel ? el("div", { class: "muted mono" }, `:${host.tunnel.local_port} · ${host.tunnel.restarts} restart(s)`) : null),
      el("td", { class: "num" }, host.requests_served ?? 0),
      el("td", {}, hostControls(host)))))),
  ...await machineModelsPanels(status),
  ...status.hosts.filter((host) => host.agent).map(agentPanel),
  el("h2", {}, "Test connection"),
  hostTestForm(),
];

// What the agent on the machine reports — read, never typed. A silent agent is said to be
// silent; the host keeps serving and nothing is inferred from it.
const gigabytes = (bytes) => (bytes === null || bytes === undefined ? "—" : `${(bytes / 1e9).toFixed(1)} GB`);
function agentPanel(host) {
  const agent = host.agent;
  const facts = agent.facts;
  const head = el("h2", {}, `Agent on ${host.host_id} `,
    pill(agent.reachable ? "answers" : "silent", agent.reachable ? "ok" : "warn"));
  if (!facts) {
    return el("div", { class: "panel" }, head,
      el("p", { class: "muted" }, `${agent.detail || "no answer yet"} · key ${agent.key === "set" ? "set ✓" : "missing ✗"} · ${agent.url}`),
      agent.bring_back ? el("p", { class: "error" }, agent.bring_back) : null,
      el("p", { class: "muted" }, "The host is still verified by its engine and keeps serving. Nothing is assumed about the machine."));
  }
  const accelerators = facts.accelerators === null ? "could not tell"
    : facts.accelerators.length ? facts.accelerators.map((a) => `${a.name} · ${gigabytes(a.memory_bytes)}${a.unified ? " unified" : ""}`).join("; ")
    : "none found";
  const engine = facts.engine || {};
  return el("div", { class: "panel" }, head,
    agent.capability_conflict ? el("p", { class: "error" }, agent.capability_conflict) : null,
    agent.state_not_written ? el("p", { class: "error" }, agent.state_not_written) : null,
    el("div", { class: "kv" },
      el("div", { class: "k" }, "machine"), el("div", {}, `${facts.os} · ${facts.arch}`),
      el("div", { class: "k" }, "accelerators"), el("div", {}, accelerators),
      ...(agent.cards ? [el("div", { class: "k" }, "cards now"), cardsHeat(agent.cards)] : []),
      el("div", { class: "k" }, "capabilities"), el("div", {},
        (host.capabilities || []).join(", ") || "—",
        el("span", { class: "muted" }, (host.configured_capabilities || []).length ? " — as configured" : " — found by the agent")),
      el("div", { class: "k" }, "memory"), el("div", {}, `${gigabytes(facts.memory.available_bytes)} available of ${gigabytes(facts.memory.total_bytes)}`),
      el("div", { class: "k" }, "disk for models"), el("div", {}, `${gigabytes(facts.disk.free_bytes)} free`, el("span", { class: "muted mono" }, `  ${facts.disk.path}`)),
      el("div", { class: "k" }, "engine"), el("div", {}, engine.answers
        ? `${engine.name} ${engine.version || ""} · ${(engine.models_on_disk || []).length} model(s) on disk, ${(engine.models_loaded || []).length} loaded`
        : el("span", { class: "error" }, `${engine.name}: ${engine.detail || "not answering"}`)),
      el("div", { class: "k" }, "owner allows"), el("div", { class: "muted" },
        `delete models: ${facts.allows.delete ? "yes" : "no"} · restart engine: ${facts.allows.restart ? "yes" : "no command set"}`),
      el("div", { class: "k" }, "agent"), el("div", { class: "muted" }, `v${facts.agent.version} · last answered ${clock(agent.asked_at)}`)),
    engineVersions(host, agent),
    engineControl(host, agent, facts),
    agentModels(host, agent, facts));
}

// The engine versions an agent installs and runs, where its machine's owner let it (S9, D153):
// a newer one is staged while the host serves, and switched to when it is quiet and drained —
// or now, from here. Rolling back goes through the same drain.
function engineVersions(host, agent) {
  const v = agent.engine_install;
  if (!v) return null;
  if (!v.allowed) return el("p", { class: "muted" },
    "The machine's owner has not let this agent install its engine (install_engines in its settings), so its version is the owner's to keep.");
  const working = v.working ? `${v.working.step} ${v.working.version}`
    + (v.working.total ? ` — ${gigabytes(v.working.done)} of ${gigabytes(v.working.total)}` : "") : null;
  const upgrade = agent.upgrade;
  const act = (what, label) => async (e) => {
    const ok = await confirmAction({
      title: what === "upgrade" ? `Upgrade ${v.engine} on ${host.host_id} to ${v.staged} now?` : `Roll ${v.engine} on ${host.host_id} back to ${v.previous}?`,
      body: `The host stops taking new requests, finishes the ones it has, switches, and must then answer and hold what it held before — or it goes back by itself.`,
      retype: host.host_id,
    });
    if (!ok) return;
    const button = e.target; button.disabled = true;
    try { await api.switchEngine(host.host_id, what); await refresh(); } catch (error) { alert(error.message); } finally { button.disabled = false; button.textContent = label; }
  };
  const newer = v.staged && v.staged !== v.running;
  return el("div", {},
    el("h2", {}, `${v.engine} versions`, el("span", { class: "muted" }, ` · following ${agent.engine_version === "latest" ? "the latest release" : agent.engine_version}`)),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "running"), el("div", { class: "mono" }, v.running || "nothing yet"),
      el("div", { class: "k" }, "staged"), el("div", { class: "mono" }, v.staged || "—", working ? el("span", { class: "muted" }, ` · ${working}`) : null),
      el("div", { class: "k" }, "previous"), el("div", { class: "mono" }, v.previous || "—"),
      el("div", { class: "k" }, "latest seen"), el("div", { class: "mono" }, v.latest || "—",
        v.latest_checked_at ? el("span", { class: "muted" }, ` · checked ${clock(v.latest_checked_at)}`) : null),
      upgrade ? el("div", { class: "k" }, "now") : null,
      upgrade ? el("div", {}, pill(upgrade.phase, "warn"), ` ${upgrade.rollback ? "back" : ""} to ${upgrade.to}`) : null,
      (agent.versions_not_taken || []).length ? el("div", { class: "k" }, "not taken here") : null,
      (agent.versions_not_taken || []).length ? el("div", { class: "mono" }, agent.versions_not_taken.join(", ")) : null,
      v.error ? el("div", { class: "k" }, "last error") : null,
      v.error ? el("div", { class: "error" }, v.error) : null),
    agent.upgrade_asked && !upgrade ? el("p", { class: "muted" }, `${agent.upgrade_asked === "rollback" ? "Roll back" : "Upgrade now"} asked; it starts on the pool's next pass.`) : null,
    upgrade || agent.upgrade_asked ? null : el("div", { class: "row" },
      newer ? el("button", { class: "primary", onclick: act("upgrade", "Upgrade now") }, `Upgrade now to ${v.staged}`) : null,
      v.previous && v.previous !== v.running && agent.engine_version === "latest"
        ? el("button", { onclick: act("rollback", "Roll back") }, `Roll back to ${v.previous}`) : null,
      newer ? el("span", { class: "muted" }, "otherwise it switches by itself once the host has been quiet for a while") : null));
}

// The engine has to run as many requests at once as the host has workers, and hold the whole
// model set together, or the pool's numbers are fiction. With an agent the pool can set that —
// through a command and a file path the machine's owner wrote, and only when you press this.
function engineControl(host, agent, facts) {
  const wanted = agent.wanted_engine_settings;
  const inForce = facts.engine_settings;
  const differs = !inForce || inForce.workers !== wanted.workers || (inForce.models_held ?? 0) < wanted.models_held;
  const describe = (s) => (s ? `${s.workers ?? "?"} at once · ${s.models_held ?? "?"} model(s) held` : "never set through the agent");
  const restart = (applySettings) => async (e) => {
    const ok = await confirmAction({
      title: applySettings ? `Apply the pool's settings and restart the engine on ${host.host_id}?` : `Restart the engine on ${host.host_id}?`,
      body: `The engine stops and starts again, using the command ${host.host_id}'s owner wrote on that machine. Requests in flight there fail over to another host, or fail.`
        + (applySettings ? ` It will start with ${describe(wanted)}.` : ""),
      retype: host.host_id,
    });
    if (!ok) return;
    const button = e.target; const label = button.textContent; button.disabled = true; button.textContent = "asking…";
    try {
      // Answered at once: the restart runs in the background — a vLLM takes minutes to start —
      // and how it went is an event below.
      const result = await api.restartEngine(host.host_id, applySettings);
      alert(`${(result && result.detail) || "The engine is restarting."}`);
      await refresh();
    } catch (error) { alert(error.message); } finally { button.disabled = false; button.textContent = label; }
  };
  return el("div", {},
    el("h2", {}, "Engine settings"),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "the pool needs"), el("div", {}, describe(wanted)),
      el("div", { class: "k" }, "set on the machine"), el("div", {}, describe(inForce), " ",
        differs ? pill("differs", "warn") : pill("matches", "ok"))),
    facts.allows.restart
      ? el("div", { class: "row" },
          facts.allows.engine_settings
            ? el("button", { class: differs ? "primary" : "", onclick: restart(true) }, "Apply the pool's settings and restart")
            : null,
          el("button", { onclick: restart(false) }, "Restart engine"))
      : null,
    facts.allows.restart && facts.allows.engine_settings ? null : el("p", { class: "muted" },
      !facts.allows.restart
        ? "To let the pool restart this engine, the machine's owner adds a restart_command (an argument list) to the agent's settings there. The pool can ask for it to be run; it can never say what it is."
        : "To let the pool set these, the machine's owner adds an engine_env_file path to the agent's settings, and points the engine's service at that file."));
}

// What the machine holds against what the pool asked it to hold. The agent pulls what is
// missing, and deletes on its own only a model it downloaded itself once the pool no longer names
// it (D289; gpm-agent 0.50.0 and later, where the machine's owner allows it). Deleting any other
// is the button below, and only that.
function agentModels(host, agent, facts) {
  if (!agent.manages_models) return el("p", { class: "muted" }, "This agent reports only: manage_models is off for this host.");
  const models = agent.models;
  if (!models) return el("p", { class: "muted" }, "Waiting for the agent's first answer about models.");
  const stateOf = (model) => {
    if (model.pulling) {
      const { completed_bytes: done, total_bytes: total } = model.pulling;
      const share = total ? Math.min(1, done / total) : 0;
      return el("div", {}, pill("pulling", "warn"), ` ${gigabytes(done)} of ${gigabytes(total)}`,
        el("div", { class: "burn" }, el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
    }
    if (model.error) return el("div", {}, pill("failed", "bad"), el("div", { class: "muted" }, model.error));
    if (model.loaded) return pill(model.pinned_by_agent ? "loaded · pinned by the agent" : "loaded", "ok");
    // Each model by its own residency, the host's where it says none (D272).
    if (model.on_disk) return pill((model.residency || models.residency) === "on_demand" ? "on disk · loads on use" : "on disk · loading", "ok");
    return pill("not on disk yet", "warn");
  };
  const mayDelete = facts.allows.delete;
  // Whether the agent deletes what it downloaded once the pool no longer names it (D289): an older
  // agent does not say, and deletes nothing on its own.
  const deletesItsOwn = models.deletes_what_it_fetched === true;
  const surplusNote = (model) => {
    if (model.loaded && !(deletesItsOwn && model.fetched_by_agent)) return "loaded now";
    if (!deletesItsOwn || !model.fetched_by_agent) return "";
    if (model.delete_error) return `downloaded by its agent; deleting it failed: ${model.delete_error}`;
    if (model.loaded) return "downloaded by its agent: deleted once no longer loaded";
    // Out of the set for a while first, so a change undone in that time deletes nothing.
    const minutes = Math.ceil((model.delete_in_s || 0) / 60);
    return minutes > 0 ? `downloaded by its agent: deleted in about ${minutes} min` : "downloaded by its agent: due to be deleted";
  };
  return el("div", {},
    el("h2", {}, "Models the pool asked this machine to hold ", el("span", { class: "muted" }, `· ${models.residency === "on_demand" ? "on demand" : "pinned"}`)),
    el("table", {}, el("tbody", {}, models.models.map((model) => el("tr", {},
      el("td", { class: "mono" }, model.tag,
        model.residency && model.residency !== models.residency
          ? el("span", { class: "muted" }, model.residency === "on_demand" ? " · on demand" : " · pinned") : null),
      el("td", { class: "num muted" }, gigabytes(model.size_bytes)), el("td", {}, stateOf(model)))))),
    el("p", { class: "muted" }, `${gigabytes(models.free_disk_bytes)} free; pulls stop before it falls under this machine's ${gigabytes(models.min_free_disk_bytes)} floor, which its owner sets.`),
    el("h2", {}, "Other models on this machine ", el("span", { class: "muted" }, deletesItsOwn
      ? "· not named by this pool; its agent deletes one it downloaded itself, and never touches any other unless you delete it"
      : "· not named by this pool; never touched unless you delete one")),
    models.surplus.length ? el("table", {}, el("tbody", {}, models.surplus.map((model) => el("tr", {},
      el("td", { class: "mono" }, model.tag),
      el("td", { class: "num muted" }, gigabytes(model.size_bytes)),
      el("td", { class: "muted" }, surplusNote(model)),
      el("td", {}, mayDelete
        ? el("button", { class: "small danger", onclick: async (e) => {
            const ok = await confirmAction({
              title: `Delete ${model.tag} from ${host.host_id}?`,
              body: `This removes ${gigabytes(model.size_bytes)} from that machine's disk. It cannot be undone; the model would have to be downloaded again. Other software on the machine may be using it.`,
              retype: model.tag,
            });
            if (ok) run(e.target, () => api.deleteModel(host.host_id, model.tag));
          } }, "Delete")
        : null)))))
      : el("p", { class: "muted" }, "None."),
    mayDelete ? null : el("p", { class: "muted" }, "This machine's owner has switched deletion off in the agent's own settings; the pool cannot change that."));
}

// A serialising engine is the one failure the pool can put right itself — on a host that runs
// an agent whose owner has allowed it. Say which hosts those are, rather than leave the
// operator with a variable name to go and set by hand.
function engineSettingsHint() {
  const withAgent = (state.status?.hosts || []).filter((host) => host.agent?.facts);
  const able = withAgent.filter((host) => host.agent.facts.allows.engine_settings);
  if (able.length) {
    return el("p", {}, "The pool can fix this itself on ", el("strong", {}, able.map((h) => h.host_id).join(", ")),
      ": under that host's agent above, press ", el("strong", {}, "Apply the pool's settings and restart"), ".");
  }
  return el("p", { class: "muted" }, withAgent.length
    ? "A host's agent could fix this for you, once that machine's owner adds a restart_command and an engine_env_file to the agent's settings."
    : "With gpm-agent running on the host, the pool could set this and restart the engine for you.");
}

function hostTestForm() {
  const output = el("div", { class: "muted" }, "Checks an unsaved host definition: reach, authenticate, the whole model set resident together, capabilities, and whether the engine actually serves requests in parallel. Saves nothing.");
  const url = el("input", { placeholder: "http://127.0.0.1:11434", size: 34 });
  const workers = el("input", { type: "number", value: "2", min: "1", max: "16", style: "width:5rem" });
  return el("div", { class: "panel" },
    el("div", { class: "row" },
      el("label", {}, "Engine URL ", url),
      el("label", {}, "Workers wanted ", workers),
      el("button", { class: "primary", onclick: async (e) => {
        const button = e.target; const label = button.textContent;
        button.disabled = true; button.textContent = "testing…";
        try {
          const result = await api.testHost({ base_url: url.value.trim(), workers: Number(workers.value) });
          refill(output, el("table", {},
            el("tbody", {}, result.steps.map((step) => el("tr", {},
              el("td", {}, pill(step.ok ? "pass" : "fail", step.ok ? "ok" : "bad")),
              el("td", {}, step.name),
              el("td", { class: "muted" }, step.detail || ""))))),
            el("p", {}, `Workers that would apply: ${result.workers}`),
            result.steps.some((step) => step.fix === "engine_settings") ? engineSettingsHint() : null);
        } catch (error) {
          refill(output, el("p", { class: "error" }, error.message));
        } finally { button.disabled = false; button.textContent = label; }
      } }, "Test connection")),
    output);
}

// Rented capacity is five screens' worth of settings; one long page hid which belonged to
// what. Each tab answers one question an operator comes here with, and has its own address so
// Back works and a tab can be linked to.
const RENTED_TABS = [
  { id: "hosts", label: "Hosts", about: "What this pool is renting now, what it costs, and renting one more by hand." },
  { id: "engine", label: "Profiles", about: "What each machine this pool rents holds — its models, each with the variant it fetches — and the engine, image and start they run with." },
  { id: "finding", label: "Finding machines", about: "What the pool looks for on the market, and the live market those settings let through — try values here before saving them." },
  { id: "scaling", label: "Scaling", about: "How many machines at most, how much per hour at most, and how the pool decides when to rent another." },
  { id: "teardown", label: "Tear-down", about: "When an unused or failing machine is paused, destroyed or given up." },
];
// Which tabs read the saved settings. Opening one never searches the market: the provider
// counts every offer a search returns against a daily quota (D120), so the console searches
// only when the operator presses "Search the market" or "Try these".
const RENTED_TABS_WITH_MARKET = new Set(["finding", "scaling", "teardown"]);

function rentedTabs(current) {
  return el("div", { class: "tabs" }, ...RENTED_TABS.map((tab) => el("a", {
    href: `#rented/${tab.id}`, ...(tab.id === current ? { class: "active" } : {}),
  }, tab.label)));
}

screens.rented = async (status) => {
  // Provider accounts are on the Providers screen, beside hosted APIs: one place to add any
  // provider. An old link to the tab that held them goes there.
  if (state.sub === "providers") { location.hash = "#providers"; return []; }
  // A pool that rents nothing yet is shown how to begin, never a dead end (S13): an account
  // on Providers first, then renting set up here (S14, D172). Until both ceilings are set the
  // pool rents nothing, and this screen is only that.
  if (!status.provider || (status.renting && !status.renting.set_up)) {
    let view;
    try {
      view = await api.renting();
    } catch (error) {
      return [el("h1", {}, "Rented capacity"), el("p", { class: "error" }, error.message)];
    }
    if (!view.account) return [el("h1", {}, "Rented capacity"),
      el("div", { class: "panel" },
        el("p", {}, "This pool rents no machines yet. Add the provider account it would rent from on Providers, then set up renting here; nothing is rented until a lease with a dollar cap asks for it."),
        el("button", { class: "primary", onclick: () => { location.hash = "#providers"; } }, "Go to Providers"))];
    return [el("h1", {}, "Rented capacity"), ...rentingSetup(view)];
  }
  // With no tab named it opens on Hosts — what is being paid for now.
  const tab = RENTED_TABS.find((t) => t.id === (state.sub || "hosts")) || RENTED_TABS[0];
  const market = RENTED_TABS_WITH_MARKET.has(tab.id) ? await api.market(1, null, false).catch((e) => ({ error: e.message })) : null;
  const head = [el("h1", {}, "Rented capacity"), rentedTabs(tab.id), el("p", { class: "muted tab-about" }, tab.about)];
  if (tab.id === "engine") return [...head, ...engineSection(status)];
  if (tab.id === "finding") return [...head, ...searchSection(market), ...marketSection(market)];
  if (tab.id === "scaling") return [...head, limitsPanel(status), ...allocationSection(market)];
  if (tab.id === "teardown") return [...head, ...teardownSection(market)];
  return [...head, ...await rentedHostsTab(status)];
};

// Setting up renting, once a provider account is in (S14, D172): the two ceilings no machine
// is rented without, the engine rented machines run, and the models they are rented for —
// offering only models that engine has a build of, and saying why each other is left out.
function rentingSetup(view) {
  // Renting starts as the account is saved (D173): this says only why it could not.
  const restart = view.restart_needed
    ? el("p", { class: "error" }, `${view.problem || "Renting is in this pool's file but not running"}. Put it right, or restart the pool.`)
    : null;
  if (view.set_up) return [restart, el("div", { class: "panel" }, el("p", {}, "Renting is set up."))];
  const cur = view.current || {};
  const reach = (engine) => view.engines[engine].can.length;
  // A download ceiling is proposed, not required: unset, a provider's per-GB charge for every
  // model a machine fetches is paid at whatever it asks.
  const f = { disk: cur.min_disk_gb ?? "", hourly: cur.max_all_in_hourly ?? "", download: cur.max_download_per_gb ?? "0.01",
    engine: cur.engine && view.engines[cur.engine] ? cur.engine : (reach("ollama") > reach("vllm") ? "ollama" : "vllm"),
    models: [...(cur.models || [])] };
  const choose = view.models_per_host === "declared" && !view.profiles;
  const panel = el("div", { class: "panel renting-setup" });
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const say = (text) => { problem.textContent = text; problem.hidden = !text; };

  function modelsField() {
    const { can, cannot } = view.engines[f.engine];
    const named = f.engine === "vllm" ? "vLLM" : "Ollama";
    f.models = f.models.filter((m) => can.includes(m));
    const left = Object.entries(cannot).map(([name, why]) => el("li", {}, el("span", { class: "mono" }, name), ` — ${why}`));
    const leftOut = left.length ? el("div", { class: "muted small-text" }, `Not offered on ${named}:`, el("ul", {}, left)) : null;
    if (!choose) {
      return el("div", { class: "field" }, el("span", {}, view.profiles ? "The pool's model profiles say what each rented machine holds." : "Every rented machine holds the pool's whole set."),
        left.length ? el("p", { class: "warn-text" }, `Some of the set cannot be rented on ${named}: choose the other engine, or add a ${named} build on Models.`) : null, leftOut);
    }
    if (!can.length) {
      return el("div", { class: "field" }, el("p", { class: "warn-text" }, `No model of this pool has a build for ${named}. Choose the other engine, or add a ${named} build on Models.`), leftOut);
    }
    const boxes = can.map((name) => {
      const box = el("input", { type: "checkbox", value: name, checked: f.models.includes(name) || undefined });
      box.onchange = () => { f.models = box.checked ? [...f.models, name] : f.models.filter((m) => m !== name); };
      return el("label", { class: "pick" }, box, el("span", { class: "mono" }, name));
    });
    return el("div", { class: "field" }, el("span", {}, "Models machines are rented for"), el("div", { class: "row" }, boxes),
      el("small", { class: "muted" }, "A machine is rented for one of these when its requests wait; the rest stay on your own machines."), leftOut);
  }

  function draw() {
    const disk = el("input", { id: "setup-disk", type: "number", min: "1", step: "1", value: f.disk, required: true });
    disk.oninput = () => { f.disk = disk.value; };
    const hourly = el("input", { id: "setup-hourly", type: "number", min: "0", step: "0.01", value: f.hourly, required: true });
    hourly.oninput = () => { f.hourly = hourly.value; };
    const download = el("input", { id: "setup-download", type: "number", min: "0", step: "0.005", value: f.download });
    download.oninput = () => { f.download = download.value; };
    const engine = el("select", { id: "setup-engine" }, ["vllm", "ollama"].map((e) => el("option", { value: e, selected: f.engine === e || undefined },
      `${e === "vllm" ? "vLLM" : "Ollama"} — ${reach(e)} of the pool's models`)));
    engine.onchange = () => { f.engine = engine.value; say(""); draw(); };
    const save = el("button", { class: "primary", type: "button" }, "Set up renting");
    save.onclick = async () => {
      say("");
      if (!(Number(f.disk) >= 1)) return say("Say the disk each machine is rented with, in GB.");
      if (!(Number(f.hourly) > 0)) return say("Say the most one machine may cost an hour, all-in, in dollars.");
      if (choose && !f.models.length) return say("Tick at least one model machines are rented for.");
      if (f.download !== "" && !(Number(f.download) >= 0)) return say("The download ceiling is dollars per GB — or leave it empty for none.");
      const body = { min_disk_gb: Number(f.disk), max_all_in_hourly: Number(f.hourly), engine: f.engine,
        ...(f.download !== "" ? { max_download_per_gb: Number(f.download) } : {}), ...(choose ? { models: f.models } : {}) };
      save.disabled = true;
      try {
        const done = await withRetype((confirm) => api.setUpRenting({ ...body, ...(confirm ? { confirm } : {}) }), "Set up renting?");
        if (done) { await refresh(); return; }
      } catch (error) {
        say(error.message);
      }
      save.disabled = false;
    };
    refill(panel, 
      el("h2", {}, "Set up renting"),
      el("p", { class: "muted" }, "The provider account is in. Before any machine is rented, say what one may be: no lease that rents opens until both numbers below are set, and every rental is still under a lease with a dollar cap."),
      el("div", { class: "field" }, el("label", { for: "setup-disk" }, "Disk each machine is rented with (GB)"), disk,
        el("small", { class: "muted" }, "Enough for the models a machine holds; only machines offering this much are considered.")),
      el("div", { class: "field" }, el("label", { for: "setup-hourly" }, "The most one machine may cost an hour, all-in ($)"), hourly,
        el("small", { class: "muted" }, "No bid or rental goes above it.")),
      el("div", { class: "field" }, el("label", { for: "setup-download" }, "The most a machine's provider may charge per GB downloaded ($)"), download,
        el("small", { class: "muted" }, "Some providers charge for every gigabyte a machine fetches, at the machine's own price — a 20 GB model at $0.014/GB is $0.28. Leave it empty for no ceiling.")),
      el("div", { class: "field" }, el("label", { for: "setup-engine" }, "Engine on rented machines"), engine),
      modelsField(),
      problem,
      el("div", { class: "row" }, save),
      el("p", { class: "muted small-text" }, "Everything else — where to search, scaling, tear-down — appears here once renting is set up."));
  }
  draw();
  return [restart, panel];
}

// Today's use of the provider's daily search quota (D121): counted from the pool's own searches,
// and the provider's own figure once it has refused.
function searchQuotaText(quota) {
  if (!quota) return null;
  const resets = new Date(quota.resets_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const share = quota.limit ? quota.used / quota.limit : 0;
  return el("span", { class: quota.exhausted ? "error" : share >= 0.8 ? "warn-text" : "muted" },
    quota.exhausted
      ? `search quota used up (${quota.limit.toLocaleString()} offers today) — every search is refused until ${resets}`
      : `search quota: ${quota.used.toLocaleString()} of ${quota.limit.toLocaleString()} offers used today (${Math.round(share * 100)}%) · resets at ${resets}`);
}

// Every provider account the pool rents through, one row each (found by the owner: with three
// accounts this panel showed the first alone). Details and changes are on the Providers screen.
function providerPanel(status, view) {
  const rows = view?.connections || [];
  const credential = (c) => {
    const a = c.account;
    if (!c.enabled) return el("span", { class: "muted" }, "off");
    if (!a || !a.state) return el("span", { class: "muted" }, "not asked yet");
    if (a.state === "valid") return pill("valid ✓", "ok");
    return pill(a.state === "refused" ? "refused ✗" : "unreachable", "bad");
  };
  return el("div", { class: "panel" }, el("h2", {}, rows.length === 1 ? "Provider account" : `Provider accounts (${rows.length})`),
    view?.error ? el("p", { class: "error" }, view.error) : null,
    rows.length ? el("table", { class: "compact" },
      el("thead", {}, el("tr", {}, el("th", {}, "account"), el("th", {}, "credential"), el("th", { class: "num" }, "credit"),
        el("th", { class: "num" }, "hosts"), el("th", { class: "num" }, "$/h"))),
      el("tbody", {}, rows.map((c) => el("tr", {},
        el("td", {}, el("strong", {}, c.connection),
          (c.display_name || c.type) && (c.display_name || c.type).toLowerCase() !== c.connection
            ? el("span", { class: "muted" }, ` ${c.display_name || c.type}`) : null,
          c.search_error ? el("div", { class: "warn-text small-text" }, c.search_error)
            : c.search_quota ? el("div", { class: "small-text" }, searchQuotaText(c.search_quota)) : null),
        el("td", {}, credential(c)),
        el("td", { class: "num" }, c.account?.credit != null ? money(c.account.credit) : "—"),
        el("td", { class: "num" }, String((c.rented || 0) + (c.parked ? ` +${c.parked} parked` : ""))),
        el("td", { class: "num" }, c.hourly ? rate(c.hourly) : "—"))))) : el("p", { class: "muted" }, "No provider account yet."),
    // Each provider's own cap margin (D318): what a lease holds back of what is spent there.
    (status.providers || []).length ? el("p", { class: "muted small-text" }, "Cap margin: ", status.providers.map((p) =>
      `${p.connection} ${Number((p.cap_margin * 100).toFixed(1))}%${MARGIN_WHY[p.margin_reason] ? ` (${MARGIN_WHY[p.margin_reason]})` : ""}`).join(", "),
      ".") : null,
    el("p", { class: "muted" }, el("a", { href: "#providers" }, "Provider accounts →")));
}

// Why a provider's cap margin is its wide one (D318), as `margin_reason` names it.
const MARGIN_WHY = {
  reports_none: "reports no charges",
  not_reported: "narrows once it reports a charge",
  paused: "paused",
  unconfigured: "no longer configured",
};

// --- Provider accounts (D130, D134-D136; providers.md §7.1) ---
//
// A card per account, every card laid out alike so two read side by side: who it is, whether it
// is working, its credential, what it holds, what it can and cannot do, and what can be done to
// it. A credential is typed into a dialog, sent once, and dropped from the page as the dialog
// closes.

const providersView = { tests: {}, data: null, secrets: [], focus: null, opened: 0 };

// Hues far enough apart that two providers' lettermarks never read as one.
const LETTERMARK_HUES = [215, 160, 275, 25, 340, 190, 45, 120];

// The providers' own marks the console carries (provider-icons.js, D276), by plug-in type and
// by hosted preset. Without that file every provider still has its lettermark.
const BRAND_MARKS = typeof PROVIDER_ICONS === "undefined" ? { rented: {}, hosted: {} } : PROVIDER_ICONS;

// A provider's icon, the size of the text it stands beside, and hidden from a screen reader: the
// provider's name is always written next to it. A plug-in's own icon first — drawn as an image,
// never as markup, so it can run nothing — then the provider's mark carried with the console,
// then a lettermark in a circle. Nothing is loaded from another site (D276). `p` is a plug-in or
// an account (`type`, `icon`, `display_name`), or a hosted API (`preset`, `display_name`).
function providerIcon(p) {
  const name = p.display_name || p.type || "?";
  if (p.icon) {
    return el("img", { class: "provider-icon", alt: "", "aria-hidden": "true",
      src: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(p.icon)}` });
  }
  const hosted = "preset" in p;
  const marks = (hosted ? BRAND_MARKS.hosted : BRAND_MARKS.rented) || {};
  const key = hosted ? p.preset : p.type;
  const mark = typeof key === "string" && Object.prototype.hasOwnProperty.call(marks, key) ? marks[key] : null;
  if (mark) {
    // A fill is the text's colour, one colour, or [light, dark]: one for each surface.
    const path = ([colour, d]) => (Array.isArray(colour)
      ? svg("path", { d, class: "themed", style: `--light:${colour[0]};--dark:${colour[1]}` })
      : svg("path", { d, fill: colour }));
    return el("span", { class: "provider-icon", "aria-hidden": "true" },
      svg("svg", { viewBox: mark.box, focusable: "false", "fill-rule": mark.evenodd ? "evenodd" : undefined }, mark.paths.map(path)));
  }
  // "Lambda Cloud" → LC, "RunPod" → RP, "Vast.ai" → V.
  // Only words that start with a letter or digit: "OpenAI (ChatGPT)" → OA, not O(.
  const words = name.split(/\s+/).filter((w) => /^[\p{L}\p{N}]/u.test(w));
  const capitals = name.replace(/[^A-Z]/g, "");
  const letters = words.length > 1 ? words[0][0] + words[1][0] : capitals.length > 1 ? capitals.slice(0, 2) : name[0];
  let turn = 0;
  for (const c of String(p.type || name)) turn = (turn * 31 + c.charCodeAt(0)) % 997;
  const hue = LETTERMARK_HUES[turn % LETTERMARK_HUES.length];
  return el("span", { class: "provider-icon lettermark", "aria-hidden": "true" },
    svg("svg", { viewBox: "0 0 24 24", focusable: "false" },
      svg("circle", { cx: "12", cy: "12", r: "12", fill: `hsl(${hue}, 60%, 40%)` }),
      svg("text", { x: "12", y: "12", "text-anchor": "middle", "dominant-baseline": "central", fill: "#fff",
        "font-size": letters.length > 1 ? "10" : "13", "font-weight": "700" }, letters.toUpperCase())));
}

const providerLabel = (p) => (p.display_name && p.display_name !== p.connection ? `${p.display_name} (${p.connection})` : p.connection);

// Small line icons for what a provider can do; drawn here, never fetched.
const CAP_ICON = {
  interruptible: '<path d="M4 12h4l2-6 4 12 2-6h4"/>',
  parkable: '<rect x="7" y="6" width="3" height="12" rx="1"/><rect x="14" y="6" width="3" height="12" rx="1"/>',
  self_terminate: '<circle cx="12" cy="13" r="7"/><path d="M12 13V9M10 3h4"/>',
  interruption_notice: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>',
  reports_charges: '<path d="M6 3h12v18l-3-2-3 2-3-2-3 2z"/><path d="M9 8h6M9 12h6"/>',
  reports_balance: '<circle cx="12" cy="12" r="8"/><path d="M14.5 9.5c-.5-1-1.5-1.5-2.5-1.5-1.4 0-2.5.8-2.5 2s1.1 1.6 2.5 2 2.5.8 2.5 2-1.1 2-2.5 2c-1 0-2-.5-2.5-1.5M12 6.5v1.5M12 16v1.5"/>',
  volumes: '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6"/>',
  copies: '<rect x="8" y="8" width="11" height="11" rx="2"/><path d="M5 15V5h10"/>',
  reports_instance_logs: '<path d="M5 5h14M5 10h14M5 15h9M5 20h6"/>',
  warning: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>',
};
const capIcon = (name) => el("span", { class: "cap-icon", "aria-hidden": "true",
  html: `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${CAP_ICON[name] || ""}</svg>` });

// What a provider can do, in the order an operator weighs it: how it rents, then what keeps
// spending safe, then what makes a host ready sooner. Every provider rents on demand.
const CAPABILITIES = [
  ["interruptible", "Interruptible", "Offers that can be taken away — bid for, or at the provider's spot price. Cheaper."],
  ["parkable", "Park", "A host can be stopped with its disk kept, and started again without downloading."],
  ["interruption_notice", "Interruption warning", "The provider warns before it takes a host back; the pool drains it at once."],
  ["self_terminate", "Dead-man timer", "A host ends itself if the pool goes quiet. Without it, leases here are kept short."],
  ["reports_charges", "Reports charges", "The provider says what each host cost, and spend is reconciled against it."],
  ["reports_balance", "Reports its balance", "The provider says what is left in the account; nothing new is rented once it would not cover an hour of what runs there."],
  ["volumes", "Keeps models", "Storage that outlives a host, so a later host can take its models from it instead of downloading them."],
  ["copies", "Copies between hosts", "A new host takes its models from a sibling instead of the hub."],
  ["reports_instance_logs", "Boot logs", "A host that never answered says why."],
];

// Two rows, said in words: what it can do, and what it cannot — never told apart by style alone.
function capabilityRows(capabilities, { compact = false } = {}) {
  const has = CAPABILITIES.filter(([key]) => (capabilities || {})[key]);
  const lacks = CAPABILITIES.filter(([key]) => !(capabilities || {})[key]);
  const chip = ([key, label, about], on) => {
    const warn = !on && key === "self_terminate";
    // How far kept storage reaches is what decides whether it helps (D139).
    const reach = key === "volumes" && on ? (capabilities.volume_reach === "data_center" ? " — in a data center" : " — on one machine") : "";
    return el("li", { class: `cap-chip${on ? "" : " off"}${warn ? " warn" : ""}`, title: about },
      capIcon(warn ? "warning" : key), warn ? "No dead-man timer" : label + reach);
  };
  const row = (title, list, on) => el("div", { class: "cap-row" },
    el("span", { class: "cap-row-title" }, title),
    list.length ? el("ul", { class: "cap-chips", "aria-label": title }, list.map((c) => chip(c, on)))
      : el("span", { class: "muted small-text" }, on ? "none declared" : "nothing missing"));
  return el("div", { class: "cap-rows" }, row("Can", has, true), compact ? null : row("Cannot", lacks, false));
}

// The one thing to know first about an account: a state, with what it means for what it holds.
function providerHealth(p) {
  const holds = p.holds > 0 ? ` — ${p.holds} host${p.holds === 1 ? "" : "s"} held there` : "";
  const account = p.account || {};
  const credential = p.credential || {};
  if (!p.configured) return { key: "removed", tone: "parked", label: `Removed — still releasing${holds}` };
  if (credential.source === "missing") return { key: "credential", tone: "bad", label: `Needs a credential${holds}` };
  if (credential.source === "withheld") return { key: "credential", tone: "warn", label: `Credential not sent to this endpoint${holds}` };
  if (account.state === "refused") return { key: "credential", tone: "bad", label: `Credential refused${holds}` };
  if (account.state === "unreachable") return { key: "unreachable", tone: "warn", label: "Cannot be reached" };
  if (!p.enabled) return { key: "off", tone: "disabled", label: `Off${holds}` };
  if (p.pending) return { key: "pending", tone: "warn", label: "Not renting — a change could not be applied" };
  if (!account.state || account.state === "unknown") return { key: "unchecked", tone: "warn", label: "Not checked yet" };
  if (p.search_quota && p.search_quota.exhausted) return { key: "quota", tone: "warn", label: "Search quota used up" };
  if (p.search_error) return { key: "failing", tone: "warn", label: "Searches failing" };
  return { key: "searching", tone: "ok", label: "Searching" };
}

function credentialLine(p) {
  const c = p.credential || {};
  const account = p.account || {};
  const when = (ts) => new Date(ts * 1000).toLocaleDateString([], { month: "short", day: "numeric" });
  const where = c.source === "stored" ? `saved ${when(c.set_at)}`
    : c.source === "environment" ? `from ${c.variable} in the supervisor's environment`
    : c.source === "plugin" ? "read by the plug-in itself"
    : c.source === "withheld" ? `${c.variable || "the environment's"} is never sent to an endpoint a setting names — type one in`
    : c.variable ? `none — type one in, or set ${c.variable}` : "none — type one in";
  const verdict = c.source === "missing" || c.source === "withheld" ? null
    : account.state === "valid" ? pill("valid", "ok")
    : account.state === "refused" ? pill("refused", "bad")
    : account.state === "unreachable" ? pill("unreachable", "warn") : null;
  return el("div", {},
    verdict, verdict ? " " : null, el("span", {}, where),
    account.state === "valid" && account.credit != null ? el("span", { class: "muted" }, ` · ${dollars(account.credit)} credit`) : null,
    c.cleared_at ? el("div", { class: "warn-text" }, "The credential saved earlier was deleted: the account's endpoint changed after it was saved.") : null,
    c.source !== "missing" && account.state !== "valid" && account.detail ? el("div", { class: "muted" }, account.detail) : null);
}

function quotaMeter(quota) {
  if (!quota) return el("span", { class: "muted" }, "no daily search quota");
  const share = quota.limit ? Math.min(1, quota.used / quota.limit) : 0;
  return el("div", {},
    el("div", { class: `burn${quota.exhausted ? " bad" : share >= 0.8 ? " warn" : ""}`, role: "img",
      "aria-label": `${Math.round(share * 100)}% of today's search quota used` }, el("div", { style: `width:${Math.round(share * 100)}%` })),
    el("div", { class: "muted small-text" }, searchQuotaText(quota)));
}

function holdingLine(p) {
  const parts = [];
  if (p.rented) parts.push(`${p.rented} rented`);
  if (p.parked) parts.push(`${p.parked} parked`);
  if (p.volumes) parts.push(`${p.volumes} model volume${p.volumes === 1 ? "" : "s"}`);
  if (p.held_back) parts.push(`${p.held_back} waiting for the account to answer after a restart`);
  return el("div", {}, parts.length ? parts.join(" · ") : el("span", { class: "muted" }, "nothing"),
    p.hourly ? el("span", { class: "muted" }, ` · ${rate(p.hourly)}${p.volumes ? " with storage" : ""}`) : null);
}

function testResults(steps) {
  const mark = { passed: "✓", failed: "✗", warning: "!", skipped: "–" };
  const tone = { passed: "ok", failed: "bad", warning: "warn", skipped: "disabled" };
  const label = { credential: "Credential", search: "A search", instances: "This pool's hosts there", capabilities: "Capabilities" };
  return el("ol", { class: "steps" }, steps.map((s) => el("li", { class: `step ${s.status}` },
    el("span", { class: `pill ${tone[s.status] || ""}`, role: "img", "aria-label": s.status }, mark[s.status] || "?"),
    el("div", {}, el("strong", {}, label[s.step] || s.step), el("div", { class: "muted" }, s.detail)))));
}

// What is left in a provider account (D188): read from the provider, typed by the operator and
// counted down by what the pool spends there, or unknown — always said which, and as of when.
const BALANCE_SOURCE = { provider: "reported by the provider", typed: "set" };
const shortWhen = (ts) => new Date(ts * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

function balanceLine(b, name) {
  if (!b) return el("span", { class: "muted" }, "—");
  const button = el("button", { class: "small", onclick: () => balanceDialog(b, name) },
    b.typed ? "Change" : "Type it");
  const asked = b.read && b.read.detail ? el("div", { class: "warn-text small-text" }, b.read.detail) : null;
  if (b.source === "unknown") {
    return el("div", { class: "balance", "data-balance": b.account },
      el("span", { class: "muted" }, b.can_read ? "not read yet" : "not known — its provider's API says none"), " ", button,
      asked, !asked && b.note ? el("div", { class: "muted small-text" }, b.note) : null);
  }
  const out = b.estimate <= 0;
  return el("div", { class: "balance", "data-balance": b.account },
    el("span", { class: out ? "error" : "" }, `about ${dollars(b.estimate)} left`),
    el("span", { class: "muted" }, ` — ${dollars(b.amount)} ${BALANCE_SOURCE[b.source]} on ${shortWhen(b.as_of)}, less ${dollars(b.spent_since)} spent here since`),
    " ", button,
    el("div", { class: "muted small-text" }, b.source === "typed"
      ? "An estimate: what anything else spends with the same account is not counted. Type it again after topping up."
      : "An estimate between reads: the provider is asked every 15 minutes."),
    asked);
}

function balanceDialog(b, name) {
  const { dialog } = providerDialog();
  const input = el("input", { id: "balance-usd", type: "number", min: "0", step: "0.01", required: true,
    value: b.typed ? b.typed.usd : "", "aria-describedby": "balance-usd-hint" });
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const usd = Number(input.value);
    if (input.value === "" || !Number.isFinite(usd) || usd < 0) { problem.textContent = "A number of dollars, 0 or more."; problem.hidden = false; return; }
    try {
      await api.setBalance(b.kind, b.id, usd);
      dialog.close();
      await refresh();
    } catch (error) {
      problem.textContent = error.message; problem.hidden = false;
    }
  };
  const clear = b.typed ? el("button", { type: "button", onclick: async () => {
    try { await api.clearBalance(b.kind, b.id); dialog.close(); await refresh(); } catch (error) { problem.textContent = error.message; problem.hidden = false; }
  } }, "Clear it") : null;
  fill(form,
    dialogTitle(`What is left at ${name}`),
    el("div", { class: "field" }, el("label", { for: "balance-usd" }, "Dollars left in the account now"), input,
      el("small", { id: "balance-usd-hint", class: "muted" },
        "As the provider's own page shows it. The pool counts it down by what it spends there from now; at $0 it stops sending there "
        + (b.kind === "hosted" ? "(Money is back, or a new figure, sends there again)." : "and rents nothing new there; machines already running are not stopped."),
        " Other uses of the same account are not counted: type it again after topping up.")),
    problem,
    el("div", { class: "row wizard-nav" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), clear,
      el("button", { class: "primary", type: "submit" }, "Save")));
  refill(dialog, form);
  dialog.showModal();
  input.focus();
}

function providerCard(p, data) {
  const health = providerHealth(p);
  const c = p.credential || {};
  const tested = providersView.tests[p.connection];
  const actions = [], aside = [], reasons = [];
  if (p.configured) {
    actions.push(el("button", { class: "small", onclick: (e) => testSaved(e.target, p) }, "Test connection"));
    if (c.can_type) {
      actions.push(el("button", { class: `small${c.source === "missing" ? " primary" : ""}`, disabled: !data.secure_transport || undefined,
        onclick: () => credentialDialog(p, data) }, c.source === "stored" ? "Replace credential" : "Type in a credential"));
      const orSet = c.variable ? "; or set " + c.variable + " in the supervisor's environment" : "";
      if (!data.secure_transport) reasons.push(`A credential can be typed in only over HTTPS or on the pool's own machine${orSet}.`);
    }
    actions.push(el("button", { class: "small", onclick: (e) => toggleProvider(e.target, p) }, p.enabled ? "Turn off" : "Turn on"));
    aside.push(el("button", { class: "small", onclick: () => editProviderDialog(p) }, "Settings"));
    aside.push(el("button", { class: "small danger", disabled: p.holds > 0 || undefined,
      onclick: (e) => removeProvider(e.target, p) }, "Remove"));
    if (p.holds > 0) reasons.push(`It holds ${p.holds} host${p.holds === 1 ? "" : "s"} or volume${p.holds === 1 ? "" : "s"}: release them before removing it.`);
  }
  return el("article", { class: `panel provider-card${p.enabled ? "" : " is-off"}`, "data-connection": p.connection,
    "aria-labelledby": `provider-${p.connection}` },
    el("header", { class: "provider-head" },
      el("div", { class: "provider-title" },
        el("h2", { id: `provider-${p.connection}` }, providerIcon(p), p.display_name || p.type),
        el("div", { class: "muted mono" }, `${p.connection === p.type ? p.type : `${p.connection} · ${p.type}`} · rents machines`)),
      el("span", { class: `pill status ${health.tone}`, role: "status" }, health.label)),
    el("div", { class: "kv provider-facts" },
      el("div", { class: "k" }, "credential"), credentialLine(p),
      el("div", { class: "k" }, "search quota"), quotaMeter(p.search_quota),
      el("div", { class: "k" }, "holding"), holdingLine(p),
      p.balance ? el("div", { class: "k" }, "balance") : null,
      p.balance ? balanceLine(p.balance, p.display_name || p.connection) : null,
      p.balance_refusal ? el("div", { class: "k" }, "not renting") : null,
      p.balance_refusal ? el("div", { class: "error" }, p.balance_refusal) : null,
      p.configured ? el("div", { class: "k" }, "model storage") : null,
      p.configured ? keepModelsControl(p) : null,
      p.search_error ? el("div", { class: "k" }, "last search") : null,
      p.search_error ? el("div", { class: "error" }, p.search_error) : null,
      p.pending ? el("div", { class: "k" }, "not applied") : null,
      p.pending ? el("div", { class: "warn-text" }, `${p.pending[0].toUpperCase()}${p.pending.slice(1)}.`) : null),
    capabilityRows(p.capabilities),
    el("div", { class: "provider-actions" }, el("div", { class: "row" }, actions), el("div", { class: "row" }, aside)),
    reasons.length ? el("div", { class: "muted small-text" }, reasons.map((r) => el("div", {}, r))) : null,
    tested ? el("details", { class: "provider-test", open: tested.open || undefined,
      ontoggle: (e) => { tested.open = e.target.open; } },
      el("summary", {}, `Test at ${clock(tested.at)}: `, tested.steps.some((s) => s.status === "failed")
        ? el("span", { class: "error" }, "failed") : tested.steps.some((s) => s.status === "warning")
          ? el("span", { class: "warn-text" }, "passed with a warning") : el("span", { class: "ok-text" }, "passed")),
      testResults(tested.steps)) : null);
}

async function testSaved(button, p) {
  providersView.focus = p.connection;
  await run(button, async () => {
    const answer = await api.testProvider({ connection: p.connection });
    providersView.tests[p.connection] = { at: Date.now() / 1000, steps: answer.steps, open: true };
    await api.providers(true);
  });
}

// A change the plan says must be typed again: asked, then sent again with the typed value.
async function withRetype(send, title) {
  try {
    return await send(undefined);
  } catch (error) {
    const loosening = (error.changes || []).find((c) => c.requires_retype);
    if (!loosening) throw error;
    const ok = await confirmAction({ title, retype: loosening.value, retypeLabel: `Type ${loosening.value} to confirm`,
      body: el("ul", {}, error.changes.map((c) => el("li", {}, c.detail))) });
    if (!ok) return null;
    return await send(loosening.value);
  }
}

// A plan's lines, as every "Saving it will:" shows them.
function planList(changes) {
  return el("div", { class: "plan" }, el("strong", {}, "Saving it will:"),
    changes.length ? el("ul", {}, changes.map((c) => el("li", { class: c.refused ? "error" : "" }, c.refused || c.detail)))
      : el("p", { class: "muted" }, "Change nothing the pool does."));
}

// The plan first, then the write: `send(extra)` is called with { plan_only: true } and its answer's
// changes shown in a confirmation — with the new value to type again where one loosens a limit —
// and, confirmed, sent for real with the file version the plan was made from, so a file changed
// meanwhile is refused rather than written with a change nobody saw. A refused plan is thrown in its
// own words, and nothing is written. null when the operator cancels.
async function planThenSave(send, title, okLabel = "Save") {
  const planned = await send({ plan_only: true });
  const plan = planned.changes || [];
  const based = planned.version ? { plan_version: planned.version } : {};
  const refused = plan.filter((c) => c.refused);
  if (refused.length) throw new Error(refused.map((c) => c.refused).join("; "));
  const loosening = plan.find((c) => c.requires_retype);
  const ok = await confirmAction({ title, okLabel, body: planList(plan),
    ...(loosening ? { retype: loosening.value, retypeLabel: `This loosens a limit: type ${loosening.value} to confirm` } : {}) });
  if (!ok) return null;
  // Asked again only where the pool changed meanwhile and now asks for another value.
  return withRetype((confirm) => send({ ...based, ...(confirm || loosening ? { confirm: confirm || loosening.value } : {}) }), title);
}

// Keep models between hosts (D139): offered only where the provider's storage reaches a data
// center; anywhere else the box is greyed and says why, in the provider's own terms. One short
// line shows; the whole reason is the tooltip.
const KEEP_MODELS_WHY = {
  data_center: "Each workload renting here keeps its models on a volume in its first host's data center. Later hosts there copy them from it, each file checked, instead of downloading. Billed to the workload's lease, whether or not a host has it; deleted when the workload ends. Hosts that start together never wait for it.",
  machine: "keeps a volume on one machine only. It would help only when that same machine is free again, which is rare, and it is billed the whole time.",
  none: "keeps no storage between hosts.",
};

function keepModelsControl(p) {
  const reach = p.volume_reach || "none";
  const can = reach === "data_center";
  const name = p.display_name || p.connection;
  const price = p.volume_price_per_gb_month;
  const short = can
    ? `Later hosts in the same data center copy their models instead of downloading${price != null ? ` · $${Number(price).toFixed(2)} per GB a month` : ""}.`
    : reach === "machine" ? `Not offered for ${name}: its storage stays on one machine.` : `Not offered for ${name}: it keeps no storage between hosts.`;
  const why = can ? KEEP_MODELS_WHY.data_center + (p.volume_note ? ` ${p.volume_note}` : "") : `${name} ${KEEP_MODELS_WHY[reach] || KEEP_MODELS_WHY.none}`;
  const hint = `keep-models-${p.connection}`;
  const box = el("input", { type: "checkbox", id: `keep-models-box-${p.connection}`, checked: (can && p.keep_models) || undefined,
    disabled: !can || undefined, "aria-describedby": hint, title: why, onchange: (e) => setKeepModels(e.target, p) });
  return el("div", { class: `keep-models${can ? "" : " is-disabled"}`, title: why },
    el("label", { class: "keep-models-label" }, box, " Keep models between hosts"),
    el("div", { class: "muted small-text", id: hint }, short, can && p.volume_note ? el("div", {}, p.volume_note) : null));
}

async function setKeepModels(box, p) {
  const on = box.checked;
  const name = providerLabel(p);
  const price = p.volume_price_per_gb_month;
  const example = price != null
    ? ` For example, a workload whose models take 40 GB keeps a volume of about 45 GB: $${(45 * price / 720).toFixed(4)}/h, about $${(45 * price).toFixed(2)} a month while it runs.`
    : "";
  providersView.focus = p.connection;
  providersView.focusSelector = `#keep-models-box-${CSS.escape(p.connection)}`;
  await run(box, async () => {
    const ok = await confirmAction({
      title: on ? `Keep models between hosts at ${name}?` : `Stop keeping models at ${name}?`,
      okLabel: on ? "Keep models" : "Stop keeping them",
      body: on
        ? "Each workload renting here gets a model volume in its first host's data center, sized to its models. It is billed to the workload's lease, whether or not a host has it, and deleted when the workload ends."
          + example + " Later hosts there copy their models from it instead of downloading; that data center is preferred only while it saves more than it costs."
          + (p.volume_note ? ` ${p.volume_note}` : "")
        : "No new model volume is made here. Each one already made is deleted once no host has it, and later hosts download their models.",
    });
    if (!ok) { box.checked = !on; return; }
    try {
      await api.changeProvider(p.connection, { keep_models: on });
    } catch (error) {
      box.checked = !on;  // refused: the box shows what the file says, not what was asked
      throw error;
    }
  });
}

async function toggleProvider(button, p) {
  providersView.focus = p.connection;
  delete providersView.tests[p.connection];
  await run(button, async () => {
    if (p.enabled) {
      const ok = await confirmAction({ title: `Turn off ${providerLabel(p)}?`, okLabel: "Turn off",
        body: "Nothing more is searched or rented there. Its hosts stay until they are released, and are still watched and charged." });
      if (!ok) return;
      await api.changeProvider(p.connection, { enabled: false });
    } else {
      await withRetype((confirm) => api.changeProvider(p.connection, { enabled: true, ...(confirm ? { confirm } : {}) }),
        `Turn on ${providerLabel(p)}?`);
    }
  });
}

async function removeProvider(button, p) {
  await run(button, async () => {
    try {
      await api.removeProvider(p.connection);
    } catch (error) {
      if (!error.changes) throw error;
      const ok = await confirmAction({ title: `Remove ${providerLabel(p)}?`, retype: p.connection, okLabel: "Remove",
        retypeLabel: `Type ${p.connection} to remove it`,
        body: el("div", {}, el("p", {}, "It leaves the pool's file, and its saved credential is deleted. The file keeps its own history."),
          el("ul", {}, error.changes.map((c) => el("li", {}, c.detail)))) });
      if (ok) {
        await api.removeProvider(p.connection, p.connection);
        delete providersView.tests[p.connection];
      }
    }
  });
}

// --- the dialog the add, credential and settings flows share ---

function providerDialog() {
  let dialog = document.getElementById("provider-dialog");
  if (!dialog) {
    dialog = el("dialog", { id: "provider-dialog", class: "provider-dialog", "aria-labelledby": "provider-dialog-title" });
    document.body.append(dialog);
    // Whatever was typed is dropped as the dialog closes, however it closes — the fields of
    // steps no longer on screen included.
    // The close event comes after close() returns: a dialog opened again meanwhile (one Add
    // dialog handing over to the other) has already dropped what the earlier opening held.
    dialog.addEventListener("close", () => {
      if (dialog.open) return;
      for (const input of providersView.secrets) input.value = "";
      providersView.secrets = [];
      providersView.opened += 1;  // anything still in flight for this opening draws nothing
      dialog.replaceChildren();
    });
  }
  // What an earlier opening was typed into is dropped as this one opens; its fields come after.
  for (const input of providersView.secrets) input.value = "";
  providersView.secrets = [];
  // Whatever an earlier opening still has in flight must not draw into this one.
  providersView.opened += 1;
  return { dialog, opening: providersView.opened };
}

const dialogTitle = (...parts) => el("h2", { id: "provider-dialog-title" }, ...parts);

let secretCount = 0;
function secretField(label, hint) {
  const id = `secret-${++secretCount}`;
  const input = el("input", { id, type: "password", autocomplete: "off", spellcheck: "false", "data-secret": "",
    placeholder: "paste it here", "aria-describedby": `${id}-hint` });
  providersView.secrets.push(input);
  const toggle = el("button", { type: "button", class: "small", "aria-pressed": "false", "aria-label": "Show credential", onclick: () => {
    const shown = input.type === "password";
    input.type = shown ? "text" : "password";
    toggle.textContent = shown ? "Hide" : "Show";
    toggle.setAttribute("aria-pressed", String(shown));
  } }, "Show");
  const said = el("small", { id: `${id}-hint`, class: "muted" }, hint);
  // What the credential is, where the plug-in says (an id and a secret, say), before the hint.
  const format = (text) => refill(said, ...(text ? [el("strong", {}, text), " "] : []), hint);
  return { input, format, node: el("div", { class: "field" }, el("label", { for: id }, label),
    el("div", { class: "row tight" }, input, toggle), said) };
}

const SECRET_HINT = "Sent once to this pool and kept by its supervisor in an owner-only file. It is never shown again — not here, not in a log.";

function credentialDialog(p, data) {
  const { dialog } = providerDialog();
  const secret = secretField(`${p.display_name || p.type} credential`, SECRET_HINT);
  secret.format(p.credential_format);
  const result = el("div", { role: "alert" });
  const save = el("button", { class: "primary", type: "submit", disabled: true }, "Test and save");
  secret.input.addEventListener("input", () => { save.disabled = !secret.input.value.trim(); });
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const value = secret.input.value.trim();
    if (!value) return;
    save.disabled = true;
    save.textContent = "testing…";
    try {
      await api.setCredential(p.connection, value);
      delete providersView.tests[p.connection];
      providersView.focus = p.connection;
      dialog.close();
      await refresh();
    } catch (error) {
      refill(result, el("p", { class: "error" }, error.message));
      save.disabled = false;
    } finally {
      save.textContent = "Test and save";
    }
  };
  const stored = (p.credential || {}).source === "stored";
  const deleteSaved = async () => {
    const ok = await confirmAction({ title: `Delete the saved credential for ${providerLabel(p)}?`, okLabel: "Delete",
      body: (p.credential || {}).variable
        ? `The account then takes ${p.credential.variable} from the supervisor's environment, if it is set.`
        : "The account then has no credential." });
    if (!ok) return;
    try {
      await api.removeCredential(p.connection);
      delete providersView.tests[p.connection];
      dialog.close();
      await refresh();
    } catch (error) { refill(result, el("p", { class: "error" }, error.message)); }
  };
  fill(form,
    el("header", { class: "provider-head" }, dialogTitle(`${stored ? "Replace" : "Type in"} the credential for `, providerIcon(p), providerLabel(p))),
    p.holds ? el("p", { class: "muted" }, `The pool holds ${p.holds} host(s) or volume(s) here, so the new credential must see them — a key to another account is refused.`) : null,
    secret.node,
    result,
    stored && p.holds ? el("p", { class: "muted small-text" }, "The saved credential cannot be deleted while the account holds hosts: nothing could then watch or release them. Replace it instead.") : null,
    el("div", { class: "row" },
      el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
      stored && !p.holds ? el("button", { type: "button", class: "danger", onclick: deleteSaved }, "Delete saved credential") : null,
      save));
  refill(dialog, form);
  dialog.showModal();
  secret.input.focus();
}

function editProviderDialog(p) {
  const { dialog } = providerDialog();
  const prior = el("input", { id: "provider-prior", type: "number", min: "0", step: "0.01", value: p.interruption_prior_per_hour ?? "",
    placeholder: "the pool's default", "aria-describedby": "provider-prior-hint" });
  const settings = el("textarea", { id: "provider-settings", class: "mono", rows: "5", spellcheck: "false", "aria-describedby": "provider-settings-hint" },
    JSON.stringify(p.settings || {}, null, 2));
  const note = el("div", { role: "alert" });
  const endpointKeys = p.endpoint_settings || [];
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    let parsed;
    try { parsed = JSON.parse(settings.value || "{}"); } catch { parsed = undefined; }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      refill(note, el("p", { class: "error" }, "Settings are a JSON object, like {} or {\"name\": \"value\"}."));
      return;
    }
    const moved = endpointKeys.filter((k) => JSON.stringify(parsed[k] ?? null) !== JSON.stringify((p.settings || {})[k] ?? null));
    if (moved.length && (p.credential || {}).source === "stored") {
      const ok = await confirmAction({ title: "Delete the saved credential?", okLabel: "Change and delete",
        body: `Changing ${moved.join(", ")} sends requests somewhere else, so when it takes effect — at the supervisor's next restart — the saved credential is deleted rather than sent there. Type it in again then.` });
      if (!ok) return;
    }
    const body = { settings: parsed, interruption_prior_per_hour: prior.value === "" ? null : Number(prior.value) };
    try {
      await api.changeProvider(p.connection, body);
      providersView.focus = p.connection;
      dialog.close();
      await refresh();
    } catch (error) {
      refill(note, el("p", { class: "error" }, error.message));
    }
  };
  fill(form,
    el("header", { class: "provider-head" }, dialogTitle("Settings for ", providerIcon(p), providerLabel(p))),
    el("div", { class: "field" }, el("label", { for: "provider-prior" }, "Interruptions expected per hour"), prior,
      el("small", { id: "provider-prior-hint", class: "muted" }, "For a machine with no history here, how often an interruptible host is taken away. Empty uses the pool's default.")),
    el("div", { class: "field" }, el("label", { for: "provider-settings" }, "Plug-in settings"), settings,
      el("small", { id: "provider-settings-hint", class: "muted" }, endpointKeys.length
        ? `${endpointKeys.join(", ")} — where its requests go — is fixed for this account: to use another, remove the account and add it again. Never put a credential here. Takes effect at once.`
        : "The plug-in's own settings. Never put a credential here. Takes effect at once.")),
    note,
    el("div", { class: "row" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
      el("button", { class: "primary", type: "submit" }, "Save")));
  refill(dialog, form);
  dialog.showModal();
}

// The first step of adding any provider: one list of every provider this pool can add, rented
// and hosted alike, so an operator chooses a provider rather than which dialog to open. Each Add
// dialog draws it with its own tiles for its own kind, and tiles that hand the other kind over.
function providerChoices({ rented, hosted }) {
  const r = providersView.data, h = hostedView.data;
  const offered = r ? r.plugins.filter((p) => p.offered) : [];
  const connected = new Set((r?.connections || []).map((c) => c.type));
  const free = offered.filter((p) => !connected.has(p.type));
  const taken = offered.filter((p) => connected.has(p.type));
  return [
    el("h3", { class: "choice-group" }, "Rent GPU machines", el("span", { class: "muted" }, " — paid by the hour")),
    el("p", { class: "muted small-text" }, "The pool rents machines with your account at a market, starts the engine on them and serves from them. One account per provider."),
    !r ? el("p", { class: "muted" }, "Rented accounts cannot be listed right now.")
      : r.restart_needed ? el("p", { class: "warn-text" }, "A provider account is in this pool's file but not running: put it right, or restart the pool, before adding another.")
        : el("div", { class: "plugin-tiles" }, free.length ? free.map(rented) : el("p", { class: "muted" }, "No other provider plug-in is installed.")),
    r && !r.restart_needed && taken.length ? el("p", { class: "muted small-text" }, `Already connected: ${taken.map((p) => p.display_name).join(", ")}.`) : null,
    el("h3", { class: "choice-group" }, "Hosted model APIs", el("span", { class: "muted" }, " — paid per token")),
    el("p", { class: "muted small-text" }, "Requests go to the provider's API with your key, paid from the hosted budget. One not listed is added as another API of the format it speaks."),
    h ? el("div", { class: "plugin-tiles" }, h.presets.map(hosted)) : el("p", { class: "muted" }, "Hosted APIs cannot be listed right now."),
  ];
}

function pluginTile(p, { chosen = false, busy = false, onclick }) {
  return el("button", { type: "button", class: `plugin-tile${chosen ? " chosen" : ""}`, disabled: busy || undefined, onclick },
    el("div", {}, el("strong", {}, providerIcon(p), p.display_name),
      el("div", { class: "muted small-text" }, busy === p.type ? "Loading…"
        : p.loaded ? p.type : `Separate package ${p.package}${p.version ? ` ${p.version}` : ""}. Choosing it loads its code into the pool.`),
      p.loaded ? capabilityRows(p.capabilities, { compact: true }) : null));
}

function presetTile(p, { chosen = false, onclick }) {
  return el("button", { type: "button", class: `plugin-tile${chosen ? " chosen" : ""}`, onclick },
    el("div", {}, el("strong", {}, providerIcon({ preset: p.id, display_name: p.name }), p.name),
      el("div", { class: "muted small-text" }, p.custom ? p.note : `${hostedFormat(p.engine)} format${p.note ? ` — ${p.note}` : ""}`)));
}

// Add provider: choose → name and credential → test → save, one step on screen at a time.
function addProviderDialog(data, plugin = null) {
  const { dialog, opening } = providerDialog();
  const current = () => providersView.opened === opening && dialog.open;
  // An account is only an account: renting is set up on its own, on Rented capacity (D172).
  const draft = { step: 1, plugin: null, name: "", nameEdited: false, enabled: true, tested: null, problem: null, plan: null, busy: false };
  const secret = secretField("Credential", SECRET_HINT);
  const STEPS = ["Provider", "Account", "Test", "Save"];

  const stepper = () => el("ol", { class: "stepper", "aria-label": "Steps" }, STEPS.map((label, i) =>
    el("li", { class: i + 1 === draft.step ? "current" : i + 1 < draft.step ? "done" : "",
      "aria-current": i + 1 === draft.step ? "step" : undefined }, el("span", { "aria-hidden": "true" }, i + 1), label)));
  const nav = (...buttons) => el("div", { class: "row wizard-nav" },
    el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
    draft.step > 1 ? el("button", { type: "button", onclick: () => { draft.step -= 1; draft.problem = null; draw(); } }, "Back") : null,
    ...buttons);
  const problem = () => (draft.problem ? el("p", { class: "error", role: "alert" }, draft.problem) : null);

  async function pick(p) {
    if (draft.busy) return;
    let chosen = p;
    if (!p.loaded) {
      draft.busy = p.type; draw();
      try { chosen = await api.plugin(p.type); } catch (error) { draft.problem = error.message; }
      draft.busy = false;
      if (!current()) return;
      if (draft.problem) { draw(); return; }
    }
    if (!draft.plugin || draft.plugin.type !== chosen.type) {
      // Another provider: nothing typed for the last one goes to this one.
      secret.input.value = "";
      if (!draft.nameEdited) draft.name = chosen.type;
      draft.tested = null; draft.plan = null;
    }
    draft.plugin = chosen; draft.problem = null; draft.step = 2; secret.format(chosen.credential_format); draw();
  }

  function choose() {
    return [...providerChoices({
      rented: (p) => pluginTile(p, { chosen: draft.plugin?.type === p.type, busy: draft.busy, onclick: () => pick(p) }),
      hosted: (p) => presetTile(p, { onclick: () => { dialog.close(); addHostedDialog(hostedView.data, p); } }),
    }), problem(), nav()];
  }

  function account() {
    const p = draft.plugin;
    const name = el("input", { id: "provider-name", value: draft.name, autocomplete: "off", spellcheck: "false",
      pattern: "[a-z][a-z0-9_\\-]{0,31}", "aria-describedby": "provider-name-hint" });
    name.oninput = () => { draft.name = name.value.trim(); draft.nameEdited = true; };
    const form = el("form", { method: "dialog" });
    form.onsubmit = (event) => {
      event.preventDefault();
      if (!/^[a-z][a-z0-9_-]{0,31}$/.test(draft.name)) { draft.problem = "A lower-case name: letters, digits, - and _, starting with a letter."; draw(); return; }
      if (p.takes_credential && data.secure_transport && !secret.input.value.trim()) { draft.problem = "Paste the account's credential."; draw(); return; }
      draft.problem = null; draft.step = 3; draft.tested = null; draw(); test();
    };
    fill(form,
      el("header", { class: "provider-head" }, el("div", {}, el("strong", {}, providerIcon(p), p.display_name), capabilityRows(p.capabilities, { compact: true }))),
      el("div", { class: "field" }, el("label", { for: "provider-name" }, "Name in this pool"), name,
        el("small", { id: "provider-name-hint", class: "muted" }, "How hosts, spend and decisions name this account. It cannot be reused for another provider later.")),
      p.takes_credential
        ? (data.secure_transport ? secret.node : el("p", { class: "error" }, "Not on HTTPS or the pool's own machine: a credential cannot be sent from here. It can be set in the supervisor's environment instead."))
        : el("p", { class: "muted" }, "This plug-in reads its own credential from its settings or environment."),
      problem(), nav(el("button", { type: "submit", class: "primary" }, "Test it")));
    return [form];
  }

  async function test() {
    let answer;
    try {
      const value = secret.input.value.trim();
      answer = await api.testProvider({ type: draft.plugin.type, ...(value ? { credential: value } : {}) });
    } catch (error) {
      answer = { ok: false, steps: [{ step: "credential", status: "failed", detail: error.message }] };
    }
    if (!current() || draft.step !== 3) return;  // closed, or moved on, meanwhile
    draft.tested = answer;
    draw();
  }

  function testing() {
    if (!draft.tested) return [el("p", { class: "muted", role: "status" }, "Asking the provider…"), nav()];
    const warnings = draft.tested.steps.filter((s) => s.status === "warning");
    const understood = el("input", { id: "provider-understood", type: "checkbox" });
    const next = el("button", { type: "button", class: "primary", disabled: !draft.tested.ok || warnings.length > 0 || undefined,
      onclick: () => { if (warnings.length && !understood.checked) return; draft.step = 4; draft.plan = null; draw(); savePlan(); } }, "Continue");
    understood.onchange = () => { next.disabled = !understood.checked; };
    return [testResults(draft.tested.steps),
      draft.tested.ok && warnings.length ? el("label", { class: "pick option", for: "provider-understood" }, understood,
        `Add it anyway: ${warnings.map((w) => w.detail).join(" ")}`) : null,
      draft.tested.ok ? null : el("p", { class: "error", role: "alert" }, "Fix what failed, then go back and test again."),
      nav(el("button", { type: "button", onclick: () => { draft.tested = null; draw(); test(); } }, "Test again"), next)];
  }

  async function savePlan() {
    let plan;
    try {
      plan = (await api.addProvider({ name: draft.name, type: draft.plugin.type, enabled: draft.enabled, plan_only: true })).changes;
    } catch (error) {
      plan = [{ detail: error.message, refused: error.message }];
    }
    if (!current() || draft.step !== 4) return;
    draft.plan = plan;
    draw();
  }

  function saving() {
    const on = el("input", { id: "provider-on", type: "checkbox", checked: draft.enabled || undefined });
    on.onchange = () => { draft.enabled = on.checked; draft.plan = null; draw(); savePlan(); };
    const save = el("button", { type: "button", class: "primary", disabled: !draft.plan || draft.plan.some((c) => c.refused) || undefined }, "Add provider");
    save.onclick = async () => {
      save.disabled = true;
      const value = secret.input.value.trim();
      const body = { name: draft.name, type: draft.plugin.type, enabled: draft.enabled, ...(value ? { credential: value } : {}) };
      try {
        const done = await withRetype((confirm) => api.addProvider({ ...body, ...(confirm ? { confirm } : {}) }),
          `Add ${draft.plugin.display_name} (${draft.name}) and rent from it?`);
        if (done) {
          providersView.tests[draft.name] = { at: Date.now() / 1000, steps: draft.tested.steps };
          providersView.focus = draft.name;
          dialog.close();
          if (!location.hash.startsWith("#providers")) location.hash = "#providers";
          else await refresh();
          return;
        }
      } catch (error) {
        draft.problem = error.message;
        draw();
        return;
      }
      save.disabled = false;
    };
    const credential = !draft.plugin.takes_credential ? "read by the plug-in itself"
      : secret.input.value.trim() ? "typed in — kept by the supervisor, never shown again" : "from the supervisor's environment";
    return [
      el("div", { class: "kv" },
        el("div", { class: "k" }, "provider"), el("div", {}, providerIcon(draft.plugin), draft.plugin.display_name),
        el("div", { class: "k" }, "name"), el("div", { class: "mono" }, draft.name),
        el("div", { class: "k" }, "credential"), el("div", {}, credential)),
      el("label", { class: "pick option", for: "provider-on" }, on, "Search and rent from it now"),
      el("div", { class: "plan" }, el("strong", {}, "Saving it will:"),
        draft.plan ? el("ul", {}, draft.plan.map((c) => el("li", { class: c.refused ? "error" : "" }, c.refused || c.detail)))
          : el("p", { class: "muted", role: "status" }, "Working out what it changes…")),
      problem(), nav(save)];
  }

  function draw() {
    if (!current() && draft.step !== 1) return;
    const body = draft.step === 1 ? choose() : draft.step === 2 ? account() : draft.step === 3 ? testing() : saving();
    refill(dialog, draft.step === 1 ? dialogTitle("Add a provider")
      : dialogTitle("Add a provider — ", providerIcon(draft.plugin), draft.plugin.display_name), stepper(), ...body.filter(Boolean));
    if (draft.step === 2) (dialog.querySelector("input[data-secret]") || dialog.querySelector("#provider-name"))?.focus();
  }
  dialog.showModal();
  draw();
  if (plugin) pick(plugin);
}

// --- hosted model APIs (S13, D171): added like a rented provider, on the Providers screen ---
//
// A card per hosted API: who it is, whether it is serving, its key's state, the models it offers
// under the names apps ask for and what each costs, and what it has cost. Its key is typed into
// a dialog, sent once, and dropped from the page as the dialog closes — as a rented account's is.

const hostedView = { tests: {}, data: null };

// The provider's prices — never limits: budgets are each app's, set on its workload (D165).
const PRICE_FIELDS = [
  { key: "input", label: "$/1M in", hint: "The provider's price: $ per million input tokens" },
  { key: "cached_input", label: "$/1M cached", hint: "The provider's price: $ per million input tokens read from its cache" },
  { key: "cache_write", label: "$/1M cache write", hint: "The provider's price: $ per million input tokens written to its cache (Anthropic's format needs it)" },
  { key: "output", label: "$/1M out", hint: "The provider's price: $ per million output tokens" },
];
// What else a hosted model may do, and the prices each is held at before it is sent (S21).
const MEDIA_PRICE_FIELDS = {
  image: [
    { key: "per_image", label: "$/picture", hint: "The provider's price for one picture at its dearest size and quality — what each request is held at" },
    { key: "per_image_in", label: "$/picture in", hint: "The provider's price for each picture sent in to be edited, where it charges for that" },
    { key: "input", label: "$/1M text in", hint: "The provider's price: $ per million tokens of the prompt" },
    { key: "image_input", label: "$/1M image in", hint: "The provider's price: $ per million image tokens sent in" },
    { key: "image_output", label: "$/1M image out", hint: "The provider's price: $ per million image tokens made, where its answer counts them" },
  ],
  speech: [
    { key: "per_million_characters", label: "$/1M chars", hint: "The provider's price: $ per million characters spoken" },
    { key: "per_second", label: "$/second", hint: "The provider's price: $ per second of audio — charged at the longest the text could take" },
  ],
  realtime: [
    { key: "input", label: "$/1M text in", hint: "The provider's price: $ per million text tokens heard" },
    { key: "cached_input", label: "$/1M cached", hint: "The provider's price: $ per million text tokens heard again from its cache" },
    { key: "output", label: "$/1M text out", hint: "The provider's price: $ per million text tokens said" },
    { key: "audio_input", label: "$/1M audio in", hint: "The provider's price: $ per million audio tokens heard" },
    { key: "cached_audio_input", label: "$/1M audio cached", hint: "The provider's price: $ per million audio tokens heard again from its cache" },
    { key: "audio_output", label: "$/1M audio out", hint: "The provider's price: $ per million audio tokens said" },
    { key: "image_input", label: "$/1M image in", hint: "The provider's price: $ per million image tokens seen" },
  ],
};
// What a model of an OpenAI-format API may do, ticked in the dialog — as many as it does; each
// request is held at the price of what it asks for, read from its path (S21).
const HOSTED_KINDS = [
  { key: "chat", label: "chat" },
  { key: "embed", label: "embeddings" },
  { key: "image", label: "pictures" },
  { key: "speech", label: "speech" },
  { key: "realtime", label: "live voice" },
  { key: "transcribe", label: "transcription" },
  { key: "rerank", label: "ranking" },
];
// What a model that says nothing does: chat and embeddings, as the catalog reads it.
const UNSAID_KINDS = ["chat", "embed"];
const TOKEN_KINDS = ["chat", "embed", "rerank", "transcribe"];
const PER_MINUTE_FIELD = { key: "per_minute", label: "$/minute", hint: "The provider's price: $ per minute of audio transcribed" };
const AUDIO_IN_FIELD = { key: "audio_input", label: "$/1M audio in", hint: "The provider's price: $ per million tokens of sound heard (D232); without it, a request carrying sound is charged its hold" };
// The format a hosted API is reached in, as the console says it (S12, D231).
const hostedFormat = (engine) => ({ "anthropic-api": "Anthropic", "gemini-api": "Gemini" }[engine] || "OpenAI");
// The figures a saved price names beyond the per-token ones the card's columns show.
function mediaPriceWords(price) {
  if (!price || price.plan) return "";
  const words = [];
  const n = (v) => Number(v).toLocaleString(undefined, { maximumFractionDigits: 6 });
  if (price.per_image != null) words.push(`$${n(price.per_image)}/picture`);
  if (price.per_image_in != null) words.push(`$${n(price.per_image_in)}/picture in`);
  if (price.image_input != null) words.push(`$${n(price.image_input)}/1M image in`);
  if (price.image_output != null) words.push(`$${n(price.image_output)}/1M image out`);
  if (price.per_million_characters != null) words.push(`$${n(price.per_million_characters)}/1M chars`);
  if (price.per_second != null) words.push(`$${n(price.per_second)}/second`);
  if (price.audio_input != null) words.push(`$${n(price.audio_input)}/1M audio in`);
  if (price.cached_audio_input != null) words.push(`$${n(price.cached_audio_input)}/1M audio cached`);
  if (price.audio_output != null) words.push(`$${n(price.audio_output)}/1M audio out`);
  if (price.per_minute != null) words.push(`$${n(price.per_minute)}/minute`);
  return words.join(", ");
}
// The name apps ask for a provider's model by, as first proposed: its id, without the `models/`
// some providers list their ids under (Google's Gemini API) — `gemini-3.5-flash-lite`, not
// `models/gemini-3.5-flash-lite`. The provider is still sent its own id.
const appName = (tag) => (tag.startsWith("models/") ? tag.slice("models/".length) : tag);

// Whether a model's price says what its kind is held at (the catalog's own rule, `Price.prices`).
function pricedForKind(p, kind) {
  const tokens = p.input !== undefined && p.output !== undefined;
  if (kind === "image") return p.per_image !== undefined;
  if (kind === "speech") return p.per_million_characters !== undefined || p.per_second !== undefined;
  if (kind === "realtime") return tokens && p.audio_input !== undefined && p.audio_output !== undefined;
  return tokens || p.per_minute !== undefined;
}
function pricedFor(m) {
  const p = m.price || {};
  if (m.serves && !m.serves.length) return false;  // nothing ticked: it would serve nothing
  if (p.plan) return true;
  return (m.serves || UNSAID_KINDS).every((kind) => pricedForKind(p, kind));
}
// Models with nothing ticked, said before any price: no price can make them serve anything.
function unticked(models) {
  const none = models.filter((m) => m.serves && !m.serves.length);
  return none.length ? `Tick what ${none.map((m) => m.name).join(", ")} ${none.length === 1 ? "does" : "do"}: chat, pictures, speech…` : "";
}
function priceNeeded(m) {
  const p = m.price || {};
  const kind = (m.serves || UNSAID_KINDS).find((k) => !pricedForKind(p, k)) || "chat";
  return {
    image: "the provider's price per picture (its dearest size and quality)",
    speech: "the provider's price per million characters or per second",
    realtime: "the provider's text and audio prices in and out",
  }[kind] || "the provider's input and output prices";
}
// The price fields for what a model does: every ticked kind's, each figure once.
function priceFieldsFor(kinds, format) {
  const fields = [];
  const add = (list) => { for (const f of list) if (!fields.some((g) => g.key === f.key)) fields.push(f); };
  if (kinds.some((k) => TOKEN_KINDS.includes(k)) || !kinds.length) {
    add(PRICE_FIELDS.filter((f) => f.key !== "cache_write" || format === "Anthropic"));
  }
  if (kinds.includes("transcribe")) add([PER_MINUTE_FIELD]);
  for (const kind of ["realtime", "image", "speech"]) if (kinds.includes(kind)) add(MEDIA_PRICE_FIELDS[kind]);
  return fields;
}
const PRICE_SOURCE = {
  provider: "price from the provider's API",
  price_list: "price from LiteLLM's public list — check it",
};

function hostedHealth(h) {
  const c = h.credential || {};
  if (h.disabled) return { label: "out of service", tone: "disabled" };
  if (h.out_of_funds) return { label: "out of money", tone: "bad" };
  if (c.source === "missing") return { label: "needs a key", tone: "warn" };
  if (c.source === "withheld") return { label: "key saved for another server", tone: "warn" };
  if (h.state === "ready") return { label: "serving", tone: "ok" };
  // Added a moment ago: not yet asked whether it answers, which takes a few seconds.
  if (!h.checked && h.state !== "disabled") return { label: "checking…", tone: "warn" };
  if (h.last_error && /refused the key/.test(h.last_error)) return { label: "key refused", tone: "bad" };
  return { label: h.state === "unknown" ? "starting" : "cannot be reached", tone: h.state === "unknown" ? "warn" : "bad" };
}

function hostedKeyLine(h) {
  const c = h.credential || {};
  if (c.source === "environment") return el("div", {}, `from ${c.variable} in the pool's environment`);
  if (c.source === "stored") return el("div", {}, `typed in ${c.set_at ? clock(c.set_at) : ""} — kept by the supervisor, never shown again`);
  if (c.source === "withheld") return el("div", { class: "warn-text" }, c.detail || "saved for another server");
  if (c.variable) return el("div", { class: "error" }, `${c.variable} is not set in the pool's environment`);
  return el("div", { class: "warn-text" }, c.detail || "none yet: type one in");
}

const perMillion = (n) => (n === null || n === undefined ? "—" : `$${Number(n).toLocaleString(undefined, { maximumFractionDigits: 4 })}`);

function hostedModels(h) {
  if (!h.models.length) return el("p", { class: "muted" }, "No model offered yet: choose which of its models apps may ask for.");
  return el("table", { class: "compact" },
    el("thead", {}, el("tr", {}, el("th", {}, "apps ask for"), el("th", {}, "provider's id"),
      ...PRICE_FIELDS.map((f) => el("th", { title: f.hint }, f.label)), el("th", {}, "other prices"))),
    el("tbody", {}, h.models.map((m) => el("tr", {},
      el("td", { class: "mono" }, m.name, m.in_model_set ? null : el("span", { class: "muted" }, " (not in the model set)")),
      el("td", { class: "mono muted" }, m.tag),
      ...(m.price?.plan
        ? [el("td", { colspan: PRICE_FIELDS.length + 1, class: "muted" }, "paid by plan")]
        : [...PRICE_FIELDS.map((f) => el("td", {}, m.price ? perMillion(m.price[f.key]) : "—")),
          el("td", { class: "small-text" }, mediaPriceWords(m.price) || "—")])))),
    el("caption", { class: "muted small-text" }, "The provider's prices, as saved here. Budgets are each app's, on its workload."));
}

function hostedCard(h, data) {
  const health = hostedHealth(h);
  const c = h.credential || {};
  const tested = hostedView.tests[h.id];
  const name = h.provider || h.id;
  const actions = [
    el("button", { class: "small", onclick: (e) => testHosted(e.target, h) }, "Test"),
    c.can_type ? el("button", { class: `small${c.source === "stored" ? "" : " primary"}`, disabled: !data.secure_transport || undefined,
      onclick: () => hostedKeyDialog(h) }, c.source === "stored" ? "Replace key" : "Type in a key") : null,
    el("button", { class: "small", onclick: () => hostedModelsDialog(h) }, "Models and prices"),
    el("button", { class: "small", onclick: (e) => run(e.target, () => api.changeHosted(h.id, { disabled: !h.disabled })) },
      h.disabled ? "Return to service" : "Take out of service"),
  ];
  const aside = [el("button", { class: "small", onclick: () => hostedSettingsDialog(h) }, "Settings"),
    el("button", { class: "small danger", onclick: (e) => removeHosted(e.target, h) }, "Remove")];
  return el("article", { class: `panel provider-card hosted-card${h.disabled ? " is-off" : ""}`, "data-hosted": h.id,
    "aria-labelledby": `hosted-${h.id}` },
    el("header", { class: "provider-head" },
      el("div", { class: "provider-title" },
        el("h2", { id: `hosted-${h.id}` }, providerIcon({ preset: h.preset, display_name: name }), name),
        el("div", { class: "muted mono" }, `${h.provider ? `${h.id} · ` : ""}hosted API, ${h.format} format`)),
      el("span", { class: `pill status ${health.tone}`, role: "status" }, health.label)),
    el("div", { class: "kv provider-facts" },
      el("div", { class: "k" }, "address"), el("div", { class: "mono" }, h.base_url),
      el("div", { class: "k" }, "key"), hostedKeyLine(h),
      el("div", { class: "k" }, "in flight"), el("div", {}, `at most ${h.workers} request${h.workers === 1 ? "" : "s"} at once`),
      el("div", { class: "k" }, "spent"), el("div", {}, `${money(h.spend.today)} today · ${money(h.spend.this_month)} this month`),
      h.balance ? el("div", { class: "k" }, "balance") : null,
      h.balance ? balanceLine(h.balance, name) : null,
      h.format === "Anthropic" ? el("div", { class: "k" }, "caching") : null,
      h.format === "Anthropic" ? el("div", {}, h.cache_prompts ? "prompts cached for 5 minutes unless a request says otherwise" : "requests sent as they came") : null,
      // Serving, but not every model it was given: the provider does not offer these now (D277).
      (h.not_offered || []).length && h.state === "ready" ? el("div", { class: "k" }, "not offered now") : null,
      (h.not_offered || []).length && h.state === "ready" ? el("div", { class: "error mono" }, h.not_offered.join(", ")) : null,
      h.out_of_funds ? el("div", { class: "k" }, "provider said") : null,
      h.out_of_funds ? el("div", { class: "error" }, h.out_of_funds, " ", fundsRestoredButton(h.id)) : null,
      h.last_error && health.tone === "bad" && !h.out_of_funds ? el("div", { class: "k" }, "last error") : null,
      h.last_error && health.tone === "bad" && !h.out_of_funds ? el("div", { class: "error" }, h.last_error) : null),
    hostedModels(h),
    el("div", { class: "provider-actions" }, el("div", { class: "row" }, actions), el("div", { class: "row" }, aside)),
    c.can_type && !data.secure_transport ? el("div", { class: "muted small-text" },
      "A key can be typed in only over HTTPS or on the pool's own machine.") : null,
    tested ? el("details", { class: "provider-test", open: true },
      el("summary", {}, `Test at ${clock(tested.at)}: `, tested.ok ? el("span", { class: "ok-text" }, "passed") : el("span", { class: "error" }, "failed")),
      hostedSteps(tested.steps)) : null);
}

function hostedSteps(steps) {
  return testResults(steps.map((s) => ({ step: { address: "The address", key: "The key", models: "Its models" }[s.step] || s.step,
    status: s.ok ? "passed" : "failed", detail: s.detail })));
}

async function testHosted(button, h) {
  await run(button, async () => {
    const answer = await api.testHosted({ host: h.id });
    hostedView.tests[h.id] = { at: Date.now() / 1000, ok: answer.ok, steps: answer.steps };
  });
}

async function removeHosted(button, h) {
  await run(button, async () => {
    try {
      await api.removeHosted(h.id);
    } catch (error) {
      if (!error.changes) throw error;
      const ok = await confirmAction({ title: `Remove ${h.provider || h.id}?`, retype: h.id, retypeLabel: `Type ${h.id} to confirm`,
        body: el("ul", {}, error.changes.map((c) => el("li", {}, c.detail))), okLabel: "Remove" });
      if (ok) await api.removeHosted(h.id, h.id);
    }
  });
}

// A hosted API's settings: how many requests it is sent at once and, in Anthropic's format,
// whether prompts are cached. Saved through the same plan as any change, and in effect at once.
function hostedSettingsDialog(h) {
  const { dialog } = providerDialog();
  const name = h.provider || h.id;
  const workers = el("input", { id: "hosted-settings-workers", type: "number", min: "1", max: "1000", step: "1",
    value: h.workers, required: true, "aria-describedby": "hosted-settings-workers-hint" });
  const cache = h.format === "Anthropic" ? el("input", { id: "hosted-settings-cache", type: "checkbox", checked: h.cache_prompts || undefined }) : null;
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const n = Number(workers.value);
    if (!Number.isInteger(n) || n < 1 || n > 1000) { problem.textContent = "A whole number from 1 to 1000."; problem.hidden = false; return; }
    const body = {};
    if (n !== h.workers) body.workers = n;
    if (cache && cache.checked !== h.cache_prompts) body.cache_prompts = cache.checked;
    if (!Object.keys(body).length) { dialog.close(); return; }
    try {
      const done = await withRetype((confirm) => api.changeHosted(h.id, { ...body, ...(confirm ? { confirm } : {}) }), `Change ${name}?`);
      if (done) { dialog.close(); await refresh(); }
    } catch (error) {
      problem.textContent = error.message; problem.hidden = false;
    }
  };
  fill(form,
    el("header", { class: "provider-head" }, dialogTitle("Settings for ", providerIcon({ preset: h.preset, display_name: name }), name)),
    el("div", { class: "field" }, el("label", { for: "hosted-settings-workers" }, "Requests at once"), workers,
      el("small", { id: "hosted-settings-workers-hint", class: "muted" },
        "The most this pool sends it at the same time; more wait their turn. The provider's own rate limits still apply. Takes effect at once.")),
    cache ? el("label", { class: "pick option", for: "hosted-settings-cache" }, cache,
      "Cache prompts — Anthropic charges less for a repeated prompt; a request can still say otherwise") : null,
    problem,
    el("div", { class: "row wizard-nav" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
      el("button", { class: "primary", type: "submit" }, "Save")));
  refill(dialog, form);
  dialog.showModal();
  workers.focus();
}

function hostedKeyDialog(h) {
  const { dialog } = providerDialog();
  const secret = secretField(`${h.provider || h.id} key`, SECRET_HINT);
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const save = el("button", { type: "submit", class: "primary" }, "Test and save");
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const value = secret.input.value.trim();
    if (!value) { problem.textContent = "Paste the key."; problem.hidden = false; return; }
    save.disabled = true; save.textContent = "Asking the provider…";
    try {
      const answer = await api.setHostedKey(h.id, value);
      hostedView.tests[h.id] = { at: Date.now() / 1000, ok: true, steps: answer.steps };
      dialog.close();
      await refresh();
    } catch (error) {
      problem.textContent = error.message; problem.hidden = false;
      save.disabled = false; save.textContent = "Test and save";
    }
  };
  const c = h.credential || {};
  fill(form, dialogTitle(`${c.source === "stored" ? "Replace" : "Type in"} the key for ${h.provider || h.id}`),
    el("p", { class: "muted" }, "Tested against the provider's list of models, which costs nothing, before it is kept. ",
      "It is sent only to ", el("span", { class: "mono" }, h.base_url), "."),
    secret.node, problem,
    el("div", { class: "row wizard-nav" },
      el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
      c.source === "stored" ? el("button", { type: "button", class: "danger", onclick: async () => {
        if (!await confirmAction({ title: `Remove the key for ${h.provider || h.id}?`, body: "Requests stop reaching it until a key is typed in again.", okLabel: "Remove key" })) return;
        await api.removeHostedKey(h.id);
        dialog.close();
        await refresh();
      } }, "Remove key") : null,
      save));
  refill(dialog, form);
  dialog.showModal();
  secret.input.focus();
}

// The models step, shared by Add and by Models and prices: each id the provider offers, grouped
// by what it does, with its price where the provider's API or the public price list says it
// (D176). Ticking one opens its panel: the name apps ask for it by, what it does (ticks, filled
// from the list, D230) and its price fields, labelled. Or paid by plan: no price, the plan's own
// limit the cap. Rows keep `.model-row[data-tag]`, the tick for the model first.
const PICKER_GROUPS = [
  { key: "chat", label: "Chat" },
  { key: "image", label: "Pictures" },
  { key: "speech", label: "Speech" },
  { key: "realtime", label: "Live voice" },
  { key: "transcribe", label: "Transcription" },
  { key: "embed", label: "Embeddings" },
  { key: "rerank", label: "Ranking" },
];
// The group a model is listed under: the first of what it does, in the groups' order.
const pickerGroup = (kinds) => PICKER_GROUPS.find((g) => kinds.includes(g.key))?.key || "chat";
const kindWords = (kinds) => kinds.map((k) => HOSTED_KINDS.find((h) => h.key === k)?.label || k).join(" · ");
// A price in one short line, for the list: what an operator compares before ticking anything.
function priceLine(price) {
  if (!price) return "";
  if (price.plan) return "paid by plan";
  const n = (v) => `$${Number(v).toLocaleString(undefined, { maximumFractionDigits: 6 })}`;
  const parts = [];
  if (price.per_image != null) parts.push(`${n(price.per_image)} / picture`);
  if (price.per_million_characters != null) parts.push(`${n(price.per_million_characters)} / M chars`);
  if (price.per_second != null) parts.push(`${n(price.per_second)} / second`);
  if (price.per_minute != null) parts.push(`${n(price.per_minute)} / minute`);
  if (price.audio_input != null && price.audio_output != null) parts.push(`audio ${n(price.audio_input)} / ${n(price.audio_output)} per M`);
  if (price.input != null && price.output != null) parts.push(`${n(price.input)} / ${n(price.output)} per M`);
  else if (price.image_output != null) parts.push(`${n(price.image_output)} per M image tokens`);
  return parts.join(" · ");
}
function modelsPicker(offered, current, format, proposals = {}) {
  const rows = new Map();
  const ids = [...new Set([...current.map((m) => m.tag), ...offered])].sort();
  const byTag = new Map();
  for (const m of current) { if (!byTag.has(m.tag)) byTag.set(m.tag, []); byTag.get(m.tag).push(m); }
  const proposed = proposals.prices || {};
  const filter = el("input", { type: "search", placeholder: `Filter ${ids.length} model${ids.length === 1 ? "" : "s"}…`, autocomplete: "off" });
  const count = el("span", { class: "muted small-text" });
  const byPlan = el("input", { id: "models-plan", type: "checkbox",
    checked: (current.length ? current.every((m) => m.price?.plan) : Boolean(proposals.paid_by_plan)) || undefined });
  const fieldsFor = (m, tag, kinds, typed = {}) => {
    const from = m?.price && !m.price.plan ? m.price : proposed[tag]?.price?.plan ? null : proposed[tag]?.price;
    const fields = priceFieldsFor(kinds, format);
    // Sound heard, priced apart where the provider counts it apart (Gemini, D232) or a price says it.
    if (kinds.includes("chat") && (format === "Gemini" || from?.audio_input != null)
        && !fields.some((f) => f.key === "audio_input")) fields.push(AUDIO_IN_FIELD);
    return fields.map((f) => {
      const input = el("input", { type: "number", min: "0", step: "any", inputmode: "decimal",
        value: typed[f.key] ?? from?.[f.key] ?? "",
        "aria-label": `${tag}: ${f.hint}`, title: f.hint, placeholder: f.label, class: "price" });
      return { key: f.key, input, field: el("label", { class: "price-field", title: f.hint },
        el("span", { class: "small-text muted" }, f.label), input) };
    });
  };
  const sections = new Map(PICKER_GROUPS.map((g) => [g.key, { ...g, rows: [] }]));
  const updateCount = () => {
    const ticked = [...rows.values()].filter((r) => r.on.checked).length;
    count.textContent = ticked ? `${ticked} ticked` : "none ticked yet";
  };
  for (const tag of ids) {
    const kept = (byTag.get(tag) || [])[0];
    const listed = proposed[tag];
    const on = el("input", { type: "checkbox", checked: kept ? true : undefined, "aria-label": `Offer ${tag}` });
    const name = el("input", { type: "text", value: kept ? kept.name : appName(tag), autocomplete: "off", spellcheck: "false",
      "aria-label": `Name apps ask for ${tag} by`, class: "mono" });
    // What it does: as saved, else as the public list says, else chat and embeddings (D230).
    const startKinds = format === "Anthropic" ? ["chat"] : (kept?.serves || listed?.serves || UNSAID_KINDS);
    const ticks = format === "Anthropic" ? null : HOSTED_KINDS.map((k) => ({
      key: k.key,
      box: el("input", { type: "checkbox", checked: startKinds.includes(k.key) || undefined,
        "aria-label": `${tag} does ${k.label}`, "data-kind": k.key }),
      label: k.label,
    }));
    const kindsOf = () => (ticks ? ticks.filter((t) => t.box.checked).map((t) => t.key) : ["chat"]);
    const kindsText = el("span", { class: "model-kinds-text small-text" });
    const listPrice = el("span", { class: "model-list-price small-text muted" });
    const unlisted = !kept && !listed;
    const source = !(kept?.price && !kept.price.plan) && listed && PRICE_SOURCE[listed.source];
    const priceBox = el("div", { class: "price-box" });
    // What its kinds still need before it can be held to a budget, said as it is typed.
    const needs = el("p", { class: "warn-text small-text model-needs" });
    const entry = { on, name, prices: [], priceBox, ticks, kindsOf, kept };
    const drawNeeds = () => {
      const price = Object.fromEntries(entry.prices.filter((p) => p.input.value !== "").map((p) => [p.key, Number(p.input.value)]));
      const model = { serves: kindsOf(), price: byPlan.checked ? { plan: true } : price };
      needs.textContent = !pricedFor(model)
        ? `Needs ${unticked([{ ...model, name: "it" }]) ? "at least one thing it does, ticked" : priceNeeded(model)}.`
        // Anthropic's format: every prompt is cached, which the provider charges for (D170).
        : format === "Anthropic" && !model.price.plan && model.price.cache_write === undefined
          ? "Needs the provider's cache-write price: the pool asks for every prompt to be cached." : "";
      needs.hidden = !needs.textContent || undefined;
    };
    const drawLine = () => {
      kindsText.textContent = kindWords(kindsOf()) + (unlisted ? " (not in the list)" : "");
      kindsText.title = unlisted ? "The public price list does not know this model: check what it does and its price" : "";
      listPrice.textContent = priceLine(kept?.price || listed?.price) || "no listed price";
    };
    const drawPrices = () => {
      const typed = Object.fromEntries(entry.prices.filter((p) => p.input.value !== "").map((p) => [p.key, p.input.value]));
      entry.prices = fieldsFor(kept, tag, kindsOf(), typed);
      priceBox.replaceChildren(...entry.prices.map((p) => p.field),
        ...(source ? [el("span", { class: "muted small-text price-source" }, source)] : []));
      for (const p of entry.prices) p.input.addEventListener("input", drawNeeds);
      drawLine();
      drawNeeds();
    };
    drawPrices();
    for (const t of ticks || []) t.box.onchange = drawPrices;
    const does = ticks ? el("div", { class: "model-kinds" },
      el("span", { class: "small-text muted" }, "What it does"),
      el("div", { class: "kind-ticks" }, ...ticks.map((t) => el("label", { class: "pick small-text" }, t.box, t.label)))) : null;
    const detail = el("div", { class: "model-detail", hidden: !kept || undefined },
      el("label", { class: "name-field" }, el("span", { class: "small-text muted" }, "Apps ask for it as"), name),
      does, priceBox, needs);
    on.onchange = () => {
      detail.hidden = !on.checked;
      row.classList.toggle("on", on.checked);
      updateCount();
      if (on.checked) (byPlan.checked || !entry.prices.length ? name : entry.prices[0].input).focus();
    };
    const row = el("div", { class: `model-row${kept ? " on" : ""}`, "data-tag": tag },
      el("div", { class: "model-line" },
        el("label", { class: "pick model-pick" }, on, el("span", { class: "mono" }, tag)),
        kindsText, listPrice),
      detail);
    entry.row = row;
    entry.drawNeeds = drawNeeds;
    rows.set(tag, entry);
    sections.get(pickerGroup(startKinds)).rows.push(row);
  }
  const groups = [...sections.values()].filter((g) => g.rows.length).map((g) => {
    g.node = el("section", { class: "picker-group" },
      el("h4", {}, g.label, el("span", { class: "muted small-text" }, ` ${g.rows.length}`)), ...g.rows);
    return g;
  });
  const list = el("div", { class: "models-picker" }, ...groups.map((g) => g.node));
  const showPrices = () => {
    for (const r of rows.values()) { r.priceBox.hidden = byPlan.checked || undefined; r.drawNeeds(); }
  };
  byPlan.onchange = showPrices;
  showPrices();
  updateCount();
  filter.oninput = () => {
    const q = filter.value.trim().toLowerCase();
    for (const [tag, r] of rows) r.row.hidden = Boolean(q) && !tag.toLowerCase().includes(q) && !r.on.checked;
    for (const g of groups) g.node.hidden = g.rows.every((row) => row.hidden) || undefined;
  };
  const read = () => {
    const out = [];
    for (const [tag, r] of rows) {
      if (!r.on.checked) continue;
      const price = {};
      if (byPlan.checked) price.plan = true;
      else for (const p of r.prices) if (p.input.value !== "") price[p.key] = Number(p.input.value);
      const serves = r.kindsOf();
      out.push({ name: r.name.value.trim() || r.kept?.name || appName(tag), tag, price,
        ...(r.ticks ? { serves, ticked: true } : {}) });
    }
    return out;
  };
  const node = el("div", { class: "hosted-models" },
    el("div", { class: "picker-head" }, ids.length > 8 ? filter : null, count),
    ids.length ? list : el("p", { class: "muted" }, "The provider listed no models for this key."),
    el("label", { class: "pick option small-text", for: "models-plan" }, byPlan,
      "Paid by plan — a subscription, not per token: its answers count nothing against a budget."),
    el("details", { class: "small-text muted picker-notes" },
      el("summary", {}, "Prices are the provider's, filled from its API or LiteLLM's public price list — check them before saving. More…"),
      el("p", {}, "They are not limits: each app's budget is set on its workload, and the pool's on Hosted budget. ",
        "A picture is held at its price per picture before it is sent: give the price of its dearest size and quality. ",
        "A name another model already has adds this provider to that model. ",
        format === "Anthropic"
          ? "The cache-write price is needed: the pool asks for every prompt to be cached, which the provider charges for once."
          : "The cached price is optional; without it a cached token is charged as input.")),
    proposals.price_list_problem ? el("p", { class: "warn-text small-text" }, `${proposals.price_list_problem[0].toUpperCase()}${proposals.price_list_problem.slice(1)}: type the prices from the provider's page.`) : null);
  return { node, read };
}

async function hostedModelsDialog(h) {
  const { dialog, opening } = providerDialog();
  const pinned = h.models.filter((m) => m.pinned);
  // What the provider offers now, with the prices it or the public list says (D176).
  let proposals = {};
  try { proposals = await api.testHosted({ host: h.id }); } catch { /* the saved list is shown as it is */ }
  if (providersView.opened !== opening) return;
  const picker = modelsPicker(proposals.models?.length ? proposals.models : (h.offered || []), pinned, h.format, proposals);
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const save = el("button", { type: "button", class: "primary" }, "Save");
  save.onclick = async () => {
    const models = picker.read();
    const unpriced = models.filter((m) => !pricedFor(m));
    if (unpriced.length) {
      problem.textContent = unticked(models) || `Give ${unpriced.map((m) => `${m.name} ${priceNeeded(m)}`).join("; ")}, or tick "Paid by plan".`;
      problem.hidden = false;
      return;
    }
    save.disabled = true;
    try {
      const done = await withRetype((confirm) => api.changeHosted(h.id, { models, ...(confirm ? { confirm } : {}) }),
        `Change what ${h.provider || h.id} offers?`);
      if (done) { dialog.close(); await refresh(); return; }
    } catch (error) {
      problem.textContent = error.message; problem.hidden = false;
    }
    save.disabled = false;
  };
  const handWritten = h.models.filter((m) => !m.pinned);
  refill(dialog, dialogTitle(`Models and prices — ${h.provider || h.id}`),
    el("p", { class: "muted" }, "Tick the models apps may ask for, and the name they ask by. A model unticked here is no longer served by this API."),
    (proposals.models?.length || (h.offered || []).length) ? null : el("p", { class: "warn-text" }, "The provider's list of models is not known yet: test it first, or wait for its next check."),
    picker.node,
    handWritten.length ? el("p", { class: "muted small-text" }, `Also served here, from builds written by hand on the Configuration screen: ${handWritten.map((m) => m.name).join(", ")}.`) : null,
    problem,
    el("div", { class: "row wizard-nav" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), save));
  dialog.showModal();
}

function addHostedDialog(data, preset = null) {
  const { dialog, opening } = providerDialog();
  const current = () => providersView.opened === opening && dialog.open;
  const draft = { step: 1, preset: null, id: "", idEdited: false, base_url: "", workers: 4, tested: null, models: [], plan: null, problem: null };
  const secret = secretField("API key", SECRET_HINT);
  const STEPS = ["Provider", "Key", "Test", "Models", "Save"];
  let picker = null;
  const taken = new Set((state.status?.hosts || []).map((h) => h.host_id));
  const stepper = () => el("ol", { class: "stepper", "aria-label": "Steps" }, STEPS.map((label, i) =>
    el("li", { class: i + 1 === draft.step ? "current" : i + 1 < draft.step ? "done" : "",
      "aria-current": i + 1 === draft.step ? "step" : undefined }, el("span", { "aria-hidden": "true" }, i + 1), label)));
  const nav = (...buttons) => el("div", { class: "row wizard-nav" },
    el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"),
    draft.step > 1 ? el("button", { type: "button", onclick: () => { draft.step -= 1; draft.problem = null; draw(); } }, "Back") : null,
    ...buttons);
  const problem = () => (draft.problem ? el("p", { class: "error", role: "alert" }, draft.problem) : null);
  const freeId = (base) => { let id = base, n = 2; while (taken.has(id)) id = `${base}-${n++}`; return id; };

  function pickPreset(p) {
    if (!draft.preset || draft.preset.id !== p.id) {
      secret.input.value = ""; draft.tested = null; draft.plan = null; picker = null;
      draft.base_url = p.base_url;
      if (!draft.idEdited) draft.id = freeId(p.custom ? "" : p.id);
    }
    draft.preset = p; draft.problem = null; draft.step = 2;
  }

  function choose() {
    return [...providerChoices({
      rented: (p) => pluginTile(p, { onclick: () => { dialog.close(); addProviderDialog(providersView.data, p); } }),
      hosted: (p) => presetTile(p, { chosen: draft.preset?.id === p.id, onclick: () => { pickPreset(p); draw(); } }),
    }), problem(), nav()];
  }

  function key() {
    const p = draft.preset;
    const id = el("input", { id: "hosted-id", value: draft.id, autocomplete: "off", spellcheck: "false", "aria-describedby": "hosted-id-hint" });
    id.oninput = () => { draft.id = id.value.trim(); draft.idEdited = true; };
    const url = el("input", { id: "hosted-url", value: draft.base_url, autocomplete: "off", spellcheck: "false", type: "url",
      placeholder: "https://…/v1", readonly: p.custom ? undefined : true, "aria-describedby": "hosted-url-hint" });
    url.oninput = () => { draft.base_url = url.value.trim(); };
    const workers = el("input", { id: "hosted-workers", type: "number", min: "1", max: "1000", value: draft.workers });
    workers.oninput = () => { draft.workers = Number(workers.value) || 4; };
    if (p.key_hint) secret.format(p.key_hint);
    const form = el("form", { method: "dialog" });
    form.onsubmit = (event) => {
      event.preventDefault();
      if (!/^[a-z0-9][a-z0-9_-]{0,39}$/.test(draft.id)) { draft.problem = "A lower-case name: letters, digits, - and _."; draw(); return; }
      if (taken.has(draft.id)) { draft.problem = `There is already a host named ${draft.id}.`; draw(); return; }
      if (!/^https:\/\/|^http:\/\/(127\.0\.0\.1|localhost|\[::1\])[:/]/.test(draft.base_url)) { draft.problem = "The provider's address is an https:// URL: its API base, ending where /models follows."; draw(); return; }
      if (!secret.input.value.trim()) { draft.problem = "Paste the provider's key."; draw(); return; }
      draft.problem = null; draft.step = 3; draft.tested = null; draw(); test();
    };
    fill(form,
      el("header", { class: "provider-head" }, el("div", {}, el("strong", {}, providerIcon({ preset: p.id, display_name: p.name }), p.name),
        el("div", { class: "muted small-text" }, `${hostedFormat(p.engine)} format`))),
      el("div", { class: "field" }, el("label", { for: "hosted-id" }, "Name in this pool"), id,
        el("small", { id: "hosted-id-hint", class: "muted" }, "How hosts, spend and decisions name this API.")),
      el("div", { class: "field" }, el("label", { for: "hosted-url" }, "Address"), url,
        el("small", { id: "hosted-url-hint", class: "muted" }, p.custom ? "The provider's API base: where /models and the chat path follow." : "The provider's own API address.")),
      data.secure_transport ? secret.node : el("p", { class: "error" }, "Not on HTTPS or the pool's own machine: a key cannot be sent from here."),
      el("div", { class: "field" }, el("label", { for: "hosted-workers" }, "Requests at once"), workers,
        el("small", { class: "muted" }, "The most this pool sends it at the same time; the provider's own rate limits still apply.")),
      problem(), nav(el("button", { type: "submit", class: "primary", disabled: !data.secure_transport || undefined }, "Test it")));
    return [form];
  }

  async function test() {
    let answer;
    try {
      answer = await api.testHosted({ engine: draft.preset.engine, base_url: draft.base_url, credential: secret.input.value.trim() });
    } catch (error) {
      answer = { ok: false, steps: [{ step: "address", ok: false, detail: error.message }], models: [] };
    }
    if (!current() || draft.step !== 3) return;
    draft.tested = answer; picker = null;
    draw();
  }

  function testing() {
    if (!draft.tested) return [el("p", { class: "muted", role: "status" }, "Asking the provider for its models…"), nav()];
    return [hostedSteps(draft.tested.steps),
      draft.tested.ok ? null : el("p", { class: "error", role: "alert" }, "Fix what failed, then go back and test again."),
      nav(el("button", { type: "button", onclick: () => { draft.tested = null; draw(); test(); } }, "Test again"),
        el("button", { type: "button", class: "primary", disabled: !draft.tested.ok || undefined,
          onclick: () => { draft.step = 4; draw(); } }, "Choose models"))];
  }

  function models() {
    const format = hostedFormat(draft.preset.engine);
    picker = picker || modelsPicker(draft.tested.models, draft.models, format, draft.tested);
    return [el("p", { class: "muted" }, "Tick the models apps may ask for, and the name they ask by. Their prices are the provider's."),
      picker.node, problem(),
      nav(el("button", { type: "button", class: "primary", onclick: () => {
        draft.models = picker.read();
        const unpriced = draft.models.filter((m) => !pricedFor(m));
        if (unpriced.length) { draft.problem = unticked(draft.models) || `Give ${unpriced.map((m) => `${m.name} ${priceNeeded(m)}`).join("; ")}, or tick "Paid by plan": the pool counts each answer against its app's budget.`; draw(); return; }
        draft.problem = null; draft.step = 5; draft.plan = null; draw(); savePlan();
      } }, "Continue"))];
  }

  const body = () => ({ id: draft.id, engine: draft.preset.engine, base_url: draft.base_url, workers: draft.workers, models: draft.models });

  async function savePlan() {
    let plan;
    try {
      plan = (await api.addHosted({ ...body(), plan_only: true })).changes;
    } catch (error) {
      plan = [{ detail: error.message, refused: error.message }];
    }
    if (!current() || draft.step !== 5) return;
    draft.plan = plan;
    draw();
  }

  function saving() {
    const save = el("button", { type: "button", class: "primary", disabled: !draft.plan || draft.plan.some((c) => c.refused) || undefined }, "Add it");
    save.onclick = async () => {
      save.disabled = true;
      try {
        const done = await withRetype((confirm) => api.addHosted({ ...body(), credential: secret.input.value.trim(), ...(confirm ? { confirm } : {}) }),
          `Add ${draft.preset.name} (${draft.id})?`);
        if (done) {
          hostedView.tests[draft.id] = { at: Date.now() / 1000, ok: true, steps: draft.tested.steps };
          dialog.close();
          await refresh();
          return;
        }
      } catch (error) {
        draft.problem = error.message; draw(); return;
      }
      save.disabled = false;
    };
    return [
      el("div", { class: "kv" },
        el("div", { class: "k" }, "provider"), el("div", {}, providerIcon({ preset: draft.preset.id, display_name: draft.preset.name }), draft.preset.name),
        el("div", { class: "k" }, "name"), el("div", { class: "mono" }, draft.id),
        el("div", { class: "k" }, "address"), el("div", { class: "mono" }, draft.base_url),
        el("div", { class: "k" }, "key"), el("div", {}, "typed in — kept by the supervisor, never shown again"),
        el("div", { class: "k" }, "models"), el("div", {}, draft.models.length ? draft.models.map((m) => m.name).join(", ") : "none yet")),
      el("div", { class: "plan" }, el("strong", {}, "Saving it will:"),
        draft.plan ? el("ul", {}, draft.plan.map((c) => el("li", { class: c.refused ? "error" : "" }, c.refused || c.detail)))
          : el("p", { class: "muted", role: "status" }, "Working out what it changes…")),
      problem(), nav(save)];
  }

  function draw() {
    if (!current() && draft.step !== 1) return;
    const parts = [choose, key, testing, models, saving][draft.step - 1]();
    refill(dialog, draft.step === 1 ? dialogTitle("Add a provider")
      : dialogTitle("Add a provider — ", providerIcon({ preset: draft.preset.id, display_name: draft.preset.name }), draft.preset.name),
    stepper(), ...parts.filter(Boolean));
    if (draft.step === 2) (dialog.querySelector("input[data-secret]") || dialog.querySelector("#hosted-id"))?.focus();
  }
  if (preset) pickPreset(preset);
  dialog.showModal();
  draw();
}

function hostedBudgetDialog(budget) {
  const { dialog } = providerDialog();
  const field = (id, label, value, hint) => {
    const input = el("input", { id, type: "number", min: "0", step: "any", value: value ?? "" });
    return { input, node: el("div", { class: "field" }, el("label", { for: id }, label), input, el("small", { class: "muted" }, hint)) };
  };
  const day = field("budget-day", "Per day ($)", budget?.per_day, "The most hosted APIs may cost in a UTC day.");
  const month = field("budget-month", "Per month ($)", budget?.per_month, "The most in a UTC month. A day or a month is needed, or both.");
  const each = field("budget-request", "Per request ($)", budget?.per_request, "Optional: the most one answer may cost.");
  const wait = field("budget-wait", "Wait for a machine (seconds)", budget?.after_s ?? 5, "How long a request waits for one of the pool's machines before a hosted API takes it. A model no machine serves goes at once.");
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const save = el("button", { type: "button", class: "primary" }, "Save");
  save.onclick = async () => {
    const read = (f) => (f.input.value === "" ? null : Number(f.input.value));
    save.disabled = true;
    try {
      const done = await withRetype((confirm) => api.setHostedBudget({ per_day: read(day), per_month: read(month), per_request: read(each),
        after_s: read(wait) ?? 5, ...(confirm ? { confirm } : {}) }), "Change the hosted budget?");
      if (done) { dialog.close(); await refresh(); return; }
    } catch (error) {
      problem.textContent = error.message; problem.hidden = false;
    }
    save.disabled = false;
  };
  refill(dialog, dialogTitle("Hosted budget"),
    el("p", { class: "muted" }, "What the pool's shared hosted APIs may spend. A request is never sent beyond it: the worst it could cost is held before it goes. A workload's own hosted budget is set on its page."),
    day.node, month.node, each.node, wait.node, problem,
    el("div", { class: "row wizard-nav" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), save));
  dialog.showModal();
}

// The Providers screen: every provider this pool gets capacity from, in one list with one Add
// provider — accounts it rents machines from, paid by the hour, and hosted model APIs, paid per
// token. Found by the owner: a screen in two halves, and a second list of accounts on Rented
// capacity, read as two different things to set up in two places.
screens.providers = async () => {
  const [rented, hosted] = await Promise.all([
    api.providers().catch((error) => ({ error: error.message })),
    api.hosted().catch((error) => ({ error: error.message })),
  ]);
  providersView.data = rented.error ? null : rented;
  hostedView.data = hosted.error ? null : hosted;
  const accounts = rented.error ? [] : rented.connections;
  const apis = hosted.error ? [] : hosted.hosts;
  const b = hosted.error ? null : hosted.budget;
  const count = accounts.filter((p) => p.configured).length + apis.length;
  const working = accounts.filter((p) => providerHealth(p).key === "searching").length
    + apis.filter((h) => hostedHealth(h).tone === "ok").length;
  const burn = accounts.reduce((n, p) => n + (p.hourly || 0), 0);
  const today = apis.reduce((n, h) => n + h.spend.today, 0);
  const secure = (providersView.data || hostedView.data || {}).secure_transport;
  const addButton = () => el("button", { class: "primary", disabled: (!providersView.data && !hostedView.data) || undefined,
    onclick: () => (providersView.data ? addProviderDialog(providersView.data) : addHostedDialog(hostedView.data)) }, "Add provider");
  const limit = b ? [b.per_day ? `${money(b.per_day)} a day` : null, b.per_month ? `${money(b.per_month)} a month` : null,
    b.per_request ? `${money(b.per_request)} a request` : null].filter(Boolean).join(" · ") : "none — hosted APIs serve no shared request";
  const focusAfter = providersView.focus, focusOn = providersView.focusSelector;
  providersView.focus = null;
  providersView.focusSelector = null;
  if (focusAfter) {
    // Back to the control that was used, or the card that was acted on, rather than the top.
    setTimeout(() => (focusOn && document.querySelector(focusOn))?.focus()
      || document.querySelector(`.provider-card[data-connection="${CSS.escape(focusAfter)}"] button`)?.focus(), 0);
  }
  return [
    el("h1", {}, "Providers"),
    el("p", { class: "muted" }, "Where this pool gets capacity beyond its own machines: accounts it rents GPU machines from, paid by the hour, and hosted model APIs, paid per token."),
    el("div", { class: "providers-summary panel" },
      el("div", { class: "summary-stats" },
        el("div", {}, el("div", { class: "stat" }, count), el("div", { class: "muted" }, `provider${count === 1 ? "" : "s"}`)),
        el("div", {}, el("div", { class: "stat" }, working), el("div", { class: "muted" }, "working")),
        el("div", {}, el("div", { class: "stat" }, rate(burn)), el("div", { class: "muted" }, "renting now")),
        el("div", {}, el("div", { class: "stat" }, money(today)), el("div", { class: "muted" }, b?.per_day ? `hosted, of ${money(b.per_day)} today` : "hosted today"))),
      el("div", { class: "summary-actions" },
        el("div", { class: "row" },
          accounts.length ? el("button", { onclick: (e) => run(e.target, async () => { providersView.tests = {}; await api.providers(true); }) }, "Check every account") : null,
          hostedView.data ? el("button", { onclick: () => hostedBudgetDialog(b) }, "Hosted budget") : null,
          addButton()))),
    rented.error ? el("p", { class: "error" }, `Rented accounts: ${rented.error}`) : null,
    hosted.error ? el("p", { class: "error" }, `Hosted APIs: ${hosted.error}`) : null,
    rented.restart_needed ? el("p", { class: "error" }, `${rented.problem || "A provider account is in this pool's file but not running"}. Put it right, or restart the pool.`) : null,
    state.status?.renting && !state.status.renting.set_up ? el("p", { class: "warn-text" },
      "Renting is not set up yet, so nothing is rented. ", el("a", { href: "#rented" }, "Set it up on Rented capacity →")) : null,
    secure === false ? el("p", { class: "warn-text" },
      "This page is not on HTTPS or the pool's own machine, so a credential or key cannot be typed in here. Open the console over HTTPS, or from the pool's machine.") : null,
    count || accounts.length ? el("div", { class: "provider-grid" },
      accounts.map((p) => providerCard(p, rented)), apis.map((h) => hostedCard(h, hosted)))
      : el("div", { class: "panel" }, el("p", {}, "No provider yet: rent GPU machines from a market by the hour, or reach a hosted model API paid per token."), addButton()),
    rented.error ? null : poolKeyPanel(rented.pool_ssh_key),
    el("p", { class: "muted" }, "Rented accounts: one per provider; every rental takes what is expected to cost least per worker-hour across them, "
      + "within the pool's limits on Rented capacity → Scaling. ", `Hosted APIs: within the hosted budget — ${limit}.`),
  ];
};

// The pool's own SSH key (D210): a path on the pool's machine, never the key. A provider whose
// machines hold none of the account's SSH keys is reached with it alone, so turning one on without
// it is refused; the plan says so before anything is written.
const poolKeyView = { typed: null, message: "" };

function poolKeyPanel(key) {
  if (!key) return null;
  const needed = key.needed_by || [], off = key.needed_by_off || [];
  const input = el("input", { id: "pool-ssh-key", class: "mono", size: 40, placeholder: "~/.ssh/id_ed25519",
    value: poolKeyView.typed ?? key.path ?? "", "aria-describedby": "pool-ssh-key-hint",
    oninput: (e) => { poolKeyView.typed = e.target.value; say(""); } });
  // Kept in the view, not the page: the screen is drawn again on status updates.
  const note = el("div", { role: "alert" }, poolKeyView.message ? el("p", { class: "error" }, poolKeyView.message) : null);
  const say = (text) => { poolKeyView.message = text; refill(note, text ? el("p", { class: "error" }, text) : null); };
  const save = async (button, path) => {
    say("");
    if (!path && !key.path) { say("Type the path of the private key first."); return; }
    button.disabled = true;
    try {
      const done = await planThenSave((extra) => api.setSearch({ ssh_key: path, ...extra }),
        path ? "Use this key to reach rented machines?" : "Remove the pool's SSH key?", path ? "Save" : "Remove");
      if (done) { poolKeyView.typed = null; providersView.focusSelector = "#pool-ssh-key"; providersView.focus = "pool-ssh-key"; await refresh(); }
    } catch (error) {
      say(error.message);
    } finally {
      button.disabled = false;
    }
  };
  return el("div", { class: "panel pool-key" },
    el("h2", {}, "The pool's SSH key"),
    el("p", { class: "muted" }, "Some providers put none of your account's SSH keys on the machines they rent, so the pool reaches those ",
      "machines with a key of its own: a private key on the pool's machine, with its public half (.pub) beside it, ",
      "which each machine is given as it starts. Only the path is kept; the key never leaves the pool's machine."),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "now"), el("div", { class: "mono" }, key.path || el("span", { class: "muted" }, "not set")),
      el("div", { class: "k" }, "usable"), key.problem
        ? el("div", { class: needed.length ? "error" : "muted" }, key.path ? key.problem : "no key is set")
        : el("div", {}, pill("yes", "ok"), " the key and its .pub are there"),
      el("div", { class: "k" }, "needed by"), el("div", {}, needed.length || off.length
        ? [needed.join(", "), off.length ? el("span", { class: "muted" }, `${needed.length ? ", " : ""}${off.map((n) => `${n} (off)`).join(", ")}`) : null]
        : el("span", { class: "muted" }, "no provider here: theirs put the account's own keys on their machines"))),
    el("div", { class: "field" }, el("label", { for: "pool-ssh-key" }, "Private key on the pool's machine"),
      el("div", { class: "row tight" }, input,
        el("button", { onclick: (e) => save(e.target, input.value.trim() || null) }, "Save key path"),
        key.path ? el("button", { class: "danger", onclick: (e) => save(e.target, null) }, "Remove") : null),
      el("small", { id: "pool-ssh-key-hint", class: "muted" }, "Saved as rented.ssh_key. Saving shows what it changes first; ",
        "removing it while a provider that needs it is on is refused.")),
    note);
}

function limitsPanel(status) {
  return el("div", { class: "panel" }, el("h2", {}, "Limits"),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "max rented hosts"), el("div", {}, hostLimitControl(status.limits.max_rented_hosts)),
      el("div", { class: "k" }, "per-host ceiling, all-in"), el("div", {}, rate(status.limits.per_host_ceiling),
        // The highest any machine may cost: a profile may state its own ceiling (D393).
        (((status.engine || {}).profiles) || []).some((p) => (p.offer_policy || {}).max_all_in_hourly != null)
          ? el("span", { class: "muted" }, " — the highest, a profile stating its own") : null),
      el("div", { class: "k" }, "overall cap"), el("div", {}, status.limits.max_hourly_burn == null
        ? el("span", { class: "muted" }, `none — bounded at ${rate(status.limits.worst_case_hourly)} by hosts × ceiling`)
        : rate(status.limits.max_hourly_burn))),
    el("p", { class: "muted" }, "Raising either is a configuration change that must be retyped to confirm."));
}

async function rentedHostsTab(status) {
  const accounts = await api.providers().catch((e) => ({ error: e.message }));
  // Read again on opening: the day's search quota (D121) moves with every search, and the
  // status the page holds may be from before the last one.
  status = await api.status().catch(() => status);
  const burn = status.rented.reduce((n, h) => n + (h.bid_hourly || 0), 0);
  return [
    el("div", { class: "grid" },
      providerPanel(status, accounts),
      el("div", { class: "panel" }, el("h2", {}, "Now"),
        el("div", { class: "kv" },
          el("div", { class: "k" }, "rented"), el("div", {}, `${status.rented.length} of at most ${status.limits.max_rented_hosts}`),
          el("div", { class: "k" }, "burning"), el("div", {}, rate(burn),
            el("span", { class: "muted" }, status.limits.max_hourly_burn == null ? "" : ` of ${rate(status.limits.max_hourly_burn)} allowed`)),
          el("div", { class: "k" }, "engine"), el("div", { class: "mono" }, status.engine?.rented || "—",
            el("a", { href: "#rented/engine", class: "muted" }, "  change")),
          el("div", { class: "k" }, "limits"), el("a", { href: "#rented/scaling" }, "on the Scaling tab"))),
      preparePanel()),
    el("h2", {}, "Rented and parked hosts"),
    status.rented.length ? el("table", {},
      el("thead", {}, el("tr", {},
        el("th", {}, "Host"), el("th", {}, "State"), el("th", {}, "Serving"), el("th", {}, "Machine"), el("th", {}, "Rented as"), el("th", { class: "num" }, "Price"),
        el("th", { class: "num" }, "Storage"), el("th", { class: "num" }, "Held"), el("th", { class: "num" }, "Spend"), el("th", {}, ""))),
      el("tbody", {}, status.rented.map((host) => el("tr", {},
        el("td", { class: "mono" }, hostLink(host.host_id)),
        el("td", {}, pill(host.state)),
        // What this machine was bought to serve, and what runs it (D93, D94). A pool buying
        // the wrong thing used to look exactly like one buying the right thing.
        el("td", {}, boughtFor(host)),
        el("td", { class: "muted" }, `${host.machine} · ${host.hardware || ""}${host.country ? ` · ${host.country}` : ""}`,
          host.card_slowed ? el("div", { class: "error" }, "its card has slowed itself down") : null),
        el("td", {}, pricedPill(host), host.connection ? el("div", { class: "muted" }, host.connection) : null),
        el("td", { class: "num" }, rate(host.bid_hourly)),
        el("td", { class: "num" }, rate(host.storage_hourly)),
        el("td", { class: "num" }, `${(host.hours_held ?? 0).toFixed(2)}h`),
        el("td", { class: "num" }, money(host.estimated_spend), el("div", { class: "muted" }, `rep ${money(host.reported_spend)}`)),
        el("td", {}, el("div", { class: "row" },
          el("button", { class: "small", onclick: (e) => run(e.target, () => api.hostAction(host.host_id, "park")) }, "Park"),
          el("button", { class: "small danger", onclick: (e) => run(e.target, () => api.hostAction(host.host_id, "release")) }, "Release")))))))
      : el("p", { class: "muted" }, "Nothing rented."),
  ];
}

// The market, refreshed in place: by the button, and on its own every minute while it is on
// screen. Only this panel is replaced — re-rendering the whole screen would wipe whatever is
// being typed into the Prepare form beside it. And it only asks while it is visible: each
// refresh is a real call to the provider, which is what got the pool rate-limited (D44). A
// refresh during that back-off costs the provider nothing — it reports why, and waits.
// Every parameter the offer search uses, editable here. Trying values is free — the preview
// runs the real pipeline against the live market and saves nothing — and saving goes through
// the file, the plan, and the retype rule, exactly as the Configuration screen does (D51).
const SEARCH_FIELDS = [
  ["offer_policy", "min_gpu_memory_gb", "range", "the card must have at least this much memory", 0, 200, 4],
  ["offer_policy", "min_disk_gb", "range", "the disk each host is rented with — only machines offering this much are considered", 10, 500, 10],
  ["offer_policy", "max_all_in_hourly", "range", "the most this pool pays per host, per hour, all-in with that disk — bids and re-bids stop here", 0.05, 20, 0.05],
  ["offer_policy", "max_all_in_per_gpu", "range", "and per accelerator — a multi-GPU machine is judged by the card, not the bill", 0, 10, 0.05],
  ["offer_policy", "max_download_per_gb", "range", "the most it will pay per GB downloaded — unset, a provider's download charge is paid whatever it is", 0, 0.5, 0.005],
  ["offer_policy", "min_download_mbps", "range", "slower than this and the model set takes too long", 0, 10000, 100],
  ["offer_policy", "min_reliability", "range", "the provider's own score, 0 to 1", 0, 1, 0.01],
  ["offer_policy", "min_driver_version", "text", "the NVIDIA driver this engine image needs — below it the card sits idle and the CPU serves"],
  ["offer_policy", "min_rocm_driver_version", "text", "the same for a machine of AMD's cards, in AMD's own numbering — judged on AMD's cards alone"],
  ["offer_policy", "verified_only", "checkbox", "only machines the provider has verified"],
  ["offer_policy", "allowed_countries", "countries", "only machines in these countries — two-letter codes, or EU for its member states; a machine whose provider does not say its country is then refused"],
  ["offer_policy", "excluded_countries", "countries", "or anywhere but these — one list or the other, not both"],
  ["offer_policy", "exclude_hardware", "list", "refused by name, case-insensitive"],
  ["offer_policy", "avoid_machines", "list", "machine ids to skip — one that keeps failing, say"],
  ["bidding", "premium", "range", "added to the market floor when bidding", 0, 2, 0.01],
  ["bidding", "on_demand_crossover", "range", "past this fraction of the on-demand price, do not bid", 0, 1, 0.01],
  ["bidding", "attempts", "range", "offers to try in one pass before giving up", 1, 20, 1],
];

// How capacity is allocated, editable on the same screen for the same reason (D74): two
// opt-in features that spend money should be visible and changeable where renting is watched,
// not only in a file on the supervisor's machine.
const ALLOCATION_FIELDS = [
  ["dynamic", "target_utilisation", "range", "rent before saturation, not at it: 0.75 keeps a quarter spare", 0.1, 1, 0.05],
  ["dynamic", "window_s", "range", "load must hold this long before the first host is bought", 0, 600, 10],
  ["dynamic", "ramp_factor", "range", "each round asks for this many times the last: 1, 2, 4 …", 1, 4, 0.5],
  ["dynamic", "ramp_backoff_s", "range", "and waits this long after the last round has landed", 0, 900, 30],
  ["dynamic", "max_round", "range", "the most one round may add, however long the load lasts", 1, 16, 1],
  ["dynamic", "min_hosts", "range", "a warm floor kept while a lease is open; 0 spends nothing when quiet", 0, 8, 1],
  ["workers_auto", "enabled", "checkbox", "each host finds its own worker count while it serves"],
  ["workers_auto", "max", "range", "the most any host's engine is launched to run at once", 1, 64, 1],
  ["workers_auto", "min_gain", "range", "a step up must raise throughput by this much to count", 0, 1, 0.01],
  ["workers_auto", "slow_host_factor", "range", "service time this far over the pool's median steps a host down", 1, 5, 0.1],
  ["workers_auto", "replace_bad_value", "checkbox", "give up a host far worse value than the others serving its model, and rent another"],
  ["workers_auto", "replace_above_factor", "range", "worse value means costing this many times the others' median per token", 1.5, 10, 0.5],
  ["workers_auto", "replace_after_s", "range", "and staying that bad this long, in seconds", 60, 3600, 60],
  ["workers_auto", "replace_min_requests", "range", "judged only on at least this many answers", 5, 200, 5],
];

// When a host is given up, and how hard the pool tries first (D86). Sliders, because every
// one of these is a quantity with a sane range and an operator should see where in that range
// they are — not type a number into an empty box and hope.
//   [section, key, kind, why, min, max, step]
const TEARDOWN_FIELDS = [
  ["teardown", "idle_minutes", "range", "no traffic for this long and a host is paused", 0.5, 30, 0.5],
  ["teardown", "destroy_idle_minutes", "range", "and destroyed at this; blank means 2.5x the pause", 0, 120, 1],
  ["teardown", "max_starting_minutes", "range", "its engine never answered — give it up rather than bill for the whole window", 1, 30, 1],
  ["teardown", "max_preparing_minutes", "range", "started, but never finished its model set", 5, 90, 5],
  ["teardown", "max_pull_retrying_minutes", "range", "its image download kept retrying with no layer finishing; 0 never gives up", 0, 60, 1],
  ["teardown", "drain_timeout_s", "range", "how long in-flight requests get once a host is going", 30, 900, 30],
  ["teardown", "deadman_minutes", "range", "the host ends itself after this with no heartbeat and no traffic", 5, 120, 5],
  ["teardown", "deadman_action", "choice", "what it does when it fires", ["destroy", "stop"]],
  ["teardown", "park_when_idle", "checkbox", "pause an unused host rather than destroy it, keeping its models"],
  ["teardown", "max_park_hours", "range", "a parked host is never kept longer than this", 1, 168, 1],
  ["teardown", "min_pull_mbps", "range", "a download slower than this gives the host up", 0, 500, 10],
  ["teardown", "slow_pull_grace_s", "range", "after it has been that slow for this long", 30, 600, 30],
  ["teardown", "pull_attempts", "range", "tries per model before the host is given up", 1, 10, 1],
  ["teardown", "pull_retry_after_s", "range", "wait before the second try; it doubles after", 1, 120, 1],
  ["teardown", "avoid_failed_machine_minutes", "range", "a machine that just failed is skipped for this long", 0, 240, 10],
  ["teardown", "avoid_lost_bid_minutes", "range", "a machine a bid just lost on is not bid on again for this long", 0, 240, 5],
  ["teardown", "avoid_slowed_machine_days", "range", "a machine whose card slowed itself down for heat is not rented again for this many days; 0 has every such machine back", 0, 30, 1],
  ["teardown", "max_hours_without_deadman", "range", "the longest lease allowed where nothing on the host can stop it billing", 0.5, 12, 0.5],
];

const search = { inputs: {}, saved: null, message: "", mode: null };
const teardown = { inputs: {}, saved: null, message: "" };

// A slider an operator can also type into: the handle shows where in the range a value sits,
// the box says exactly what it is. Neither alone is enough — a slider cannot express 12.5 and
// a bare number box does not say whether 30 is high or low.
function slider(value, min, max, step, onchange) {
  const shown = value === null || value === undefined ? "" : String(value);
  const range = el("input", { type: "range", min: String(min), max: String(max), step: String(step),
                              value: shown === "" ? String(min) : shown, style: "width:11rem" });
  const box = el("input", { type: "number", step: String(step), value: shown, style: "width:6rem" });
  range.oninput = () => { box.value = range.value; onchange && onchange(); };
  box.oninput = () => { if (box.value !== "") range.value = box.value; onchange && onchange(); };
  return { row: el("span", { class: "row" }, range, box), read: () => (box.value === "" ? null : Number(box.value)) };
}

// Every configuration row on this screen is built here, so the sections cannot drift apart in
// look or in how their values are read back. `range` is the default for a number with known
// bounds: the handle shows where in the range a value sits, the box says exactly what it is.
function controlFor(kind, value, a, b, c) {
  if (kind === "checkbox") {
    const input = el("input", { type: "checkbox", ...(value ? { checked: true } : {}) });
    return { control: input, read: () => input.checked };
  }
  if (kind === "choice") {
    const input = el("select", {}, ...a.map((v) =>
      el("option", { value: v, ...(String(value) === v ? { selected: true } : {}) }, v)));
    return { control: input, read: () => input.value };
  }
  if (kind === "list" || kind === "countries" || kind === "text") {
    const shown = value === null || value === undefined ? "" : (kind === "text" ? String(value) : value.join(", "));
    const input = el("input", { type: "text", style: "width:17rem", value: shown });
    return {
      control: input,
      read: () => {
        const raw = input.value.trim();
        const listed = raw.split(",").map((t) => t.trim()).filter(Boolean);
        if (kind === "list") return listed;
        // No country named is no limit, which is null: an empty list is refused (D392).
        if (kind === "countries") return listed.length ? listed : null;
        return raw === "" ? null : raw;
      },
    };
  }
  if (kind === "number" || a === undefined) {
    // No bounds to put a handle on — a plain box, rather than a slider that would invent them.
    const shown = value === null || value === undefined ? "" : String(value);
    const input = el("input", { type: "number", step: "any", style: "width:9rem", value: shown });
    return { control: input, read: () => (input.value.trim() === "" ? null : Number(input.value)) };
  }
  const made = slider(value, a, b, c);
  return { control: made.row, read: made.read };
}

// The same row with its explanation under the control rather than beside it — for editors
// whose controls are wide (a list of builds, a long select), where a third column is squeezed
// to a word per line.
function stackedRow(key, label, made, why) {
  return el("tr", {},
    el("td", { class: "mono stacked-label" }, label),
    el("td", {}, made.control, why ? el("div", { class: "muted why" }, why) : null));
}

function configRow(key, label, made, why) {
  return el("tr", {},
    el("td", { class: "mono" }, label),
    el("td", {}, made.control),
    el("td", { class: "muted" }, why));
}

// What would actually be started on a machine this pool rents (D92). Until this existed
// neither the engine nor the image was visible anywhere in the console, and a pool set to one
// engine with an image built for another looked exactly like a correct one — until a host had
// been bought, started the wrong server, and never answered.
// What a rented host was bought to serve, with the engine that serves it. A host bought before
// the pool assigned models holds the whole rented set, and says so rather than showing nothing.
function boughtFor(host) {
  const models = host.bought_for || [];
  const engine = el("div", { class: "muted mono" }, host.engine || "",
    host.profile ? el("span", {}, ` · profile ${host.profile}`) : null);
  if (!models.length) {
    return el("div", {}, el("span", { class: "muted" }, "the whole rented set"), engine);
  }
  return el("div", {}, ...models.map((name) => el("div", { class: "mono" }, name)), engine);
}

function enginePanel(engine) {
  if (!engine) return el("div", { class: "panel" }, el("h2", {}, "Engine"),
    el("p", { class: "muted" }, "This pool's supervisor does not report its engine yet; restart it to see it here."));
  const images = engine.images || [];
  const rows = images.map((i) => el("tr", {},
    el("td", { class: "mono" }, i.image),
    el("td", {}, i.min_driver
      ? el("span", {}, "driver ", el("span", { class: "mono" }, i.min_driver), "+")
      : el("span", { class: "muted" }, "any driver the policy allows")),
    el("td", { class: "muted" }, i.note || "")));
  const several = (engine.in_use || []).length > 1;
  return el("div", { class: "panel" }, el("h2", {}, "Engine"),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "pool default"), el("div", { class: "mono" }, engine.name),
      el("div", { class: "k" }, "rented hosts"), el("div", { class: "mono" }, engine.rented || engine.name,
        several ? el("div", { class: "muted" }, `this pool runs ${(engine.in_use || []).join(" and ")}`) : null),
      el("div", { class: "k" }, "port"), el("div", { class: "mono" }, String(engine.port)),
      el("div", { class: "k" }, "model set"), el("div", {}, engine.models_per_host === "all"
        ? (engine.proxy
            ? "every host holds the whole set — one engine process per model, behind a router on the machine"
            : "every host holds the whole set")
        : "each host holds what it declares; the pool buys a host per model")),
    el("table", {}, el("tbody", {}, ...rows)),
    el("p", { class: "muted" }, images.length > 1
      ? "A machine is rented with the first build its driver can run; one that can run none is refused before it is bid on."
      : "One build for every machine. The driver floor in the search is what keeps an unusable machine out."));
}

// Which engine rented hosts run, and how the pool's models are placed on them (D98). One write,
// because none of these can change alone: an engine switched without its builds, images or start
// command rents machines that can never serve — and the file refuses every half-way state.
const engineEdit = { draft: null, message: "" };

// How one engine's machines start, as the draft edits it (D211): rented.engine's from the
// top-level fields, another's from rented.engine_setup.
function setupDraft(s) {
  return {
    images: (s.images || []).length ? s.images.map((i) => ({ ...i })) : null,
    image: s.image_named || "",
    engine_start: s.engine_start || "",
    engine_options: [...(s.engine_options || [])],
    // Not edited here, and sent back as the file says it: a save never drops what it does not show.
    engine_port: s.port_named ?? null,
  };
}

function engineDraft(status) {
  const e = status.engine || {};
  const rented = e.rented || e.name || "ollama";
  const images = (e.images || []).filter((i) => i.min_driver);
  const made = profilesFromStatus(status, rented);
  const setups = {};
  for (const [engine, s] of Object.entries(e.setups || {})) setups[engine] = setupDraft(s);
  // A supervisor older than D211 says only rented.engine's, in the older fields.
  if (!setups[rented]) {
    setups[rented] = {
      images: images.length ? images.map((i) => ({ ...i })) : null,
      image: e.image || "",
      engine_start: e.engine_start || "",
      engine_options: [...(e.engine_options || [])],
      engine_port: null,
    };
  }
  return {
    // The engine of a build that names none, and of a workload without a profile (rented.engine);
    // each profile runs its own builds' engine (D211).
    rented,
    setups,
    profiles: made.profiles,
    migrated: made.migrated,
    // Models and variants found by searching, new to the pool's file: {model: [{tag, engine, size_gb}]}.
    adds: {},
    // What builds already in the file serve and take, as changed here: {"model|tag": {serves, inputs}}.
    describe: {},
    // Which profile's finder is open, by index; one at a time.
    finding: null,
    // What each engine's start can do, for the save to know whether a split may be sent.
    offers: e.offers || {},
  };
}

// The engine a build runs on as the draft knows it (D211): what it names, or null where it names
// none — such a build goes with whichever engine its profile's other builds run.
function buildEngine(status, d, model, tag) {
  const added = (d.adds[model] || []).find((b) => b.tag === tag);
  if (added) return added.engine || null;
  const known = (status.engine.pool_variants || []).find((v) => v.model === model && v.tag === tag);
  return known && known.marked ? known.engine : null;
}

// The engine a machine rented as this profile runs (D211): the one engine its builds name; a
// profile none of whose builds names one runs rented.engine; an empty one has none yet. Two named
// engines are a mistake the file refuses, said on the card.
function profileEngine(status, d, profile) {
  const named = [...new Set(profile.models.filter((m) => m.build).map((m) => buildEngine(status, d, m.model, m.build)).filter(Boolean))];
  if (named.length > 1) return { engine: null, mixed: named };
  return { engine: named[0] || (profile.models.length ? d.rented : null), mixed: null };
}

// Whether this engine fetches a build named so as written (D211): its own rule, as the server
// publishes it, or any name where it states none.
function fetchable(status, engine, tag) {
  const offer = (status.engine.offers || {})[engine] || {};
  if (!offer.fetch_pattern) return true;
  try { return new RegExp(offer.fetch_pattern).test(tag); } catch (error) { return true; }
}

// The builds naming no engine that rented.engine, as chosen, cannot fetch as written (D211): each in a
// profile none of whose builds names one, so it runs rented.engine. Said before the save is refused.
function defaultEngineWarning(status, d) {
  const cannot = [];
  for (const p of d.profiles) {
    if (p.models.some((m) => m.build && buildEngine(status, d, m.model, m.build))) continue;
    for (const m of p.models) if (m.build && !fetchable(status, d.rented, m.build)) cannot.push(`"${m.build}" in ${p.name}`);
  }
  if (!cannot.length) return null;
  const hint = ((status.engine.offers || {})[d.rented] || {}).fetch_hint || "a build it fetches";
  return el("p", { class: "error default-engine-warning" },
    `${d.rented} cannot fetch ${cannot.join(", ")} as written (it expects ${hint}): `
    + "choose variants that name their engine, or keep the engine these were written for");
}

// The engines a rented machine can run, what a profile may pick builds of (D211).
const rentableEngines = (status, d) => status.engine.rentable || [d.rented];

function engineSection(status) {
  if (!status.engine || !status.provider) return [];
  if (!engineEdit.draft) engineEdit.draft = engineDraft(status);
  engineEdit.status = status;
  const box = el("div", {});
  const draw = () => refill(box, ...profilesTab(status, draw));
  draw();
  const byEngine = Object.values(status.renting?.images_by_engine || {});
  return [...(byEngine.length > 1 ? byEngine.map((i) => imagePanel(i)) : [imagePanel(status.renting?.images)]), box];
}

// Which image new rented machines start from (D177): the engine's newest release, on trial until
// a machine from it serves, or the image the file names. Where machines may be of another
// platform whose image the engine publishes apart (AMD's cards: Ollama's -rocm tag, vLLM's own ROCm
// repository), that platform's release is a line of its own, judged by its own machines (D316,
// D332) — so the two may differ, and it says so.
function imagePanel(images) {
  if (!images) return null;
  if (!images.tracked) {
    return el("div", { class: "panel image-panel" }, el("strong", {}, images.engine ? `Engine image — ${images.engine}: ` : "Engine image: "),
      el("span", { class: "mono" }, images.pinned.join(", ")),
      el("p", { class: "muted small-text" }, "Named in the file, so held to it. Remove rented.image (or set it to latest) to keep machines on the engine's newest release."));
  }
  const ago = (t) => (t ? `${Math.max(1, Math.round((Date.now() / 1000 - t) / 60))} min ago` : "never");
  // A line with a release, or with one dropped, is shown — and one whose other platforms have one,
  // so machines back on the shipped image never hide another maker's release, nor what was dropped.
  const lines = images.lines.filter((l) => l.image || l.dropped.length
    || (l.platforms || []).some((p) => p.image || p.dropped.length));
  const judged = (onTrial, platform) => (onTrial
    ? el("span", { class: "pill warn", title: `Dropped for the one before if two ${platform} machines from it never answer` }, "on trial")
    : el("span", { class: "pill ok" }, "proven"));
  const shippedAs = (image) => [el("span", { class: "mono" }, image), el("span", { class: "muted" }, " shipped")];
  const rows = (l) => {
    const others = l.platforms || [];
    const own = el("li", {},
      l.image ? [el("span", { class: "mono" }, l.image), " ", judged(l.on_trial, l.platform)] : shippedAs(images.shipped),
      others.length ? el("span", { class: "muted" }, ` · ${l.platform} machines`) : null,
      l.min_driver ? el("span", { class: "muted" }, ` · driver ${l.min_driver}+`) : null,
      l.previous ? el("span", { class: "muted" }, ` · before: ${l.previous}`) : null,
      l.dropped.length ? el("span", { class: "warn-text" }, ` · dropped: ${l.dropped.join(", ")}`) : null);
    return [own, ...others.map((p) => el("li", {},
      p.image ? [el("span", { class: "mono" }, p.image), " ", judged(p.on_trial, p.platform)] : shippedAs(p.shipped || `${images.shipped}${p.suffix}`),
      el("span", { class: "muted" }, ` · ${p.platform} machines`),
      p.previous ? el("span", { class: "muted" }, ` · before: ${p.previous}`) : null,
      p.dropped.length ? el("span", { class: "warn-text" }, ` · dropped: ${p.dropped.join(", ")}`) : null,
      p.same_release ? null : el("span", { class: "muted", title: "Each maker's machines follow, and judge, a release of their own" }, ` · another release than ${l.platform} machines'`)))];
  };
  // A line no longer published, held to its last release for older drivers (D341) —
  // shown once a release is followed: until then every machine starts from the shipped image.
  const held = lines.length ? (images.pinned_lines || []).map((p) => el("li", {},
    el("span", { class: "mono" }, p.image), " ",
    el("span", { class: "pill", title: p.note }, "pinned"),
    el("span", { class: "muted" }, ` · driver ${p.min_driver}+, for a machine below the newest release's driver`))) : [];
  return el("div", { class: "panel image-panel" },
    el("strong", {}, `Engine image — ${images.engine}'s newest release`),
    lines.length
      ? el("ul", { class: "plain" }, lines.flatMap(rows))
      : el("p", { class: "muted" }, el("span", { class: "mono" }, images.shipped), " — the engine's shipped image, until the registry answers."),
    held.length ? el("ul", { class: "plain" }, held) : null,
    el("p", { class: "muted small-text" },
      `New machines start from it; running ones keep theirs. Checked ${ago(Math.max(0, ...images.lines.map((l) => l.checked_at || 0)) || null)}.`),
    images.problem ? el("p", { class: "warn-text small-text" }, images.problem) : null);
}

// --- the Profiles tab (D111, D112) ---
//
// One place for what rented machines hold. A profile is a list of rows, each a model and the
// variant a machine fetches for it; every picker on this screen chooses the two together, from
// what the pool already has or from the hub and Ollama's library.

function profilesTab(status, draw) {
  const d = engineEdit.draft;
  const note = el("span", { class: "muted" }, engineEdit.message);
  return [
    el("h2", {}, "Profiles — what each rented machine holds"),
    el("div", { class: "panel" },
      el("p", { class: "muted", style: "margin-top:0" },
        "Each machine runs one engine: its profile's, read from the variants it holds. A profile's variants are one engine's; "
        + "each engine's image and start are under Machine setup."),
      el("div", { class: "row default-engine" },
        el("span", {}, "Builds that name no engine, and workloads without a profile, run on"),
        el("select", { "aria-label": "rented.engine", onchange: (ev) => { d.rented = ev.target.value; d.migrated = false; draw(); } },
          ...[...new Set([d.rented, ...rentableEngines(status, d)])].map((name) =>
            el("option", { value: name, ...(d.rented === name ? { selected: true } : {}) }, name)))),
      defaultEngineWarning(status, d),
      el("p", { class: "muted" },
        "Each machine the pool rents is bought as one ticked profile: one holding a model no host serves yet first, then the one whose requests are waiting most. "
        + "What a profile holds sets the least card and disk the search asks for."),
      d.migrated ? el("p", { class: "muted" },
        "This pool has no profiles yet: below is what it rents today, written as profiles. Saving keeps renting the same until you change them.") : null,
      ...d.profiles.map((profile, i) => profileCard(status, d, profile, i, draw)),
      el("div", { class: "row" },
        el("button", { onclick: () => {
          d.migrated = false;  // no longer what the pool rents today
          d.profiles.push({ name: `profile ${d.profiles.length + 1}`, rented: true, several: false, models: [] });
          d.finding = d.profiles.length - 1;
          finder.reset();
          draw();
        } }, "+ New profile"),
        d.profiles.some((p) => p.rented) ? null : el("span", { class: "error" }, "tick at least one profile to rent as"))),
    machineSetup(status, d, draw),
    el("div", { class: "row" },
      el("button", { class: "primary", onclick: (ev) => saveEngine(ev, note) }, "Save to configuration"),
      el("button", { class: "small", onclick: () => {
        engineEdit.draft = engineDraft(status); engineEdit.message = ""; finder.reset(); draw();
      } }, "Reset"),
      note),
    el("p", { class: "muted" }, "Saved as one change to the file, with its comments kept. Machines already rented keep what they were bought with; new ones use this."),
  ];
}

// Every variant the pool already has that a rented machine can run, of any engine that can be
// rented (D211), a model and its variant together — what "in the pool" offers. A variant naming no
// engine is offered too: it goes with its profile's engine.
function variantsFor(status, d) {
  const caps = new Set(status.engine.rented_capabilities || []);
  const rentable = rentableEngines(status, d);
  const found = (status.engine.pool_variants || [])
    .filter((v) => (!v.marked || rentable.includes(v.engine)) && (v.requires || []).every((c) => caps.has(c)))
    .map((v) => ({ ...v, engine: v.marked ? v.engine : null }));
  for (const [model, list] of Object.entries(d.adds)) {
    for (const v of list) {
      if (rentable.includes(v.engine) && !found.some((x) => x.model === model && x.tag === v.tag)) {
        found.push({ model, tag: v.tag, engine: v.engine, size_gb: v.size_gb, precision: v.precision || null, requires: [] });
      }
    }
  }
  return found;
}

// What a build does, as the catalog says it (D142, D143) — the choices a profile row offers.
// `serves` null means chat and embeddings; `inputs` null means nobody has said what it takes.
const DOES = [
  { key: "chat", label: "chat", serves: null, inputs: null },
  { key: "pictures", label: "chat, sees pictures", serves: null, inputs: ["image"] },
  { key: "text", label: "chat, text only", serves: null, inputs: [] },
  { key: "transcribe", label: "speech to text", serves: ["transcribe"], inputs: null },
  { key: "rerank", label: "ranking", serves: ["rerank"], inputs: null },
  { key: "embed", label: "embeddings only", serves: ["embed"], inputs: null },
];
const KIND_WORDS = { chat: "chat", embed: "embeddings", transcribe: "speech to text", rerank: "ranking" };
// The hub's task for a model, as what a build of it found there does.
const TASK_DOES = { "speech to text": "transcribe", ranking: "rerank", vision: "pictures" };
const sameList = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

function traitsOf(status, d, model, tag) {
  const key = `${model}|${tag}`;
  if (key in d.describe) return d.describe[key];
  const added = (d.adds[model] || []).find((b) => b.tag === tag);
  if (added) return { serves: added.serves ?? null, inputs: added.inputs ?? null };
  const known = (status.engine.pool_variants || []).find((v) => v.model === model && v.tag === tag) || {};
  return { serves: known.serves ?? null, inputs: known.inputs ?? null };
}

function setTraits(d, model, tag, traits) {
  const added = (d.adds[model] || []).find((b) => b.tag === tag);
  if (added) Object.assign(added, traits);
  else d.describe[`${model}|${tag}`] = traits;
}

function traitWords(t) {
  const serves = (t.serves || ["chat", "embed"]).map((k) => KIND_WORDS[k] || k).join(", ");
  return t.inputs ? `${serves}; takes ${t.inputs.length ? t.inputs.join(", ") : "text only"}` : serves;
}

// What the build does, chosen here, and whether the engine rented hosts run can do it at all —
// said before saving, as the file's own check would refuse it after.
function doesCell(status, d, m, draw, engine) {
  if (!m.build) return el("td", {}, "—");
  const t = traitsOf(status, d, m.model, m.build);
  const current = DOES.find((o) => sameList(o.serves, t.serves) && sameList(o.inputs, t.inputs));
  const select = el("select", { "aria-label": "what this build does", onchange: (ev) => {
    const o = DOES.find((x) => x.key === ev.target.value);
    if (o) { setTraits(d, m.model, m.build, { serves: o.serves, inputs: o.inputs }); draw(); }
  } },
  ...(current ? [] : [el("option", { value: "", selected: true }, `as written: ${traitWords(t)}`)]),
  ...DOES.map((o) => el("option", { value: o.key, ...(current && current.key === o.key ? { selected: true } : {}) }, o.label)));
  const can = ((status.engine.offers || {})[engine] || {}).kinds;
  const cannot = can ? (t.serves || ["chat", "embed"]).filter((k) => !can.includes(k)) : [];
  return el("td", {}, select, cannot.length ? el("div", { class: "error" },
    `${engine} cannot serve ${cannot.map((k) => KIND_WORDS[k] || k).join(", ")}${engine === "ollama" ? " — choose a vLLM variant for it" : ""}`) : null);
}

function profileCard(status, d, profile, i, draw) {
  const finding = d.finding === i;
  const { engine, mixed } = profileEngine(status, d, profile);
  const shape = (several, label) => el("label", { class: "pick" },
    el("input", { type: "radio", name: `shape-${i}`, ...(profile.several === several ? { checked: true } : {}),
      onchange: () => {
        profile.several = several;
        // One model per machine holds one: the first stays, and the card shows it.
        if (!several && profile.models.length > 1) profile.models = profile.models.slice(0, 1);
        draw();
      } }), el("span", {}, label));
  const rows = profile.models.map((m, at) => el("tr", {},
    el("td", { class: "mono" }, m.model),
    el("td", { class: "mono" }, m.build || el("span", { class: "error" }, `no ${engine || d.rented} variant — choose one`)),
    el("td", { class: "mono" }, (m.build && buildEngine(status, d, m.model, m.build)) || el("span", { class: "muted" }, engine || "—")),
    doesCell(status, d, m, draw, engine),
    el("td", {}, m.precision || "—"),
    el("td", { class: "num" }, m.size_gb ? `${m.size_gb} GB` : m.build ? el("span", { class: "muted" }, "not measured") : "—"),
    el("td", {}, el("button", { class: "small", title: "remove from this profile",
      onclick: () => { profile.models.splice(at, 1); draw(); } }, "×"))));
  const full = !profile.several && profile.models.length >= 1;
  return el("div", { class: "profile" + (finding ? " editing" : "") },
    el("div", { class: "row", style: "margin-top:0" },
      el("label", { class: "pick" }, el("input", { type: "checkbox", ...(profile.rented ? { checked: true } : {}),
        onchange: (ev) => { profile.rented = ev.target.checked; draw(); } }), el("span", {}, "rent")),
      el("input", { type: "text", class: "profile-name", value: profile.name, maxlength: "40", "aria-label": "profile name",
        oninput: (ev) => { profile.name = ev.target.value; } }),
      el("span", { class: "muted" }, "a machine holds"), shape(false, "one model"), shape(true, "several models"),
      el("span", { class: "profile-engine" }, mixed ? el("span", { class: "error" }, `holds builds for ${mixed.join(" and ")}: a machine runs one engine — split it into two profiles`)
        : engine ? el("span", {}, el("span", { class: "muted" }, "runs "), pill(engine)) : el("span", { class: "muted" }, "runs the engine of the first variant added")),
      el("span", { style: "margin-left:auto" }),
      el("button", { class: "small danger", onclick: () => {
        d.migrated = false;
        d.profiles.splice(i, 1);
        if (d.finding === i) d.finding = null; else if (d.finding > i) d.finding -= 1;
        draw();
      } }, "Remove profile")),
    profile.models.length ? el("table", { class: "builds held" },
      el("thead", {}, el("tr", {}, ...["Model", "Variant", "Engine", "Does", "Precision", "Size", ""].map((h) => el("th", {}, h)))),
      el("tbody", {}, ...rows)) : el("p", { class: "muted" }, "Holds nothing yet — add a model below."),
    engine === "container" ? containerLine(status, profile) : null,
    splitsAcross(status, d, profile, draw, engine),
    profileOwnLine(profile),
    el("div", { class: "row" }, needsLine(profile.models, profile.cards || 1),
      profile.several && engine === "vllm" && profile.models.length > 1
        ? el("span", { class: "muted" }, "· one vLLM process per model, the card's memory split between them") : null),
    finding
      ? finderView(status, d, profile, draw)
      : el("div", { class: "row" }, el("button", { class: "small", onclick: () => { d.finding = i; finder.reset(); draw(); } },
        full ? "Replace the model…" : "+ Add a model…")));
}

// A model too large for one card, split across a group of them (D114): offered only for an
// engine whose start can do it. The search then asks for whole groups of cards, each holding
// that share of every model.
// A container profile starts from its build's image, with its start and port, and its weights
// fetched from the hub where the build names them (D183, D208): no engine setup.
function containerLine(status, profile) {
  const m = profile.models.find((x) => x.build);
  if (!m) return null;
  const v = (status.engine.pool_variants || []).find((x) => x.model === m.model && x.tag === m.build) || {};
  const w = v.weights;
  return el("p", { class: "muted" }, "starts from its own image, ", el("span", { class: "mono" }, m.build),
    w ? el("span", {}, " · weights from the hub: ", el("span", { class: "mono" }, w.hub),
      w.include ? ` (${w.include.length} pattern${w.include.length === 1 ? "" : "s"})` : " (the agent's usual choice)") : null);
}

function splitsAcross(status, d, profile, draw, engine) {
  if (!(((status.engine.offers || {})[engine] || {}).splits_across_cards)) return null;
  const select = el("select", { "aria-label": "split each model", onchange: (ev) => { profile.cards = Number(ev.target.value); draw(); } },
    ...[1, 2, 4, 8].map((n) => el("option", { value: String(n), ...((profile.cards || 1) === n ? { selected: true } : {}) },
      n === 1 ? "no — a copy on every card" : `across ${n} cards`)));
  return el("div", { class: "row" },
    el("span", {}, "split each model"), select,
    (profile.cards || 1) > 1 ? el("span", { class: "muted" },
      `one copy per ${profile.cards} cards; a machine's cards must come in whole groups of ${profile.cards}`) : null);
}

// What a machine holding these needs, per card and on disk: the server's rule (sizing.py), which
// is the launcher's own. The Finding machines tab shows the number the search actually used.
const SIZING = { weightOverhead: 1.10, cacheReserveGb: 3 * 1024 ** 3 / 1e9, share: 0.90, diskOverhead: 1.10, diskHeadroomGb: 10 };

// Split across `cards` cards (D114), each card holds that share of every model's weights.
function needsFor(models, cards = 1) {
  const known = models.filter((m) => m.size_gb);
  const unknown = models.filter((m) => !m.size_gb).map((m) => m.model);
  if (!known.length) return { card: 0, disk: 0, weights: 0, unknown };
  const weights = known.reduce((sum, m) => sum + Number(m.size_gb), 0);
  return {
    card: Math.ceil((weights * SIZING.weightOverhead / cards + SIZING.cacheReserveGb * known.length) / SIZING.share),
    disk: Math.ceil(weights * SIZING.diskOverhead + SIZING.diskHeadroomGb),
    weights: Math.round(weights * 10) / 10,
    unknown,
  };
}

function needsLine(models, cards = 1) {
  if (!models.length) return null;
  const needs = needsFor(models, cards);
  const card = cards > 1 ? `cards in groups of ${cards}, each ≥ ${needs.card} GB,` : `a card of ≥ ${needs.card} GB`;
  return el("span", { class: "needs" },
    needs.weights ? el("span", {}, `needs ${card} and ≥ ${needs.disk} GB of disk`,
      el("span", { class: "muted" }, ` (${needs.weights} GB of weights)`)) : null,
    needs.unknown.length ? el("span", { class: "muted" },
      `${needs.weights ? " · " : ""}size not measured for ${needs.unknown.join(", ")}, so not counted`) : null);
}

const profileName = (model) => model.replace(/[^A-Za-z0-9 ._-]+/g, "-").slice(0, 40);

// The offer-policy values a profile states for itself (rented.profile_offer_policy), in words.
function ownPolicyWords(own) {
  return Object.entries(own || {}).map(([key, value]) =>
    `${key} ${value === null ? "none" : Array.isArray(value) ? value.join(", ") || "none" : value}`).join(", ");
}

// A profile's own image and engine options (rented.profile_images, rented.profile_engine_options),
// and what it states of the offer policy for itself (rented.profile_offer_policy),
// where the file names them: shown, and kept by a save; changed in the file. Where the engine's own
// image would now do, the pool says the pin may be removed — it never removes it.
function profileOwnLine(profile) {
  const own = profile.own;
  const policy = own ? ownPolicyWords(own.policy) : "";
  if (!own || (!own.image && !own.options.length && !policy)) return null;
  return el("div", { class: "row" },
    own.image ? el("span", {}, el("span", { class: "muted" }, "starts from its own image "),
      el("span", { class: "mono" }, own.image.image),
      own.image.capabilities && own.image.capabilities.length
        ? el("span", { class: "muted" }, ` (carries ${own.image.capabilities.join(", ")})`) : null) : null,
    own.options.length ? el("span", { class: "muted" }, `${own.image ? " · " : ""}engine options: ${own.options.join(", ")}`) : null,
    own.unneeded ? el("span", { class: "muted" }, ` · ${own.unneeded}`) : null,
    policy ? el("span", { class: "muted" }, `${own.image || own.options.length ? " · " : ""}its own offer policy: ${policy}`
      + (own.countries ? ` — with the search's own limit, rented ${own.countries}` : "")) : null);
}
// The profiles in the file, or — before a pool has any — the placement in force written as
// profiles, so that saving without touching them changes only the words, not what is rented.
function profilesFromStatus(status, rented) {
  const e = status.engine || {};
  const pool = e.pool_variants || [];
  const about = (model, tag) => pool.find((v) => v.model === model && v.tag === tag) || {};
  const row = (model, tag) => ({ model, build: tag || "", size_gb: about(model, tag).size_gb ?? null, precision: about(model, tag).precision ?? null });
  if ((e.profiles || []).length) {
    return {
      migrated: false,
      profiles: e.profiles.map((p) => ({
        name: p.name, rented: p.rented, several: p.models.length > 1, cards: p.cards_per_copy || 1,
        // Its own image, engine options and offer policy, kept by the save as they are in the file.
        own: { image: p.image || null, options: p.engine_options || [], unneeded: p.image_unneeded || null,
          policy: p.offer_policy || {}, countries: p.countries || null },
        models: p.models.map((m) => ({ ...row(m.model, m.build), size_gb: m.size_gb ?? about(m.model, m.build).size_gb ?? null })),
      })),
    };
  }
  // The first variant rented machines can actually run: a build for another platform is not one.
  const caps = new Set(e.rented_capabilities || []);
  const first = (model) => (pool.find((v) => v.model === model && (!v.engine || v.engine === rented)
    && (v.requires || []).every((c) => caps.has(c))) || {}).tag;
  const set = status.model_set || [];
  if (e.models_per_host === "declared") {
    const renting = e.rented_models || set;
    return { migrated: true, profiles: renting.map((m) => ({ name: profileName(m), rented: true, several: false, models: [row(m, first(m))] })) };
  }
  return { migrated: true, profiles: [{ name: "every model", rented: true, several: set.length > 1, models: set.map((m) => row(m, first(m))) }] };
}

// --- finding a model and its variant ---

const finder = {
  query: "", loading: false, error: null, results: null,
  filters: { minParams: "", maxParams: "", maxSize: "", fitsCard: "", precision: "", kind: "", hideGated: true },
  // Names typed for models new to the pool, by the hub model they come from.
  names: {},
  // Exact sizes being read, by repository, so each is asked for once.
  sizes: {},
  reset() { this.error = null; },
};

const paramsOf = (label) => {
  const m = /(\d+(?:\.\d+)?)\s*([mb])$/i.exec(String(label || ""));
  return m ? Number(m[1]) / (m[2].toLowerCase() === "m" ? 1000 : 1) : null;
};

// Whether a variant row passes the filters. What is not known about a row does not exclude it,
// except where the filter is about exactly that: an unmeasured size passes a size filter only
// once it is measured.
function passes(row) {
  const f = finder.filters;
  const num = (v) => (v === "" || v === null || v === undefined ? null : Number(v));
  const [lo, hi, max, card] = [num(f.minParams), num(f.maxParams), num(f.maxSize), num(f.fitsCard)];
  if (lo !== null && row.params != null && row.params < lo) return false;
  if (hi !== null && row.params != null && row.params > hi) return false;
  if (max !== null && row.size != null && row.size > max) return false;
  if (card !== null && row.size != null && needsFor([{ model: "x", size_gb: row.size }]).card > card) return false;
  if (f.precision && row.precision !== f.precision) return false;
  if (f.kind && row.kinds && row.kinds.length && !row.kinds.includes(f.kind)) return false;
  if (f.hideGated && row.gated) return false;
  return true;
}

async function runSearch(draw) {
  const v = finder;
  if (!v.query.trim()) { v.results = null; draw(); return; }
  v.loading = true; v.error = null; draw();
  try {
    v.results = await api.searchModels(v.query.trim());
  } catch (error) {
    v.error = error.message;
  } finally {
    v.loading = false;
    draw();
  }
}

// The weights of a hub variant, read once, then the results redrawn with it — only the results,
// so a search being typed keeps its focus.
function measure(repo, redraw) {
  if (repo in finder.sizes) return finder.sizes[repo];
  finder.sizes[repo] = undefined;
  api.modelSize(repo).then((a) => { finder.sizes[repo] = a.size_gb; }).catch(() => { finder.sizes[repo] = null; }).finally(redraw);
  return undefined;
}

// Where a profile's new variants come from (D211): the model hub for an engine that builds from
// it, Ollama's library for one that does not; a profile with an engine looks where its engine does,
// an empty one in both — the variant it takes sets its engine.
function finderSources(status, d, profile) {
  const offers = status.engine.offers || {};
  const rentable = rentableEngines(status, d).filter((e) => e !== "container" && e !== "onnx");
  const { engine } = profileEngine(status, d, profile);
  // A profile of one model takes its engine from the variant chosen, which replaces the one held:
  // every source is offered. One of several keeps the engine its variants already run.
  const known = profile.several && profile.models.some((m) => m.build) ? engine : null;
  const prefer = (list) => (list.includes(known) ? known : list.includes(d.rented) ? d.rented : list[0]) || null;
  const hub = prefer(rentable.filter((e) => (offers[e] || {}).builds_on_hub));
  const library = prefer(rentable.filter((e) => !(offers[e] || {}).builds_on_hub));
  return {
    hub: known && known !== hub ? null : hub,
    library: known && known !== library ? null : library,
  };
}

function finderView(status, d, profile, draw) {
  const v = finder;
  const sources = finderSources(status, d, profile);
  const hubEngine = !!sources.hub;
  const f = v.filters;
  const results = el("div", {});
  const redraw = () => refill(results, ...finderResults(status, d, profile, draw, sources, redraw));
  const number = (key, placeholder) => el("input", { type: "number", step: "any", min: "0", style: "width:5rem",
    placeholder, value: f[key], oninput: (ev) => { f[key] = ev.target.value; redraw(); } });
  const select = (key, options) => el("select", { onchange: (ev) => { f[key] = ev.target.value; redraw(); } },
    ...options.map(([value, label]) => el("option", { value, ...(f[key] === value ? { selected: true } : {}) }, label)));
  const search = el("input", { type: "search", class: "finder-search", value: v.query,
    placeholder: hubEngine ? (sources.library ? "search the model hub and Ollama's library: qwen3 30b, gemma 4, embed…" : "search every model: qwen3 30b, gemma 4, embed…")
      : "search Ollama's library: qwen3, gemma4, embed…",
    oninput: (ev) => { v.query = ev.target.value; redraw(); },
    onkeydown: (ev) => { if (ev.key === "Enter") runSearch(draw); } });
  const view = el("div", { class: "finder" },
    el("div", { class: "row", style: "margin-top:0" },
      el("strong", {}, !profile.several && profile.models.length ? "Replace the model" : "Add a model"),
      el("span", { class: "muted" }, "— each row is a model and one variant of it; one click adds both"),
      el("span", { style: "margin-left:auto" }),
      el("button", { class: "small", onclick: () => { d.finding = null; draw(); } }, "Close")),
    el("div", { class: "row" }, search,
      el("button", { class: "primary small", onclick: () => runSearch(draw) }, v.loading ? "Searching…" : "Search")),
    el("div", { class: "row filters" },
      el("span", { class: "muted" }, "parameters"), number("minParams", "min B"), el("span", {}, "–"), number("maxParams", "max B"),
      el("span", { class: "muted" }, "size ≤"), number("maxSize", "GB"),
      el("span", { class: "muted" }, "fits a card of"), number("fitsCard", "GB"),
      hubEngine ? select("precision", [["", "any precision"], ...["BF16", "FP16", "FP8", "NVFP4", "MXFP4", "INT4", "INT8"].map((p) => [p, p])]) : null,
      select("kind", [["", "any kind"], ["chat", "chat"], ["vision", "vision"], ["embedding", "embedding"], ["speech to text", "speech to text"], ["ranking", "ranking"], ["tools", "tools"], ["thinking", "thinking"]]),
      hubEngine ? el("label", { class: "pick" }, el("input", { type: "checkbox", ...(f.hideGated ? { checked: true } : {}),
        onchange: (ev) => { f.hideGated = ev.target.checked; redraw(); } }), el("span", {}, "hide gated")) : null),
    v.error ? el("p", { class: "error" }, v.error) : null,
    results);
  redraw();
  return view;
}

// One variant row: what it is, and the button that puts it — with its model — in the profile.
function variantRow(cells, onAdd, label) {
  return el("tr", {}, ...cells, el("td", {}, el("button", { class: "small", onclick: onAdd }, label)));
}

function finderResults(status, d, profile, draw, sources, redraw) {
  const v = finder;
  const words = v.query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (...texts) => words.every((w) => texts.some((t) => String(t || "").toLowerCase().includes(w)));
  const action = !profile.several && profile.models.length ? "Use" : "Add";
  const held = new Set(profile.models.map((m) => `${m.model}|${m.build}`));
  const out = [];

  // What the pool already has — no search needed.
  const pool = variantsFor(status, d)
    .filter((x) => !held.has(`${x.model}|${x.tag}`) && matches(x.model, x.tag))
    .map((x) => ({ ...x, params: paramsOf((x.model.split(":")[1] || "").replace(/^e/, "")), size: x.size_gb }))
    .filter(passes);
  out.push(el("h4", {}, `In the pool — ${pool.length}`));
  out.push(pool.length ? el("table", { class: "builds" },
    el("thead", {}, el("tr", {}, ...["Model", "Variant", "Engine", "Precision", "Size", ""].map((h) => el("th", {}, h)))),
    el("tbody", {}, ...pool.map((x) => variantRow([
      el("td", { class: "mono" }, x.model), el("td", { class: "mono" }, x.tag),
      el("td", { class: "mono" }, x.engine || el("span", { class: "muted" }, "any")),
      el("td", {}, x.precision || "—"), el("td", { class: "num" }, x.size_gb ? `${x.size_gb} GB` : "—"),
    ], () => { hold(d, profile, x.model, x.tag, x.size_gb, x.precision, false, undefined, undefined, x.engine, status); draw(); }, action))))
    : el("p", { class: "muted" }, words.length ? "Nothing in the pool matches." : "The pool has no other variant a rented machine can run."));

  const where = [sources.hub ? "on the model hub" : null, sources.library ? "in Ollama's library" : null].filter(Boolean).join(" and ");
  if (!v.results) {
    out.push(el("p", { class: "muted" }, `Press Search to look ${where || "elsewhere"} for anything else.`));
    return out;
  }
  if (sources.hub) out.push(...hubResults(status, d, profile, draw, action, held, redraw, sources.hub));
  if (sources.library) out.push(...libraryResults(status, d, profile, draw, action, held, sources.library));
  return out;
}

// At most this many models from a search, and variants of each, are shown — and measured.
const SHOWN_GROUPS = 8, SHOWN_VARIANTS = 6;

function hubResults(status, d, profile, draw, action, held, redraw, engine) {
  const v = finder;
  const pool = status.engine.pool_variants || [];
  const out = [el("h4", {}, "On the model hub")];
  if (v.results.hub_problem) out.push(el("p", { class: "error" }, v.results.hub_problem));
  let shown = 0;
  for (const group of v.results.hub || []) {
    // A group the pool already serves under a name keeps that name; a new one is named here.
    const known = pool.find((p) => group.variants.some((x) => x.repo === p.tag));
    const suggested = group.model.split("/").pop().toLowerCase();
    const name = known ? known.model : (v.names[group.model] ?? suggested);
    const rows = [];
    for (const x of group.variants) {
      if (held.has(`${name}|${x.repo}`)) continue;
      if (rows.length >= SHOWN_VARIANTS) break;
      const size = x.size_gb ?? (x.why_not ? null : measure(x.repo, redraw));
      const row = { params: group.params_b, size, precision: x.precision, kinds: [group.task].filter(Boolean), gated: x.gated };
      if (!passes(row)) continue;
      rows.push(variantRow([
        el("td", { class: "mono" }, x.repo, x.relation === "original" ? el("span", {}, " ", pill("original", "ok")) : null),
        el("td", {}, x.precision || "?"),
        el("td", { class: "num" }, size ? `${size} GB` : size === null ? "—" : el("span", { class: "muted" }, "measuring…")),
        el("td", { class: "muted" }, x.full_speed_on ? `full speed on ${x.full_speed_on}` : (x.runs_on ? `runs on ${x.runs_on}` : "—")),
        el("td", { class: x.why_not ? "error" : "muted" }, x.why_not || (x.options || []).join(", ")),
      ], x.why_not ? () => {} : () => {
        hold(d, profile, name, x.repo, size || null, x.precision, !pool.some((p) => p.tag === x.repo), x.repo, TASK_DOES[group.task], engine, status);
        draw();
      }, x.why_not ? "—" : action));
    }
    if (!rows.length) continue;
    shown += 1;
    if (shown > SHOWN_GROUPS) break;
    out.push(el("div", { class: "hub-group" },
      el("div", { class: "row", style: "margin-top:0" },
        el("strong", { class: "mono" }, group.model),
        group.params_b ? el("span", {}, `${group.params_b} B`) : null,
        group.task ? pill(group.task) : null,
        group.made_from ? el("span", { class: "muted" }, group.made_from) : null,
        el("span", { style: "margin-left:auto" }),
        known ? el("span", { class: "muted" }, "in the pool as ", el("span", { class: "mono" }, known.model))
          : el("span", {}, el("span", { class: "muted" }, "add as "),
            el("input", { type: "text", class: "mono", style: "width:14rem", value: name, "aria-label": "name in the pool",
              oninput: (ev) => { v.names[group.model] = ev.target.value; } }))),
      el("table", { class: "builds" },
        el("thead", {}, el("tr", {}, ...["Variant", "Precision", "Size", "Cards", "", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...rows))));
  }
  if (!shown) out.push(el("p", { class: "muted" }, `Nothing on the hub matches "${v.query}" with these filters.`));
  return out;
}

function libraryResults(status, d, profile, draw, action, held, engine) {
  const v = finder;
  const pool = status.engine.pool_variants || [];
  const out = [el("h4", {}, "In Ollama's library",
    v.results.library_refreshing ? el("span", { class: "muted" }, " · being read now; search again in a minute")
      : !v.results.library_read ? el("span", {}, " · never read on this pool ",
        el("button", { class: "small", onclick: async (ev) => {
          ev.target.disabled = true;
          try { await api.refreshDirectory(); v.results.library_refreshing = true; } catch (error) { v.error = error.message; }
          draw();
        } }, "Read it now")) : null)];
  let shown = 0;
  for (const model of v.results.library || []) {
    const rows = [];
    for (const t of model.tags || []) {
      if (t.runtime === "cloud" || t.runtime === "mlx" || held.has(`${t.name}|${t.name}`)) continue;  // rented hosts run neither
      const row = { params: paramsOf((t.name.split(":")[1] || "").replace(/^e/, "")), size: t.size_gb ?? null, kinds: model.capabilities || [] };
      if (!passes(row)) continue;
      rows.push(variantRow([
        el("td", { class: "mono" }, t.name, t.in_pool ? el("span", {}, " ", pill("in the pool", "ok")) : null),
        el("td", { class: "num" }, t.size_gb ? `${t.size_gb} GB` : "—"),
        el("td", {}, t.context || "—"),
      ], () => {
        hold(d, profile, t.name, t.name, t.size_gb ?? null, null, !pool.some((p) => p.tag === t.name), undefined, undefined, engine, status);
        draw();
      }, action));
    }
    if (!rows.length) continue;
    shown += 1;
    out.push(el("div", { class: "hub-group" },
      el("div", { class: "row", style: "margin-top:0" }, el("strong", { class: "mono" }, model.name),
        ...(model.capabilities || []).map((c) => pill(c)), el("span", { class: "muted" }, model.description || "")),
      el("table", { class: "builds" },
        el("thead", {}, el("tr", {}, ...["Variant", "Size", "Context", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, ...rows.slice(0, 12)))));
    if (shown >= 20) break;
  }
  if (!shown) out.push(el("p", { class: "muted" }, `Nothing in the library matches "${v.query}" with these filters.`));
  return out;
}

// Put a model and its variant in a profile: one model per machine replaces, several adds. A
// variant new to the pool is remembered to be written into the catalog on save.
function hold(d, profile, model, tag, size, precision, isNew, repo, does, engine, status) {
  if (!/^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/.test(model || "")) {
    finder.error = `"${model}" cannot be a model's name: letters, digits, '.', '_', ':', '-' and '/'`;
    return;
  }
  // A machine runs one engine (D211): a variant of another engine than the ones a profile already
  // holds is refused here, as the file would refuse it; and a build naming no engine goes with the
  // profile's engine only where that engine fetches it as written.
  if (status) {
    // A profile of one model keeps only the variant chosen; one of several, the others too.
    const rest = profile.several ? profile.models.filter((m) => m.model !== model && m.build) : [];
    const others = [...new Set(rest.map((m) => buildEngine(status, d, m.model, m.build)).filter(Boolean))];
    if (engine && others.length && !others.includes(engine)) {
      finder.error = `"${profile.name}" holds builds for ${others.join(" and ")}, and this one is for ${engine}: `
        + "a machine runs one engine — split it into two profiles";
      return;
    }
    const runs = engine || others[0] || d.rented;
    const unmarked = rest.filter((m) => !buildEngine(status, d, m.model, m.build)).map((m) => m.build);
    if (!engine) unmarked.push(tag);
    const cannot = unmarked.find((t) => !fetchable(status, runs, t));
    if (cannot) {
      const hint = ((status.engine.offers || {})[runs] || {}).fetch_hint || "a build it fetches";
      finder.error = `"${cannot}" names no engine, and with this one "${profile.name}" runs ${runs}, which cannot fetch it as written `
        + `(it expects ${hint}): choose a variant that names its engine${rest.length ? ", or put this in a profile of its own" : ""}`;
      return;
    }
  }
  finder.error = null;
  const entry = { model, build: tag, size_gb: size, precision };
  if (!profile.several) profile.models = [entry];
  else {
    const at = profile.models.findIndex((m) => m.model === model);
    if (at >= 0) profile.models[at] = entry; else profile.models.push(entry);
  }
  if (isNew) {
    const list = d.adds[model] || (d.adds[model] = []);
    // What the hub says the model is for becomes what the build serves; the row can change it.
    const o = DOES.find((x) => x.key === does);
    if (!list.some((b) => b.tag === tag)) list.push({ tag, engine: engine || d.rented, size_gb: size, precision, ...(o ? { serves: o.serves, inputs: o.inputs } : {}) });
  }
  // A size the search could not tell is read now, and fills in when it arrives.
  if (!size && repo) {
    api.modelSize(repo).then((a) => {
      if (!a.size_gb) return;
      entry.size_gb = a.size_gb;
      for (const b of d.adds[model] || []) if (b.tag === tag) b.size_gb = a.size_gb;
    }).catch(() => {});
  }
}

// --- machine setup: the engine's image, options and start ---

// The engines whose machine setup is shown (D211): each a ticked profile runs, rented.engine's
// first; a container profile starts from its build's image, so it has none. A setup saved for an
// engine no ticked profile runs is kept in the file, not shown. With no profile ticked yet,
// rented.engine's.
function setupEngines(status, d) {
  const ticked = d.profiles.filter((p) => p.rented);
  if (!ticked.length) return [d.rented];
  const list = [...new Set(ticked.map((p) => profileEngine(status, d, p).engine).filter((e) => e && e !== "container"))];
  return [...list.filter((e) => e === d.rented), ...list.filter((e) => e !== d.rented)];
}

function machineSetup(status, d, draw) {
  const engines = setupEngines(status, d);
  if (!engines.length) {
    return el("details", { class: "panel machine-setup" },
      el("summary", {}, el("strong", {}, "Machine setup"),
        el("span", { class: "muted" }, " — none to make: each ticked profile starts from its own build's image and start")));
  }
  const engine = engines.includes(engineEdit.setupTab) ? engineEdit.setupTab : engines[0];
  const setup = d.setups[engine] || (d.setups[engine] = { images: null, image: "", engine_start: "", engine_options: [], engine_port: null });
  const vllm = engine === "vllm";
  const offer = (status.engine.offers || {})[engine] || { builds_on_hub: false, options: {} };
  const rows = [];
  if (vllm) {
    const images = setup.images || (setup.images = []);
    const list = el("div", {}, ...images.map((img, i) => el("div", { class: "row" },
      el("input", { type: "text", style: "width:18rem", value: img.image,
        oninput: (ev) => { images[i].image = ev.target.value; } }),
      el("span", { class: "muted" }, "driver ≥"),
      el("input", { type: "text", style: "width:5rem", value: img.min_driver,
        oninput: (ev) => { images[i].min_driver = ev.target.value; } }),
      el("label", { class: "pick", title: "the image carries vLLM's audio extra (audio-decoding); speech to text is placed only on such an image" },
        el("input", { type: "checkbox", ...((img.capabilities || []).includes("audio-decoding") ? { checked: true } : {}),
          onchange: (ev) => {
            const caps = new Set(images[i].capabilities || []);
            if (ev.target.checked) caps.add("audio-decoding"); else caps.delete("audio-decoding");
            images[i].capabilities = [...caps];
            draw();
          } }), el("span", {}, "decodes audio")),
      el("button", { class: "small", onclick: () => { images.splice(i, 1); draw(); } }, "Remove"))),
      el("button", { class: "small", onclick: () => { images.push({ image: "", min_driver: "" }); draw(); } }, "Add an image"));
    const speech = d.profiles.some((p) => p.rented && profileEngine(status, d, p).engine === engine && p.models.some((m) => m.build
      && (traitsOf(status, d, m.model, m.build).serves || []).includes("transcribe")));
    const decodes = images.some((img) => (img.capabilities || []).includes("audio-decoding"));
    rows.push(stackedRow("images", "images, newest first", { control: list },
      speech && !decodes ? el("span", { class: "error" }, "a profile holds speech to text: tick “decodes audio” on an image that carries vLLM's audio extra — vLLM's own image does not")
        : "a machine gets the first its driver can run; one that can run none is never bid on"));
  } else {
    rows.push(stackedRow("image", "image", { control: el("input", { type: "text", style: "width:18rem", value: setup.image,
      oninput: (ev) => { setup.image = ev.target.value; } }) }, "pinned, never a floating tag"));
  }
  const optionNames = Object.keys(offer.options || {});
  if (optionNames.length) {
    const custom = (setup.engine_start || "").trim() !== "";
    rows.push(stackedRow("engine_options", "engine options",
      { control: el("div", {}, ...optionNames.map((key) => optionBox(key, offer.options[key], setup.engine_options, custom, draw))) },
      custom ? "these belong to the engine's own start; clear the start command to use them"
        : "each model gets an option only if its family has one — the rest start without it, and the machine says so"));
  }
  rows.push(stackedRow("engine_start", "start command", {
    control: el("input", { type: "text", style: "width:26rem", value: setup.engine_start,
      placeholder: vllm ? "blank: the agent's own vllm-start (recommended)" : "how the image's engine is started, if it does not start itself",
      oninput: (ev) => { setup.engine_start = ev.target.value; } }),
  }, vllm ? "blank lets the pool start vLLM on what its agent downloaded" : "runs after the dead-man timer is armed"));
  const summary = (e) => {
    const x = d.setups[e] || { images: null, image: "", engine_start: "", engine_options: [] };
    return `${e}: ${e === "vllm" ? `${(x.images || []).length} image(s)` : x.image || "no image"}, `
      + `${x.engine_options.length ? x.engine_options.join(", ") : "no options"}, ${x.engine_start ? "own start command" : "the engine's own start"}`;
  };
  const tabs = engines.length > 1 ? el("div", { class: "row setup-tabs", role: "tablist" }, ...engines.map((e) => el("button", {
    class: "small" + (e === engine ? " primary" : ""), role: "tab", "aria-selected": String(e === engine),
    onclick: () => { engineEdit.setupTab = e; draw(); } }, e))) : null;
  return el("details", { class: "panel machine-setup", ...(engineEdit.setupOpen ? { open: true } : {}),
    ontoggle: (ev) => { engineEdit.setupOpen = ev.target.open; } },
    el("summary", {}, el("strong", {}, "Machine setup"),
      el("span", { class: "muted" }, ` — ${engines.map(summary).join(" · ")}`)),
    tabs,
    engines.length > 1 ? el("p", { class: "muted" }, `How ${engine} machines start.`) : null,
    el("table", {}, el("tbody", {}, ...rows)),
    enginePanel(status.engine));
}

// --- the engine's named options (D100) ---

const ago = (ts) => {
  if (!ts) return "never";
  const minutes = Math.max(0, (Date.now() / 1000 - ts) / 60);
  if (minutes < 1) return "just now";
  if (minutes < 90) return `${Math.round(minutes)} min ago`;
  if (minutes < 48 * 60) return `${Math.round(minutes / 60)} h ago`;
  return `${Math.round(minutes / 1440)} days ago`;
};

function optionBox(key, option, chosen, disabled, redraw) {
  const box = el("input", { type: "checkbox", ...(chosen.includes(key) ? { checked: true } : {}),
    ...(disabled ? { disabled: true } : {}),
    onchange: (ev) => {
      const at = chosen.indexOf(key);
      if (ev.target.checked && at < 0) chosen.push(key);
      if (!ev.target.checked && at >= 0) chosen.splice(at, 1);
      redraw();
    } });
  return el("label", { class: "pick option" }, box, el("span", {}, option.label),
    el("span", { class: "muted" }, ` — for ${option.families.includes("*") ? "every model" : option.families.join(", ")}`));
}

async function saveEngine(event, note) {
  const d = engineEdit.draft;
  // Said here, before the file's own rules would say it less plainly.
  const names = d.profiles.map((p) => (p.name || "").trim());
  const problem = names.some((n) => !n) ? "every profile needs a name"
    : new Set(names).size !== names.length ? "two profiles have the same name"
    : d.profiles.some((p) => !p.models.length) ? `profile "${d.profiles.find((p) => !p.models.length).name}" holds no model`
    : d.profiles.some((p) => p.models.some((m) => !m.build)) ? "choose a build for every model in every profile"
    : !d.profiles.some((p) => p.rented) ? "tick at least one profile to rent as" : null;
  if (problem) {
    engineEdit.message = ` not saved: ${problem}`;
    note.textContent = engineEdit.message;
    return;
  }
  const mixed = d.profiles.find((p) => profileEngine(engineEdit.status, d, p).mixed);
  if (mixed) {
    engineEdit.message = ` not saved: "${mixed.name}" holds builds for ${profileEngine(engineEdit.status, d, mixed).mixed.join(" and ")} — a machine runs one engine; split it into two profiles`;
    note.textContent = engineEdit.message;
    return;
  }
  const status = engineEdit.status;
  // rented.engine changes only when the operator chose another (D211).
  const rentedEngine = d.rented;
  const top = d.setups[rentedEngine] || { images: null, image: "", engine_start: "", engine_options: [], engine_port: null };
  const used = new Set(d.profiles.flatMap((p) => p.models.map((m) => `${m.model}|${m.build}`)));
  const imagesOf = (x) => (x.images || []).filter((i) => (i.image || "").trim());
  // Every other engine's setup, whole — each field as edited here or as the file says it — kept
  // whether or not a ticked profile runs it now (D211).
  const engineSetup = {};
  for (const [engine, x] of Object.entries(d.setups)) {
    if (engine === rentedEngine || engine === "container") continue;
    const sent = {};
    if ((x.image || "").trim()) sent.image = x.image.trim();
    if (imagesOf(x).length) sent.images = imagesOf(x);
    if ((x.engine_start || "").trim()) sent.engine_start = x.engine_start.trim();
    else if (x.engine_options.length) sent.engine_options = x.engine_options;
    if (x.engine_port) sent.engine_port = x.engine_port;
    if (Object.keys(sent).length) engineSetup[engine] = sent;
  }
  const body = {
    rented_engine: rentedEngine,
    engine_start: top.engine_start,
    engine_options: (top.engine_start || "").trim() ? [] : top.engine_options,
    engine_port: top.engine_port ?? null,
    engine_setup: engineSetup,
    profiles: Object.fromEntries(d.profiles.map((p) => [p.name.trim(), Object.fromEntries(p.models.map((m) => [m.model, m.build]))])),
    rent: d.profiles.filter((p) => p.rented).map((p) => p.name.trim()),
    // Only where the profile's engine can split; another engine's profiles are sent unsplit (D114).
    split: Object.fromEntries(d.profiles.map((p) => [p.name.trim(),
      (((d.offers || {})[profileEngine(status, d, p).engine] || {}).splits_across_cards ? (p.cards || 1) : 1)])),
    // Only builds a profile still uses: one found and then dropped is not written to the file.
    add: Object.entries(d.adds).map(([name, builds]) => ({ name, builds: builds.filter((b) => used.has(`${name}|${b.tag}`)) }))
      .filter((item) => item.builds.length),
    // What builds already in the file serve and take, where changed here (D143).
    describe: Object.entries(d.describe).filter(([key]) => used.has(key)).map(([key, t]) => {
      const at = key.indexOf("|");
      return { model: key.slice(0, at), tag: key.slice(at + 1), serves: t.serves, inputs: t.inputs };
    }),
  };
  body.images = imagesOf(top);
  if ((top.image || "").trim()) body.image = top.image.trim();
  const button = event.target;
  button.disabled = true;
  try {
    // What it will do, shown before anything is written; a change that loosens a limit is
    // confirmed in the same dialog by typing its new value.
    const answer = await planThenSave((extra) => api.setEngine({ ...body, ...extra }), "Save the profiles to the configuration?");
    if (!answer) {
      engineEdit.message = " not saved: cancelled";
      note.textContent = engineEdit.message;
      return;
    }
    engineEdit.draft = null;
    engineEdit.message = ` saved · ${(answer.changes || []).length} change(s) applied`;
    note.textContent = engineEdit.message;
    await refresh();
  } catch (error) {
    // The file's own rules say what is wrong, in words written for an operator.
    engineEdit.message = ` not saved: ${error.message}`;
    note.textContent = engineEdit.message;
  } finally {
    button.disabled = false;
  }
}

// Taking a configured host out of the pool (a laptop wanted back, a box being moved). Out of
// service is the reversible one: the host stays in the file and returns with one click. Remove
// takes it out of the file, and is typed to confirm. Both go through the file, the plan and its
// rules, so taking out the only host serving a model is refused with the reason.
function hostControls(host) {
  const out = host.state === "disabled";
  const service = out
    ? el("button", { class: "small", onclick: (e) => run(e.target, () => api.setHostService(host.host_id, false)) },
        "Return to service")
    : el("button", { class: "small", onclick: async (e) => {
        const ok = await confirmAction({
          title: `Take ${host.host_id} out of service?`,
          body: "It stops receiving requests; any already on it finish." + (host.agent?.manages_models
            ? " Then its agent unloads its models to give the machine its memory back — each stays on disk — and returned, loads its pinned models again."
            : "") + " It stays in the configuration and returns with one click.",
        });
        if (ok) run(e.target, () => api.setHostService(host.host_id, true));
      } }, "Take out of service");
  const remove = el("button", { class: "small danger", onclick: (e) => run(e.target, async () => {
    try {
      await api.removeHost(host.host_id);  // asks first: the answer is the plan, and what to type
    } catch (error) {
      const retype = (error.changes || []).find((c) => c.requires_retype);
      if (!retype) throw error;  // refused by the pool's rules; the message says why
      const ok = await confirmAction({
        title: `Remove ${host.host_id} from the pool?`,
        body: el("div", {},
          ...(error.changes || []).map((c) => el("p", {}, c.detail)),
          el("p", { class: "muted" }, "Its entry leaves the configuration file. The file keeps its history, so this can be rolled back on the Configuration screen.")),
        retype: retype.value,
      });
      if (ok) await api.removeHost(host.host_id, retype.value);
    }
  }) }, "Remove…");
  return el("div", { class: "row" }, host.out_of_funds ? fundsRestoredButton(host.host_id) : null, service, remove);
}

// --- models on this machine (D260) ---
//
// What each machine of the operator's own holds, chosen here: a model from the pool's catalog, or
// one found on the model hub or in Ollama's library, added with its build in one write — the
// catalog, the pool's set and the host's list together, as the file needs them — and taken off
// again. Every save shows "Saving it will:" first. Hosted APIs choose their models on Providers;
// rented machines are bought for profiles, under Rented capacity.

const MODEL_STATE_PILL = { loaded: "ok", "on disk": "ok", loading: "warn", downloading: "warn", failed: "bad", "not here yet": "warn", "no build": "bad" };
const RESIDENCY_WORDS = {
  pinned: "Pinned: each model routed to only while it is loaded (or, where the engine loads on first use, while its agent loads it), and kept loaded — for a machine that only serves.",
  on_demand: "On demand: each model routed to once it is on disk; the engine loads one on first use and may unload it when memory is wanted elsewhere — for a machine also used for other work.",
};

async function machineModelsPanels(status) {
  const machines = (status.hosts || []).filter((host) => host.kind !== "hosted");
  if (!machines.length) return [];
  const views = await Promise.all(machines.map((host) =>
    api.hostModels(host.host_id).catch((error) => ({ host_id: host.host_id, error: error.message, code: error.code }))));
  // A pool started without a file has nothing to write a machine's models into: said once.
  if (views.every((view) => view.code === "no_config_file")) {
    return [el("p", { class: "muted" }, "This pool was not started from a configuration file, so the models each machine holds are set where it was started.")];
  }
  return views.map((view) => machineModelsPanel(view));
}

// Whether a build of this size fits the machine, as its agent said the machine is — words, never a
// gate: judged by the download, which a model takes at least as much memory as, often more.
function fitWords(sizeGb, machine, residency) {
  if (!sizeGb) return ["unknown", "its size is not known yet"];
  if (!machine || !machine.known) return ["unknown", "the machine's agent has not said what it has"];
  const bytes = sizeGb * 1e9;
  const free = machine.disk_free_bytes;
  if (free != null && bytes > free) return ["does not fit", `${sizeGb} GB to download and ${gigabytes(free)} free on its disk`];
  const card = machine.card_memory_bytes;
  if (card) {
    return bytes <= card ? ["fits", `about ${sizeGb} GB on its ${gigabytes(card)} card`]
      : ["does not fit", `about ${sizeGb} GB, larger than its ${gigabytes(card)} card`];
  }
  const total = machine.memory_total_bytes, available = machine.memory_available_bytes;
  if (total == null || available == null) return ["unknown", "the machine's agent did not say its memory"];
  if (bytes <= available) return ["fits", `about ${sizeGb} GB beside what is loaded — ${gigabytes(available)} of memory free`];
  if (bytes <= total) {
    return ["does not fit beside what is loaded", `about ${sizeGb} GB, ${gigabytes(available)} free of ${gigabytes(total)}; it would fit alone`
      + (residency === "on_demand" ? " — on demand, the engine can unload another model to make room" : "")];
  }
  return ["does not fit", `about ${sizeGb} GB, more than this machine's ${gigabytes(total)} of memory`];
}

function fitCell(sizeGb, view) {
  const [verdict, detail] = fitWords(sizeGb, view.machine, view.residency);
  return el("td", { title: "Judged by the download: a model takes at least that much memory loaded, often more" },
    pill(verdict, verdict === "fits" ? "ok" : verdict === "unknown" ? "" : verdict === "does not fit" ? "bad" : "warn"),
    el("div", { class: "muted" }, detail));
}

// How long the router waits for a model's whole answer on a host, and where that came from (D321).
const WAIT_SOURCE = {
  host: "set on this host",
  workload: "set on the model by its workload",
  pool: "set on the model (pool.max_run_s)",
  learned: "learned",
  learned_elsewhere: "learned on other hosts",
  first_run: "its first run",
};
function waitWords(wait) {
  if (!wait) return "";
  const runs = wait.runs ? ` from ${wait.runs} run${wait.runs === 1 ? "" : "s"} (slowest ${wait.slowest_s} s)` : "";
  return `waits ${wait.seconds} s for a whole answer · ${WAIT_SOURCE[wait.source] || wait.source}${runs}`;
}

const buildWords = (build) => (build
  ? [build.tag, build.engine, build.precision].filter(Boolean).join(" · ")
  : "no build it can serve");
const sizeWords = (gb) => (gb ? `${gb} GB` : "—");

// The plan first, then the write (`planThenSave`): the whole new list, any builds new to the catalog
// among it, or the residency.
const saveHostModels = (id, body, title, okLabel) =>
  planThenSave((extra) => api.setHostModels(id, { ...body, ...(extra || {}) }), title, okLabel);

function machineModelsPanel(view) {
  const id = view.host_id;
  if (view.error) {
    return el("div", { class: "panel", "data-machine-models": id }, el("h2", {}, `Models on ${id}`),
      el("p", { class: "error" }, view.error));
  }
  const names = view.models.map((m) => m.name);
  const wholeSet = view.edits === "pool_set";
  const remove = (m) => (e) => run(e.target, () => saveHostModels(id, { models: names.filter((n) => n !== m.name) },
    wholeSet ? `Take ${m.name} out of the pool's set?` : `Take ${m.name} off ${id}?`, wholeSet ? "Take it out" : "Take it off"));
  // Each model pinned or on demand on its own (D272, D278); the machine's residency is the default
  // for the models that say none. Where every machine holds the whole set, they hold it as the machine says.
  const heldCell = (m) => {
    const held = m.residency || view.residency;
    const other = held === "on_demand" ? "pinned" : "on_demand";
    const cannot = other === "on_demand" && !view.may_load_on_demand;
    return el("td", { "data-model-residency": m.name },
      held === "on_demand" ? "on demand" : "pinned",
      m.residency_said ? null : el("span", { class: "muted" }, " · as the machine"),
      wholeSet || !m.build ? null : el("div", {}, el("button", {
        class: "small",
        onclick: (e) => run(e.target, () => saveHostModels(id, { model_residency: { [m.name]: other } },
          other === "on_demand" ? `Hold ${m.name} on demand on ${id}?` : `Pin ${m.name} on ${id}?`,
          other === "on_demand" ? "Hold it on demand" : "Pin it")),
        ...(cannot ? { disabled: true, title: `${view.engine} cannot load a model on first use, so its models are pinned` } : {}),
      }, other === "on_demand" ? "Hold on demand" : "Pin it")));
  };
  const rows = view.models.map((m) => el("tr", {},
    el("td", { class: "mono" }, m.name),
    el("td", { class: "mono muted" }, buildWords(m.build)),
    el("td", { class: "num" }, sizeWords(m.build && m.build.size_gb)),
    el("td", {}, pill(m.state, MODEL_STATE_PILL[m.state] || "warn"),
      el("div", { class: "muted" }, m.detail || ""),
      m.whole_answer_wait ? el("div", { class: "muted", "data-whole-answer-wait": m.name }, waitWords(m.whole_answer_wait)) : null,
      m.state === "downloading" && m.total
        ? el("div", { class: "burn" }, el("div", { style: `width:${(Math.min(1, m.completed / m.total) * 100).toFixed(1)}%` }))
        : null),
    heldCell(m),
    el("td", {}, names.length > 1 || wholeSet
      ? el("button", { class: "small", onclick: remove(m) }, wholeSet ? "Take out of the set" : "Take off")
      : el("span", { class: "muted", title: "A machine holds at least one model: take the host out of service or remove it instead" }, "the only one"))));
  const other = view.residency === "on_demand" ? "pinned" : "on_demand";
  const residency = el("div", { class: "kv" },
    el("div", { class: "k" }, wholeSet ? "residency" : "residency of models that say none"),
    el("div", {}, el("strong", {}, view.residency === "on_demand" ? "on demand" : "pinned"), " ",
      el("button", { class: "small", onclick: (e) => run(e.target, () => saveHostModels(id, { residency: other },
        `Make ${id} ${other === "on_demand" ? "on demand" : "pinned"}?`)),
        ...(other === "on_demand" && !view.may_load_on_demand
          ? { disabled: true, title: `${view.engine} cannot load a model on first use, so this machine is pinned` } : {}) },
        other === "on_demand" ? "Make it on demand" : "Make it pinned"),
      el("div", { class: "muted" }, RESIDENCY_WORDS.pinned),
      el("div", { class: "muted" }, RESIDENCY_WORDS.on_demand)));
  return el("div", { class: "panel", "data-machine-models": id },
    el("h2", {}, `Models on ${id} `, el("span", { class: "muted" }, `· ${view.engine}`),
      view.disabled ? el("span", {}, " ", pill("out of service", "warn")) : null),
    wholeSet ? el("p", { class: "muted" },
      "Every machine in this pool holds the pool's whole set (pool.models_per_host: all), so this list is the set: a model added here is asked of every machine, and one taken out leaves the pool — every machine, and any hosted API that served it. To give each machine models of its own, set pool.models_per_host to declared and name each machine's models on the Configuration screen.") : null,
    rows.length ? el("table", {},
      el("thead", {}, el("tr", {}, ...["Model", "Build", "Size", "State", "Held", ""].map((h) => el("th", {}, h)))),
      el("tbody", {}, rows)) : el("p", { class: "muted" }, "None yet."),
    el("div", { class: "row" },
      el("button", { class: "primary small", onclick: () => hostModelsDialog(view) }, wholeSet ? "Add a model to the set…" : "Add a model…")),
    residency);
}

const hostModelsSearch = { query: "", results: null, loading: false, error: null, names: {} };

function hostModelsDialog(view) {
  const id = view.host_id;
  let dialog = document.getElementById("host-models-dialog");
  if (!dialog) {
    dialog = el("dialog", { id: "host-models-dialog", class: "provider-dialog host-models-dialog", "aria-labelledby": "host-models-title" });
    document.body.append(dialog);
    dialog.addEventListener("close", () => { if (!dialog.open) dialog.replaceChildren(); });
  }
  const s = hostModelsSearch;
  s.error = null;
  const names = view.models.map((m) => m.name);
  const sources = view.sources || {};
  const engine = sources.engine || view.engine;
  const problem = el("p", { class: "error", role: "alert", hidden: true });
  const say = (text) => { problem.textContent = text || ""; problem.hidden = !text; };
  const results = el("div", {});
  const known = () => ((state.status && state.status.engine && state.status.engine.pool_variants) || []);

  // One click adds the model and, where it is new to the catalog, its build — after the plan.
  const add = async (button, name, build) => {
    say(null);
    name = (name || "").trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/.test(name)) { say(`"${name}" cannot be a model's name: letters, digits, '.', '_', ':', '-' and '/'`); return; }
    if (names.includes(name)) { say(`${name} is already on ${id}`); return; }
    const label = button.textContent;
    button.disabled = true; button.textContent = "planning…";
    try {
      const saved = await saveHostModels(id, { models: [...names, name], add: build ? [{ name, ...build }] : [] },
        view.edits === "pool_set" ? `Add ${name} to the pool's set?` : `Add ${name} to ${id}?`, "Add it");
      if (saved) { dialog.close(); await refresh(); }
    } catch (error) {
      say(error.message);
    } finally {
      button.disabled = false; button.textContent = label;
    }
  };

  const catalog = view.candidates.length
    ? el("table", { class: "builds" },
        el("thead", {}, el("tr", {}, ...["Model", "Build", "Size", "Fits?", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, view.candidates.map((c) => el("tr", {},
          el("td", { class: "mono" }, c.name), el("td", { class: "mono muted" }, buildWords(c.build)),
          el("td", { class: "num" }, sizeWords(c.build.size_gb)), fitCell(c.build.size_gb, view),
          el("td", {}, el("button", { class: "small", onclick: (e) => add(e.target, c.name, null) }, "Add"))))))
    : el("p", { class: "muted" }, `Nothing else in the pool's catalog is a model ${engine} can run here.`);

  const fetchesAsWritten = (tag) => {
    if (!sources.fetch_pattern) return true;
    try { return new RegExp(sources.fetch_pattern).test(tag); } catch { return true; }
  };
  // Drawn again as each size is measured: a name being typed keeps its focus and caret.
  const drawResults = () => {
    const active = document.activeElement;
    const group = active && results.contains(active) ? active.dataset.group : null;
    const caret = group ? [active.selectionStart, active.selectionEnd] : null;
    refill(results, ...searchResults());
    if (!group) return;
    const again = [...results.querySelectorAll("input[data-group]")].find((input) => input.dataset.group === group);
    if (again) { again.focus(); again.setSelectionRange(...caret); }
  };
  const searchResults = () => {
    if (s.loading) return [el("p", { class: "muted" }, "Searching…")];
    if (s.error) return [el("p", { class: "error" }, s.error)];
    if (!s.results) return [];
    const out = [];
    if (sources.hub) {
      out.push(el("h4", {}, "On the model hub"));
      if (s.results.hub_problem) out.push(el("p", { class: "error" }, s.results.hub_problem));
      let shown = 0;
      for (const group of s.results.hub || []) {
        const variants = (group.variants || []).filter((x) => fetchesAsWritten(x.repo)).slice(0, SHOWN_VARIANTS);
        if (!variants.length) continue;
        if (++shown > SHOWN_GROUPS) break;
        const inPool = known().find((p) => variants.some((x) => x.repo === p.tag));
        const nameBox = el("input", { type: "text", class: "mono", style: "width:14rem", "aria-label": "name in the pool",
          "data-group": group.model,
          value: inPool ? inPool.model : (s.names[group.model] ?? group.model.split("/").pop().toLowerCase()),
          oninput: (ev) => { s.names[group.model] = ev.target.value; } });
        if (inPool) nameBox.disabled = true;
        const does = DOES.find((o) => o.key === TASK_DOES[group.task]);
        out.push(el("div", { class: "hub-group" },
          el("div", { class: "row", style: "margin-top:0" }, el("strong", { class: "mono" }, group.model),
            group.params_b ? el("span", {}, `${group.params_b} B`) : null, group.task ? pill(group.task) : null,
            el("span", { style: "margin-left:auto" }), el("span", { class: "muted" }, inPool ? "in the pool as " : "add as "), nameBox),
          el("table", { class: "builds" },
            el("thead", {}, el("tr", {}, ...["Variant", "Precision", "Size", "Fits?", ""].map((h) => el("th", {}, h)))),
            el("tbody", {}, variants.map((x) => {
              const size = x.size_gb ?? (x.why_not ? null : measure(x.repo, drawResults));
              return el("tr", {},
                el("td", { class: "mono" }, x.repo, x.relation === "original" ? el("span", {}, " ", pill("original", "ok")) : null),
                el("td", {}, x.precision || "?"),
                el("td", { class: "num" }, size ? `${size} GB` : size === null ? "—" : el("span", { class: "muted" }, "measuring…")),
                x.why_not ? el("td", { class: "error" }, x.why_not) : fitCell(size, view),
                el("td", {}, x.why_not ? "—" : el("button", { class: "small", onclick: (e) => add(e.target, nameBox.value,
                  { tag: x.repo, engine, ...(size ? { size_gb: size } : {}),
                    ...(does && does.serves ? { serves: does.serves } : {}), ...(does && does.inputs ? { inputs: does.inputs } : {}) }) }, "Add")));
            })))));
      }
      if (!shown) out.push(el("p", { class: "muted" }, `Nothing on the hub matches "${s.query}" as a build ${engine} fetches (${sources.fetch_hint || "a hub repository"}).`));
    }
    if (sources.library) {
      out.push(el("h4", {}, "In Ollama's library",
        s.results.library_refreshing ? el("span", { class: "muted" }, " · being read now; search again in a minute")
          : !s.results.library_read ? el("span", {}, " · never read on this pool ",
            el("button", { class: "small", onclick: async (ev) => {
              ev.target.disabled = true;
              try { await api.refreshDirectory(); s.results.library_refreshing = true; } catch (error) { s.error = error.message; }
              drawResults();
            } }, "Read it now")) : null));
      const apple = (view.capabilities || []).includes("apple-silicon");
      let shown = 0;
      for (const model of s.results.library || []) {
        // A cloud tag is answered by Ollama's cloud, billed to the account the machine is signed in
        // to (D168): never offered here. An MLX tag runs on Apple silicon alone.
        const tags = (model.tags || []).filter((t) => t.runtime !== "cloud" && (t.runtime !== "mlx" || apple)).slice(0, 12);
        if (!tags.length) continue;
        if (++shown > 20) break;
        out.push(el("div", { class: "hub-group" },
          el("div", { class: "row", style: "margin-top:0" }, el("strong", { class: "mono" }, model.name),
            ...(model.capabilities || []).map((c) => pill(c)), el("span", { class: "muted" }, model.description || "")),
          el("table", { class: "builds" },
            el("thead", {}, el("tr", {}, ...["Variant", "Size", "Fits?", ""].map((h) => el("th", {}, h)))),
            el("tbody", {}, tags.map((t) => el("tr", {},
              el("td", { class: "mono" }, t.name, t.in_pool ? el("span", {}, " ", pill("in the pool", "ok")) : null),
              el("td", { class: "num" }, sizeWords(t.size_gb)), fitCell(t.size_gb, view),
              el("td", {}, el("button", { class: "small", onclick: (e) => add(e.target, t.name,
                { tag: t.name, engine, ...(t.size_gb ? { size_gb: t.size_gb } : {}) }) }, "Add"))))))));
      }
      if (!shown) out.push(el("p", { class: "muted" }, `Nothing in the library matches "${s.query}".`));
    }
    return out;
  };
  const runSearchHere = async () => {
    if (!s.query.trim()) return;
    s.loading = true; s.error = null; drawResults();
    try { s.results = await api.searchModels(s.query.trim()); } catch (error) { s.error = error.message; s.results = null; }
    s.loading = false;
    if (dialog.open) drawResults();
  };
  const where = [sources.hub ? "on the model hub" : null, sources.library ? "in Ollama's library" : null].filter(Boolean).join(" and ");
  const search = sources.hub || sources.library ? el("div", {},
    el("h3", { class: "choice-group" }, `Find another ${where}`),
    el("div", { class: "row tight" },
      el("input", { type: "search", class: "finder-search", value: s.query, "aria-label": "search for a model",
        placeholder: "a model's name, or part of it",
        oninput: (ev) => { s.query = ev.target.value; }, onkeydown: (ev) => { if (ev.key === "Enter") { ev.preventDefault(); runSearchHere(); } } }),
      el("button", { type: "button", class: "small", onclick: runSearchHere }, "Search")),
    results) : null;

  const typedName = el("input", { type: "text", class: "mono", "aria-label": "the model's name in the pool", placeholder: "its name in the pool" });
  const typedTag = el("input", { type: "text", class: "mono", "aria-label": "its build", placeholder: sources.fetch_hint || "its build" });
  const typed = sources.typed ? el("div", {},
    el("h3", { class: "choice-group" }, "Or name its build"),
    el("p", { class: "muted" }, `A build ${engine} fetches as written: ${sources.fetch_hint || "a build it fetches"}.`),
    el("div", { class: "row tight" }, typedName, typedTag,
      el("button", { type: "button", class: "small", onclick: (e) => {
        const tag = typedTag.value.trim();
        if (!fetchesAsWritten(tag)) { say(`${engine} does not fetch "${tag}" as written: it takes ${sources.fetch_hint}`); return; }
        add(e.target, typedName.value || tag, { tag, engine });
      } }, "Add"))) : null;

  refill(dialog,
    el("h2", { id: "host-models-title" }, view.edits === "pool_set" ? "Add a model to the pool's set" : `Add a model to ${id}`),
    el("p", { class: "muted" }, `${id} runs ${engine}. `,
      view.machine && view.machine.known
        ? `Its agent says: ${gigabytes(view.machine.memory_available_bytes)} of memory free of ${gigabytes(view.machine.memory_total_bytes)}`
          + (view.machine.card_memory_bytes ? `, a ${gigabytes(view.machine.card_memory_bytes)} card` : "")
          + `, ${gigabytes(view.machine.disk_free_bytes)} free on its disk. Whether a model fits is a guess from its download, said, never a gate.`
        : "Its agent has not said what the machine has, so whether a model fits is not known."),
    problem,
    el("h3", { class: "choice-group" }, "From the pool's catalog"),
    catalog,
    search,
    typed,
    sources.elsewhere ? el("p", { class: "muted" }, `New models for ${engine}: ${sources.elsewhere}. `,
      sources.elsewhere_screen ? el("a", { href: `#${sources.elsewhere_screen}`, onclick: () => dialog.close() },
        sources.elsewhere_screen === "models" ? "Models → Add model" : "Configuration") : null) : null,
    el("div", { class: "row wizard-nav" }, el("button", { type: "button", onclick: () => dialog.close() }, "Close")));
  drawResults();
  if (!dialog.open) dialog.showModal();
}

// A hosted API whose provider said its money ran out is out of routing until the operator says
// it is back (D164) — never retried as busy, which would spend every request on a refusal.
function outOfFundsLine(host) {
  return el("div", {}, pill("out of money", "bad"),
    el("div", { class: "muted" }, `since ${clock(host.out_of_funds_at)} — its provider said: ${host.out_of_funds}`));
}

function fundsRestoredButton(hostId) {
  return el("button", { class: "small", onclick: async (e) => {
    const ok = await confirmAction({
      title: `Route to ${hostId} again?`,
      body: el("div", {},
        el("p", {}, "Say this once the provider account has money again — topped up, or its limit raised at the provider."),
        el("p", { class: "muted" }, "Requests go to it at the router's next look. If the provider still refuses for money, it is taken out again on the first such answer; nothing is charged for a refusal.")),
      okLabel: "Its money is back",
    });
    if (ok) run(e.target, () => api.fundsRestored(hostId));
  } }, "Money is back");
}

function teardownSection(market) {
  const saved = (market.saved || {}).teardown;
  teardown.saved = saved;
  teardown.inputs = {};
  if (!saved) {
    return [
      el("h2", {}, "When a host is given up"),
      el("p", { class: "muted" }, "This pool's supervisor does not report its tear-down settings yet; restart it to edit them here."),
    ];
  }
  const rows = TEARDOWN_FIELDS.map(([section, key, kind, why, a, b, c]) => {
    const value = saved[key];
    const made = controlFor(kind, value, a, b, c);
    teardown.inputs[key] = { read: made.read, was: value === undefined ? null : value };
    return configRow(key, key, made, why);
  });
  const note = el("span", { class: "muted" }, teardown.message);
  return [
    el("h2", {}, "When a host is given up"),
    el("div", { class: "panel" },
      el("p", { class: "muted" }, "Every one of these decides how long a host that is not working still bills."),
      el("table", {}, el("tbody", {}, rows)),
      el("div", { class: "row" },
        el("button", { class: "primary", onclick: (e) => saveTeardown(e, note) }, "Save to configuration"),
        el("button", { class: "small", onclick: () => render() }, "Reset"),
        note)),
  ];
}

async function saveTeardown(event, note) {
  const body = { teardown: {} };
  for (const [key, { read, was }] of Object.entries(teardown.inputs)) {
    const now = read();
    if (JSON.stringify(now) !== JSON.stringify(was)) body.teardown[key] = now;
  }
  if (!Object.keys(body.teardown).length) { teardown.message = " nothing changed"; note.textContent = teardown.message; return; }
  const button = event.target;
  button.disabled = true;
  try {
    let answer;
    try {
      answer = await api.setSearch(body);
    } catch (error) {
      const changes = error.changes || [];
      const retype = changes.find((c) => c.requires_retype);
      if (!retype) throw error;
      const ok = await confirmAction({
        title: "This loosens a limit",
        body: el("div", {}, ...changes.map((c) => el("p", {}, c.detail))),
        retype: retype.value,
      });
      if (!ok) return;
      answer = await api.setSearch({ ...body, confirm: retype.value });
    }
    teardown.message = ` saved as version ${String(answer.version).slice(0, 8)}`;
  } catch (error) {
    teardown.message = ` ${error.message}`;
  } finally {
    note.textContent = teardown.message;
    button.disabled = false;
    setTimeout(render, 600);
  }
}
const allocation = { inputs: {}, mode: null, message: "" };

// Which listings the pool searches by itself (D80). Not a filter — a pool on `interruptible`
// never asks the on-demand listing, so a fixed-price host is not rejected, it is never seen.
// That was invisible here: the rejection list only names offers that were looked at.
// `cheaper` is what a file that names no mode rents by (D320).
const MODES = [
  ["interruptible", "interruptible — a bid or a spot price; can be taken away"],
  ["on_demand", "on demand — fixed price; nothing can take it away"],
  ["cheaper", "cheaper — search both listings, take whichever costs less (the default)"],
];

// What the next machine is bought as, what that needs, and the minimums the search used because
// of it (D111): an operator's own minimum stands where it is higher, and is raised where not.
function nextHostNote(market, { onlyWhenRaised = false } = {}) {
  const next = market.next_host;
  if (!next || !next.needs) return null;
  const { searched, typed, needs } = next;
  // A next host whose builds cannot be sized is not rented (D301): said whatever the minimums.
  if (next.cannot_size) {
    return el("div", { class: "muted", style: "margin-top:6px" }, `Nothing is rented: ${next.cannot_size}.`);
  }
  // Nor for one whose image failed on a rented machine before (D331): cleared on Models.
  if (next.failed_image) {
    return el("div", { class: "muted", style: "margin-top:6px" }, `Nothing is rented: ${next.failed_image}.`);
  }
  // Nor for one that could not fetch a gated build, with no read-only hub token saved (D395).
  if (next.no_hub_token) {
    return el("div", { class: "muted", style: "margin-top:6px" }, `Nothing is rented: ${next.no_hub_token}.`);
  }
  // Nor for one whose every image is known not to load a build's architecture: a profile's own image
  // (rented.profile_images) or a newer release is the way out.
  if (next.architecture) {
    return el("div", { class: "muted", style: "margin-top:6px" }, `Nothing is rented: ${next.architecture}.`);
  }
  const raised = searched.min_gpu_memory_gb > typed.min_gpu_memory_gb || searched.min_disk_gb > typed.min_disk_gb
    || (searched.gpus_multiple_of || 1) > (typed.gpus_multiple_of || 1);
  // What the profile states for itself stands in place of the values here (D393).
  const own = ownPolicyWords(next.own_policy);
  if (own) onlyWhenRaised = false;
  if (onlyWhenRaised && !raised) return null;
  const what = next.profile ? `bought as ${next.profile}, holding ${next.models.join(", ")}` : `holding ${next.models.join(", ")}`;
  const cards = (needs.cards_per_copy || 1) > 1
    ? `cards in whole groups of ${needs.cards_per_copy}, each of ≥ ${needs.card_memory_gb} GB,` : `a card of ≥ ${needs.card_memory_gb} GB`;
  return el("div", { class: "muted", style: "margin-top:6px" },
    `The next host is ${what}: it needs ${cards} and ${needs.disk_gb} GB of disk`,
    needs.unknown.length ? ` (${needs.unknown.join(", ")} not measured, not counted)` : "",
    raised ? ` — so the search asks for ≥ ${searched.min_gpu_memory_gb} GB of card and ${searched.min_disk_gb} GB of disk, above the ${typed.min_gpu_memory_gb} and ${typed.min_disk_gb} set here.`
      : " — within the minimums set here.",
    // The cards' platform its engine's image runs on (D303): asked for whatever is set here.
    (searched.accelerators || []).length ? ` Only ${searched.accelerators.join(", ")} cards are searched for: the platform its engine's image runs on.` : "",
    own ? ` Profile ${next.profile} states its own values, used in place of those here: ${own}.` : "",
    // But a country limit here holds as well as the profile's: what the two leave (D393).
    next.countries ? ` With the country limit here, its machines are rented ${next.countries}.` : "");
}

function searchSection(market) {
  const saved = (market.saved || {});
  search.saved = saved;
  search.inputs = {};
  search.mode = saved.mode || "cheaper";
  search.profile = saved.search_profile || "";
  search.saveAs = "";
  const profileSelect = el("select", { onchange: (e) => {
    const chosen = e.target.value;
    run(e.target, async () => { await api.setSearch({ search_profile: chosen }); render(); });
  } },
    el("option", { value: "", ...(search.profile ? {} : { selected: true }) },
      "(the pool's own offer_policy)"),
    ...(saved.search_profiles || []).map((name) =>
      el("option", { value: name, ...(search.profile === name ? { selected: true } : {}) }, name)));
  const modeSelect = el("select", {}, ...MODES.map(([value, label]) =>
    el("option", { value, ...(search.mode === value ? { selected: true } : {}) }, label)));
  const rows = SEARCH_FIELDS.filter(([section]) => saved[section]).map(([section, key, kind, why, a, b, c]) => {
    const value = saved[section][key];
    const made = controlFor(kind, value, a, b, c);
    search.inputs[`${section}.${key}`] = { read: made.read, section, key, was: value };
    return configRow(key, key, made, why);
  });

  const note = el("span", { class: "muted" }, search.message);
  if (!rows.length) {
    return [
      el("h2", {}, "What the pool looks for"),
      el("p", { class: "muted" }, "This pool's supervisor does not report its offer policy yet; restart it to edit the search here. Until then the Configuration screen is the place."),
    ];
  }
  return [
    el("h2", {}, "What the pool looks for"),
    el("div", { class: "panel" },
      el("div", { class: "row" },
        el("label", {}, "Search profile"), profileSelect,
        el("input", { type: "text", placeholder: "save these as…", style: "width:11rem",
                      oninput: (e) => { search.saveAs = e.target.value.trim(); } }),
        el("span", { class: "muted" },
          "a named set of these filters (D87) — save the values below under a name, and pick it here later")),
      el("div", { class: "row" },
        el("label", {}, "Rent by"), modeSelect,
        el("span", { class: "muted" },
          "which listings are searched at all — an offer in a listing the pool does not ask for "
          + "is never seen, and so never appears among the rejections below")),
      el("table", {}, el("tbody", {}, rows)),
      nextHostNote(market, { onlyWhenRaised: true }),
      el("div", { class: "row" },
        // Deliberately not through `run`: that refreshes the screen, which would rebuild this
        // form from the saved values and throw away what was just typed into it.
        el("button", { class: "primary", onclick: async (e) => {
          const button = e.target, label = button.textContent;
          button.disabled = true; button.textContent = "asking…";
          try {
            const fresh = await api.market(1, searchValues());
            refill(marketView.box, marketPanel(fresh));
            refill(marketView.quota, ...marketQuota(fresh));
            marketView.at = Date.now();
            marketView.last = fresh;
            marketView.searchedAs = marketAsks();
            document.querySelector(".chips")?.replaceWith(marketChips(fresh));
            stampMarket();
            search.message = fresh.problem
              ? ` the market could not be asked: ${fresh.problem}`
              : ` tried, not saved — ${fresh.passed} of ${fresh.seen} offers pass these values`;
          } catch (error) {
            search.message = ` ${error.message}`;
          } finally {
            note.textContent = search.message;
            button.disabled = false; button.textContent = label;
          }
        } }, "Try these"),
        el("button", { onclick: (e) => saveSearch(e, note, modeSelect) }, "Save to configuration"),
        el("button", { class: "small", onclick: () => render() }, "Reset"),
        note)),
  ];
}

function allocationSection(market) {
  const saved = market.saved || {};
  allocation.inputs = {};
  if (!saved.dynamic) {
    return [
      el("h2", {}, "How capacity is decided"),
      el("p", { class: "muted" }, "This pool's supervisor does not report its allocation settings yet; restart it to edit them here."),
    ];
  }
  allocation.mode = saved.allocation || "lease";
  const mode = el("select", {},
    el("option", { value: "lease", ...(allocation.mode === "lease" ? { selected: true } : {}) },
      "lease — the lease's worker count is the demand"),
    el("option", { value: "dynamic", ...(allocation.mode === "dynamic" ? { selected: true } : {}) },
      "dynamic — the traffic is the demand, the lease is the ceiling"),
  );

  const rows = ALLOCATION_FIELDS.filter(([section]) => saved[section]).map(([section, key, kind, why, a, b, c]) => {
    const value = saved[section][key];
    const made = controlFor(kind, value, a, b, c);
    allocation.inputs[`${section}.${key}`] = { read: made.read, section, key, was: value };
    return configRow(key, `${section === "dynamic" ? "" : "workers_auto: "}${key}`, made, why);
  });

  const note = el("span", { class: "muted" }, allocation.message);
  return [
    el("h2", {}, "How capacity is decided"),
    el("div", { class: "panel" },
      el("div", { class: "row" },
        el("label", {}, "Allocation"), mode,
        el("span", { class: "muted" },
          "Nothing is rented without an open lease and its dollar cap either way.")),
      el("table", {}, el("tbody", {}, rows)),
      el("div", { class: "row" },
        el("button", { class: "primary", onclick: (e) => saveAllocation(e, note, mode) },
          "Save to configuration"),
        el("button", { class: "small", onclick: () => render() }, "Reset"),
        note)),
  ];
}

function allocationValues() {
  const body = { allocation: null, dynamic: {}, workers_auto: {} };
  for (const { read, section, key } of Object.values(allocation.inputs)) body[section][key] = read();
  return body;
}

async function saveAllocation(event, note, mode) {
  const button = event.target, label = button.textContent;
  const wanted = allocationValues();
  const body = { dynamic: {}, workers_auto: {} };
  for (const { section, key, was } of Object.values(allocation.inputs)) {
    const now = wanted[section][key];
    if (JSON.stringify(now) !== JSON.stringify(was ?? null)) body[section][key] = now;
  }
  if (mode.value !== allocation.mode) body.allocation = mode.value;
  if (!body.allocation && !Object.keys(body.dynamic).length && !Object.keys(body.workers_auto).length) {
    allocation.message = " nothing changed";
    note.textContent = allocation.message;
    return;
  }
  button.disabled = true; button.textContent = "saving…";
  try {
    let answer;
    try {
      answer = await api.setSearch(body);
    } catch (error) {
      // Switching allocation on can loosen a limit; it comes back refused, with the plan.
      const changes = error.changes || [];
      const retype = changes.find((c) => c.requires_retype);
      if (!retype) throw error;
      const ok = await confirmAction({
        title: "This loosens a limit",
        body: el("div", {}, ...changes.map((c) => el("p", {}, c.detail))),
        retype: retype.value,
      });
      if (!ok) return;
      answer = await api.setSearch({ ...body, confirm: retype.value });
    }
    allocation.message = ` saved · ${(answer.changes || []).length} change(s) applied`;
    note.textContent = allocation.message;
    await refresh();
  } catch (error) {
    allocation.message = ` ${error.message}`;
    note.textContent = allocation.message;
  } finally {
    button.disabled = false; button.textContent = label;
  }
}

function searchValues() {
  const body = { offer_policy: {}, bidding: {} };
  for (const { read, section, key } of Object.values(search.inputs)) body[section][key] = read();
  return body;
}

function changedValues(mode) {
  const body = { offer_policy: {}, bidding: {} };
  const wanted = searchValues();
  for (const { section, key, was } of Object.values(search.inputs)) {
    const now = wanted[section][key];
    if (JSON.stringify(now) !== JSON.stringify(was ?? null)) body[section][key] = now;
  }
  // `mode` sits directly under `rented`, beside the policy rather than inside it.
  if (mode && mode.value !== search.mode) body.mode = mode.value;
  // A name typed into "save these as" sends the whole form as a new profile, not as an edit
  // to the one in force: saving is how you branch away from what you are looking at.
  if (search.saveAs) { body.save_profile_as = search.saveAs; body.offer_policy = searchValues().offer_policy; }
  return body;
}

async function saveSearch(event, note, mode) {
  const body = changedValues(mode);
  const count = Object.values(body).reduce(
    (n, section) => n + (typeof section === "object" ? Object.keys(section).length : 1), 0);
  if (!count) { search.message = " nothing changed"; note.textContent = search.message; return; }
  const button = event.target;
  button.disabled = true;
  try {
    let answer;
    try {
      answer = await api.setSearch(body);
    } catch (error) {
      // A change that loosens a limit comes back refused, with the plan that says why.
      const changes = error.changes || [];
      const retype = changes.find((c) => c.requires_retype);
      if (!retype) throw error;
      const ok = await confirmAction({
        title: "This loosens a limit",
        body: el("div", {}, ...changes.map((c) => el("p", {}, c.detail))),
        retype: retype.value,
      });
      if (!ok) return;
      answer = await api.setSearch({ ...body, confirm: retype.value });
    }
    search.message = ` saved · ${(answer.changes || []).length} change(s) applied`;
    note.textContent = search.message;
    await refresh();
  } catch (error) {
    alert(error.message);
  } finally {
    button.disabled = false;
  }
}

// The last search this page made, kept so moving between tabs shows it again without asking
// the provider. There is no timer: a search spends the provider's daily quota (D120).
const marketView = { box: null, stamp: null, button: null, quota: null, busy: false, at: 0, last: null,
  // What the next search asks: every provider (null) or the ones chosen, and which kinds; and
  // what the search shown below asked, so the chips can say when they differ.
  connections: null, kinds: "both", searchedAs: null };

// The chips that narrow the *next* search (providers.md §7.2): a provider each, and the two kinds.
// Moving one never searches — a search spends the provider's quota (D120) — and the row says
// when the next search will differ from what is shown below.
const providerName = (market, name) => ((market.by_connection || {})[name] || {}).display_name || name;
const marketAsks = () => `${marketView.kinds}|${marketView.connections ? [...marketView.connections].sort().join(",") : "all"}`;

function marketChips(shown) {
  const lines = shown.by_connection || {};
  const choosable = Object.entries(lines).filter(([, line]) => line.searchable);
  const chip = (key, label, on, toggle, title) => el("button", { type: "button", class: `chip${on ? " on" : ""}`, "data-chip": key,
    "aria-pressed": on ? "true" : "false", title, onclick: (e) => {
      toggle();
      e.target.closest(".chips").replaceWith(marketChips(marketView.last || shown));
      document.querySelector(`.chips [data-chip="${CSS.escape(key)}"]`)?.focus();  // keyboard stays put
    } }, label);
  const chosen = (name) => !marketView.connections || marketView.connections.has(name);
  const providers = choosable.length > 1 ? choosable.map(([name, line]) => chip(`p:${name}`, line.display_name || name, chosen(name), () => {
    const next = new Set(marketView.connections || choosable.map(([n]) => n));
    if (next.has(name)) { if (next.size > 1) next.delete(name); } else next.add(name);
    marketView.connections = next.size === choosable.length ? null : next;
  }, `ask ${line.display_name || name} in the next search`)) : [];
  const kinds = { both: ["interruptible", "on_demand"], interruptible: ["interruptible"], on_demand: ["on_demand"] };
  const has = (k) => (kinds[marketView.kinds] || kinds.both).includes(k);
  const kindChip = (k, label) => chip(`k:${k}`, label, has(k), () => {
    const now = new Set(kinds[marketView.kinds] || kinds.both);
    if (now.has(k)) { if (now.size > 1) now.delete(k); } else now.add(k);
    marketView.kinds = now.size === 2 ? "both" : [...now][0];
  }, `${label} offers in the next search`);
  const changed = marketView.searchedAs && marketView.searchedAs !== marketAsks();
  return el("div", { class: "row chips", role: "group", "aria-label": "What the next search asks" },
    el("span", { class: "muted" }, "Next search asks"), ...providers,
    providers.length ? el("span", { class: "muted" }, "·") : null,
    kindChip("interruptible", "interruptible"), kindChip("on_demand", "on demand"),
    changed ? el("span", { class: "warn-text small-text" }, "changed — press Search the market") : null);
}

// Each provider's search quota above the search, named — or that it has none. With one provider,
// its quota alone, as before: the top-level `search_quota` is only the first provider's.
function marketQuota(market) {
  const lines = Object.entries(market.by_connection || {});
  if (lines.length < 2) return [searchQuotaText(market.search_quota)];
  return lines.map(([name, line]) => el("div", { class: "small-text" },
    el("span", {}, `${line.display_name || name}: `),
    line.search_quota ? searchQuotaText(line.search_quota)
      : el("span", { class: "muted" }, line.why_not && !line.searchable ? `not searched — ${line.why_not}` : "no daily search limit")));
}

// A line per provider: what it returned and what passed, its quota, or why it was not asked.
function marketLines(market) {
  const lines = Object.entries(market.by_connection || {});
  if (lines.length < 2) return null;
  return el("table", { class: "market-lines" },
    el("thead", {}, el("tr", {}, el("th", {}, "Provider"), el("th", { class: "num" }, "Offers returned"),
      el("th", { class: "num" }, "Pass your policy"), el("th", {}, "Search quota"), el("th", {}, ""))),
    el("tbody", {}, lines.map(([name, line]) => el("tr", {},
      el("td", {}, line.display_name || name),
      el("td", { class: "num" }, line.asked && !line.error ? line.seen : "—"),
      el("td", { class: "num" }, line.asked && !line.error ? line.passed : "—"),
      el("td", { class: "muted small-text" }, line.search_quota ? searchQuotaText(line.search_quota) : "no daily limit"),
      el("td", { class: line.error ? "error" : "muted" }, line.error ? `could not be asked: ${line.error}` : line.why_not || "")))));
}

// What a provider does not report, said in words under the offers (providers.md §6).
function assumedLegend(market) {
  const words = { download_mbps: "download speed", reliability: "reliability", verified: "verified", download_per_gb: "download price" };
  const by = {};
  for (const offer of market.best || []) {
    for (const field of offer.assumed || []) (by[offer.connection] ||= new Set()).add(words[field] || field);
  }
  const lines = Object.entries(by);
  return lines.length ? el("p", { class: "muted small-text" }, "≈ not reported by the provider — the pool uses a stated default: ",
    lines.map(([name, fields]) => `${providerName(market, name)}: ${[...fields].join(", ")}`).join("; "),
    " (the account's assumed_… settings).") : null;
}

function marketSection(settings) {
  const shown = marketView.last || settings;
  marketView.box = el("div", {}, marketPanel(shown));
  marketView.stamp = el("span", { class: "muted" });
  marketView.button = el("button", { class: "small", onclick: () => refreshMarket() }, "Search the market");
  marketView.quota = el("div", {}, ...marketQuota(shown));
  if (!marketView.last) marketView.at = 0;
  stampMarket();
  return [
    el("div", { class: "row" },
      el("h2", {}, "Live market — the real offer pipeline, read-only"), marketView.button, marketView.stamp),
    marketView.quota,
    marketChips(shown),
    marketView.box,
  ];
}

const marketOnScreen = () =>
  state.screen === "rented" && marketView.box !== null && document.body.contains(marketView.box);

function stampMarket() {
  if (!marketView.stamp) return;
  marketView.stamp.textContent = marketView.busy
    ? " asking the provider…"
    // No platform left to search for (D303): the press asked no provider, and says so.
    : marketView.at && marketView.last && marketView.last.no_platform ? " no provider asked"
    : marketView.at ? ` searched at ${new Date(marketView.at).toLocaleTimeString()}` : " not searched yet";
}

async function refreshMarket() {
  if (marketView.busy || !marketOnScreen()) return;
  marketView.busy = true;
  marketView.button.disabled = true;
  stampMarket();
  try {
    const fresh = await api.market(1).catch((error) => ({ error: error.message }));
    marketView.last = fresh.error ? marketView.last : fresh;
    if (!fresh.error) marketView.searchedAs = marketAsks();
    if (marketOnScreen()) {  // the operator may have moved on while it was asked
      refill(marketView.box, marketPanel(fresh));
      if (!fresh.error) document.querySelector(".chips")?.replaceWith(marketChips(fresh));
      if (!fresh.error) refill(marketView.quota, ...marketQuota(fresh));
    }
  } finally {
    marketView.at = Date.now();
    marketView.busy = false;
    marketView.button.disabled = false;
    stampMarket();
  }
}

// The number of hosts the pool may rent at once. A configuration change like any other, so it
// goes validate → plan → apply, and raising it must be typed again (spec §1): more hosts is
// more money. The pool rents up to this many as demand needs them — it is a ceiling, not an
// order to rent that many.
function hostLimitControl(current) {
  const input = el("input", { type: "number", min: "0", max: "50", step: "1", value: String(current), style: "width:4.5rem" });
  const set = async (e) => {
    const wanted = Number(input.value);
    if (!Number.isInteger(wanted) || wanted < 0 || wanted === current) return;
    const button = e.target; button.disabled = true;
    try {
      const { text, version } = await api.getConfig();
      const pattern = /max_rented_hosts:\s*\d+/g;
      const found = text.match(pattern) || [];
      if (found.length !== 1) {
        alert("Could not find a single max_rented_hosts in the configuration file; change it on the Configuration screen.");
        return;
      }
      const candidate = text.replace(pattern, `max_rented_hosts: ${wanted}`);
      const plan = await api.planConfig(candidate);
      if (plan.errors && plan.errors.length) { alert(plan.errors.join("\n")); return; }
      const body = el("div", {}, ...plan.changes.map((c) => el("p", {}, c.detail)));
      const ok = await confirmAction({
        title: `Rent up to ${wanted} host${wanted === 1 ? "" : "s"} at once?`,
        body,
        retype: plan.changes.some((c) => c.requires_retype) ? String(wanted) : null,
      });
      if (!ok) return;
      await api.applyConfig(candidate, version);
      await refresh();
    } catch (error) {
      alert(error.message);
    } finally { button.disabled = false; }
  };
  return el("div", { class: "row" }, input, el("button", { class: "small", onclick: set }, "Set"));
}

const marketPanel = (market) => {
  if (market.error) return el("p", { class: "error" }, market.error);
  // No accelerator platform is left to search for (D303): the engine's, the policy's list and
  // the builds' do not agree on one, so no offer could pass and no provider was asked.
  if (market.no_platform) {
    return el("div", { class: "panel" },
      el("p", { class: "error" }, "No provider was asked: no offer could pass this search."),
      el("p", { class: "mono" }, market.no_platform));
  }
  if (market.searched === false) {
    return el("div", { class: "panel" },
      el("p", {}, "The market has not been searched from this page."),
      el("p", { class: "muted" },
        "The provider counts every offer a search returns against a daily quota, and the pool needs that quota to rent "
        + "and to replace hosts — so this page searches only when you press Search the market or Try these."));
  }
  const skipped = Object.entries(market.avoided || {});
  const avoidedNote = skipped.length ? el("p", { class: "muted" },
    "Skipped for now, each for its own reason: ",
    skipped.map(([machine, why]) => `${machine} (${why})`).join(" · ")) : null;
  // "Could not ask" is not "nothing out there" — say which, or an operator reads a throttled
  // provider as an empty market and goes looking for the wrong problem (D44).
  if (market.problem) {
    return el("div", { class: "panel" },
      el("p", { class: "error" }, "The market could not be asked, so this is not a picture of what is out there."),
      el("p", { class: "mono" }, market.problem),
      el("p", { class: "muted" }, "Nothing can be rented until a provider answers. A provider may limit searches by a daily quota of offers returned — once it is spent, every search is refused until it resets."));
  }
  const unasked = Object.entries(market.provider_errors || {});
  const linesShown = Object.keys(market.by_connection || {}).length > 1;  // the table says it there
  const unaskedNote = unasked.length && !linesShown ? el("p", { class: "warn-text" },
    `${unasked.map(([name, why]) => `${name} could not be asked (${why})`).join("; ")} — the offers below are the other providers' only.`) : null;
  // A provider this search did not ask because it sells none of the listings asked for (D317):
  // with one provider there is no table to say it in, and "0 offers seen" would read as no stock.
  const notAsked = Object.entries(market.by_connection || {}).filter(([, l]) => l.searchable && !l.asked && l.why_not);
  const notAskedNote = notAsked.length && !linesShown ? el("p", { class: "warn-text" },
    notAsked.map(([name, line]) => `${line.display_name || name} was not asked — ${line.why_not}`).join("; ")) : null;
  // Rejections with a column per provider, where more than one was asked.
  const askedNames = Object.entries(market.by_connection || {}).filter(([, l]) => l.asked && !l.error).map(([n]) => n);
  const perProvider = askedNames.length > 1;
  // Which accelerator platforms the next machine was searched for on, and why, where it could be
  // of more than one (D328): the offers below are those of the last searched.
  const platformsNote = market.platforms_said ? el("p", { class: "muted" },
    `Platforms: ${market.platforms_said} — the offers below are for ${market.platform} machines.`) : null;
  return el("div", {}, unaskedNote, notAskedNote, avoidedNote, platformsNote, marketLines(market), el("div", { class: "grid" },
    el("div", { class: "panel" },
      el("div", { class: "stat" }, `${market.passed} pass · ${market.rejected} rejected`),
      el("div", { class: "muted" }, `${market.seen} offers seen through your policy`),
      // Asked of the provider (D123): an offer failing these is never returned, so it is not
      // among the rejections below — and is not counted against the daily search quota.
      (market.filtered_by_provider || []).length ? el("div", { class: "muted" },
        `The provider was asked for only: ${market.filtered_by_provider.join(" · ")}`) : null,
      // What the disk has to hold, from the builds' own sizes (D108) — beside the disk the
      // host is rented with, so the two can be compared at a glance.
      market.policy ? el("div", { class: "muted" },
        `rented with ${market.policy.disk_gb} GB of disk · the models it would be bought for take ` +
        `${market.model_set_gb} GB` +
        ((market.model_sizes_unknown || []).length
          ? ` (not measured yet: ${market.model_sizes_unknown.join(", ")})` : "")) : null,
      nextHostNote(market),
      el("h2", {}, "Rejected, by reason"),
      el("table", {},
        perProvider ? el("thead", {}, el("tr", {}, el("th", {}, "Reason"),
          ...askedNames.map((n) => el("th", { class: "num" }, providerName(market, n))), el("th", { class: "num" }, "All"))) : null,
        el("tbody", {}, Object.entries(market.rejected_by_reason || {}).map(([reason, count]) => perProvider
          ? el("tr", {}, el("td", { class: "muted" }, reason),
            ...askedNames.map((n) => el("td", { class: "num" }, (market.by_connection[n].rejected_by_reason || {})[reason] || 0)),
            el("td", { class: "num" }, count))
          : el("tr", {}, el("td", { class: "num" }, count), el("td", { class: "muted" }, reason)))))),
    el("div", { class: "panel wide" }, el("h2", {}, "Best offers"),
      el("table", {},
        el("thead", {}, el("tr", {},
          el("th", {}, "Hardware"), el("th", {}, "Kind"), el("th", { class: "num" }, "Floor"), el("th", { class: "num" }, "Would pay"),
          el("th", { class: "num" }, "On-demand"), el("th", { class: "num" }, "$/GB"),
          el("th", { class: "num", title: "Workers a host rented from this offer would run" }, "Workers"),
          // What the list is ordered by, and what the pool rents by (D131); the score only filters.
          el("th", { class: "num", title: "Expected cost per worker-hour: the price, interruptions, the download and this machine's record here — the pool rents the lowest" }, "Per worker-hour"),
          el("th", {}, ""))),
        el("tbody", {}, (market.best || []).map((offer, index) => el("tr", {},
          el("td", {}, offer.would_rent ?? index === 0 ? el("strong", {}, offer.hardware) : offer.hardware,
            offer.would_rent ? el("span", { title: "what the pool would rent by itself now: the cheapest per worker-hour of the kinds its mode allows, across every provider" }, " ", pill("would rent", "ok")) : null,
            el("div", { class: "muted mono" }, `${offer.machine} · ${offer.gpu_memory_gb}GB · ${offer.country ? `${offer.country} · ` : ""}`,
              // A value the provider does not report is marked as assumed, never shown as measured (§6).
              (offer.assumed || []).includes("download_mbps")
                ? el("span", { title: "assumed: this provider does not report download speed" }, `≈${offer.download_mbps}Mbps`)
                : `${offer.download_mbps}Mbps`)),
          // A bid or a spot price can be taken away; a fixed price cannot. Same machine, different deal.
          el("td", {}, pricedPill(offer), offer.connection ? el("div", { class: "muted" }, providerName(market, offer.connection)) : null),
          el("td", { class: "num" }, pricedOf(offer) === "bid" ? rate(offer.floor) : "—"),
          el("td", { class: "num" }, el("strong", {}, rate(offer.would_bid))),
          el("td", { class: "num" }, rate(offer.on_demand)),
          el("td", { class: "num" }, `$${Number(offer.download_per_gb).toFixed(4)}`),
          // A profile's number is shown plainly; the default is marked, so it reads as unmeasured.
          el("td", { class: "num", title: offer.workers_from || "" },
            offer.workers ?? "—",
            offer.workers_from && offer.workers_from.startsWith("capacity profile") ? "" : el("span", { class: "muted" }, " default")),
          el("td", { class: "num", title: `score ${Math.round(offer.score)}` },
            offer.per_worker_hour == null ? "—" : `$${Number(offer.per_worker_hour).toFixed(4)}`),
          el("td", {}, offer.offer_id
            ? el("button", { class: "small", onclick: (e) => rentThis(e, offer) }, "Rent")
            : null))))),
      assumedLegend(market))));
};

// Renting one particular offer, the way it is listed: this machine, as a bid or at its fixed
// price. It is still the pool's policy deciding what may be rented — the list only shows what
// passes — and if the offer has gone by the time it is asked for, nothing is rented instead.
// How a host or offer is paid for (D132): a bid the pool sets, the provider's spot price, or a
// fixed on-demand price. Both bid and spot can be taken away; on demand cannot.
const PRICED = {
  bid: ["bid", "warn", "a bid — can be outbid at any moment"],
  spot: ["spot", "warn", "spot — the provider's price, which can change; it can be taken back at any time"],
  on_demand: ["on demand", "ok", "on demand — a fixed price; nothing can take it away"],
};
function pricedOf(row) {
  return row.priced || (row.interruptible === false || row.kind === "on_demand" ? "on_demand" : "bid");
}
function pricedPill(row) {
  const [label, tone] = PRICED[pricedOf(row)] || PRICED.bid;
  return pill(label, tone);
}

async function rentThis(event, offer) {
  const spend = Number(document.getElementById("prepare-spend")?.value || 1);
  const hours = Number(document.getElementById("prepare-hours")?.value || 1);
  const when = document.getElementById("prepare-when")?.value || "join";
  const priced = pricedOf(offer);
  const ok = await confirmAction({
    title: `Rent ${offer.hardware}${offer.connection ? ` from ${offer.connection}` : ""}?`,
    body: el("div", {},
      el("p", {}, priced === "on_demand"
        ? `On demand at ${rate(offer.would_bid)} — a fixed price. Nobody can take it away; it runs until the lease ends or you release it.`
        : priced === "spot"
          ? `At the spot price, ${rate(offer.would_bid)}, set by the provider. It can change while the host runs, and the host can be taken back at any time.`
          : `A bid of ${rate(offer.would_bid)} (floor ${rate(offer.floor)}). Cheaper, and it can be outbid at any moment.`),
      el("p", {}, `Worst case: ${money(spend)} over ${hours}h, this one host. Machine ${offer.machine}${offer.country ? ` in ${offer.country}` : ""} · ${offer.gpu_memory_gb} GB · ${offer.workers} workers.`),
      (offer.assumed || []).length ? el("p", { class: "muted" },
        `Not reported by the provider, and assumed: ${offer.assumed.map((f) => ({ download_mbps: "download speed", reliability: "reliability", verified: "verified", download_per_gb: "download price" })[f] || f).join(", ")}.`) : null,
      el("p", { class: "muted" }, "Cap and time limit come from the Prepare a host panel above. If this offer has gone, nothing else is rented in its place.")),
  });
  if (!ok) return;
  run(event.target, () => api.prepare({
    max_spend: spend, max_hours: hours, when_ready: when, offer_id: offer.offer_id, kind: offer.kind,
    connection: offer.connection,
  }));
}

function preparePanel() {
  const spend = el("input", { id: "prepare-spend", type: "number", step: "0.01", value: "1.00", style: "width:6rem" });
  const hours = el("input", { id: "prepare-hours", type: "number", step: "0.5", value: "1", style: "width:5rem" });
  const when = el("select", { id: "prepare-when" }, el("option", { value: "join" }, "join the pool"), el("option", { value: "park" }, "park it"), el("option", { value: "destroy" }, "destroy"));
  const kind = el("select", {},
    el("option", { value: "" }, "as the pool is configured"),
    el("option", { value: "interruptible" }, "interruptible — a bid or a spot price; cheaper, can be taken away"),
    el("option", { value: "on_demand" }, "on demand — fixed price; nothing can take it away"));
  return el("div", { class: "panel" }, el("h2", {}, "Prepare a host"),
    el("p", { class: "muted" }, "Its own small lease: rent, load the model set, verify, then join, park or destroy. Borrows no authority from any other lease."),
    el("label", {}, "Dollar cap ", spend),
    el("label", {}, "Time limit (hours) ", hours),
    el("label", {}, "When ready ", when),
    el("label", {}, "Rent it ", kind),
    el("p", { class: "muted" }, "Or pick one machine: every offer on the ", el("a", { href: "#rented/finding" }, "Finding machines"), " tab has its own Rent button."),
    el("div", { class: "row" }, el("button", { class: "primary", onclick: async (e) => {
      const worst = el("div", {}, el("p", {}, `This spends money. Worst case: ${money(Number(spend.value))} over ${hours.value}h, one host.`),
        el("p", { class: "muted" }, "The pool bids on the best offer its policy allows, and stops at the cap less that provider's safety margin."));
      if (!(await confirmAction({ title: "Prepare a host?", body: worst }))) return;
      run(e.target, () => api.prepare({
        max_spend: Number(spend.value), max_hours: Number(hours.value), when_ready: when.value,
        ...(kind.value ? { kind: kind.value } : {}),
      }));
    } }, "Prepare a host")));
}

screens.models = (status) => {
  // What the pool resolved for each (host, logical model) — the build that is actually served
  // there, and whether *that tag* is resident. A logical name is never what the engine holds.
  const rows = [];
  for (const host of [...status.hosts, ...status.rented]) {
    for (const model of status.model_set || []) {
      const served = (host.served || {})[model];
      // A model's own residency where its entry says one, else the host's (D272).
      const own = (host.model_residency || {})[model];  // by model name, as /pool/status gives it
      rows.push({ host: host.host_id, model, served, residency: own || host.residency || "pinned" });
    }
  }
  // Loaded is what a pinned host needs; on disk is enough for an on-demand one, whose engine
  // loads on first use. Not on disk is missing on either: nothing is ever downloaded for a request.
  const residentPill = (row) => {
    const label = variant(row.model, row.served.tag);
    if (row.served.resident) return pill("resident ✓" + label, "ok");
    if (row.served.available && row.residency === "on_demand") return pill("on disk · loads on use" + label, "ok");
    // Pinned, and served while its agent loads it: the engine would load it on first use (D283).
    if (row.served.served_while_loading) return pill("on disk · loading, served meanwhile" + label, "ok");
    if (row.served.available) return pill("on disk, not loaded ✗" + label, "bad");
    return pill("missing ✗" + label, "bad");
  };
  const schema = (value) => value === true ? "enforces" : value === false ? "ignores" : "unknown";
  // What the host's engine or agent says the build takes besides text (D143) — for a clip's build,
  // whether it takes a picture to start from (D282) and reference pictures to draw from (D284), and
  // whether it draws without guidance (D326); unknown where it says nothing.
  const inputWords = { reference_images: "reference pictures" };
  const takes = (served) => !Array.isArray(served.inputs) ? "unknown"
    : (served.inputs.length ? served.inputs.map((name) => inputWords[name] || name).join(", ") : "nothing")
      + (served.unguided ? " · draws without guidance" : "");
  // "mlx variant" for gemma4:e4b served as gemma4:e4b-mlx; nothing when the tag is the name.
  const variant = (model, tag) => {
    if (!tag || tag === model) return "";
    const suffix = tag.startsWith(model) ? tag.slice(model.length).replace(/^[-:_]/, "") : tag;
    return ` (${suffix} variant)`;
  };
  return [
    el("h1", {}, "Models"),
    el("p", { class: "muted" }, "What each host serves now: the variant of each model it was given, and whether it is loaded. A host missing what it was given is not routed to."),
    el("div", { class: "panel" }, el("h2", {}, "The pool's model set"),
      el("div", { class: "mono" }, (status.model_set || []).join("  ·  ") || "—")),
    el("h2", {}, "Per host"),
    el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Host"), el("th", {}, "Model"), el("th", {}, "Build served"),
        el("th", {}, "Runtime class"), el("th", {}, "Schema"), el("th", {}, "Takes besides text"), el("th", {}, "Resident"))),
      el("tbody", {}, rows.map((row) => el("tr", {},
        el("td", { class: "mono" }, row.host),
        el("td", { class: "mono" }, row.model),
        el("td", { class: "mono" }, row.served ? row.served.tag : el("span", { class: "muted" }, "no usable variant")),
        el("td", { class: "muted" }, row.served ? row.served.runtime_class : "—"),
        el("td", { class: "muted" }, row.served ? schema(row.served.enforces_schema) : "—"),
        el("td", { class: "muted" }, row.served ? takes(row.served) : "—"),
        el("td", {}, row.served ? residentPill(row) : pill("not served", "bad")))))),
    el("p", { class: "muted" }, "The models each of your own machines holds are chosen on ",
      el("a", { href: "#hosts" }, "Hosts"), ", under Models on that machine — from this catalog, the model hub or Ollama's library. What each rented machine holds is chosen under ",
      el("a", { href: "#rented/engine" }, "Rented capacity → Profiles"), "; hosted APIs' models on ",
      el("a", { href: "#providers" }, "Providers"), "; trained models are added below."),
    hubTokensPanel(),
    trainedPanel(status),
  ];
};

// --- the model hub's tokens (D182, D184) ---
//
// Whether each is saved, as the pool says — never the token. A token is typed into the dialog a
// provider's credential is typed into, sent once, tested with the hub, and dropped from the page
// as the dialog closes: the Models screen redraws on every status, so it never holds one.
const hubView = { saved: null, problem: null };
const HUB_ROLES = {
  read: { label: "Read-only token", use: "Given only to rented machines that fetch from a gated or private repository of the hub, or one it could not be asked about. One that can write is refused." },
  write: { label: "Write token", use: "Stays on the pool's machine: puts files uploaded here into your own hub repository. Never given to a machine." },
};

async function loadHubTokens() {
  try { hubView.saved = await api.hubTokens(); hubView.problem = null; } catch (error) { hubView.problem = error.message; }
}

function hubTokensPanel() {
  if (hubView.saved === null && hubView.problem === null) {
    hubView.problem = "";  // asked once; the answer redraws the screen
    loadHubTokens().then(() => { if (state.screen === "models" && !typingOnScreen()) render(); });
  }
  const saved = hubView.saved;
  const secure = saved ? saved.secure_transport : false;
  const row = (role) => {
    const s = saved ? saved[role] : null;
    const said = !s ? el("span", { class: "muted" }, "—")
      : !s.saved ? el("span", { class: "muted" }, "not saved")
      : el("span", {}, s.for_this_hub ? pill("saved", "ok") : pill("saved for another hub", "warn"),
        ` ${shortWhen(s.set_at)}`,
        s.for_this_hub ? null : el("div", { class: "warn-text small-text" }, `Saved for another hub address than ${saved.hub}, so it is not used: type it in again.`));
    return el("tr", { "data-hub-token": role },
      el("td", {}, el("strong", {}, HUB_ROLES[role].label), el("div", { class: "muted small-text" }, HUB_ROLES[role].use)),
      el("td", {}, said),
      el("td", {}, el("div", { class: "row" },
        el("button", { class: "small", disabled: !secure || undefined, onclick: () => hubTokenDialog(role, s) },
          s && s.saved ? "Replace" : "Type in"),
        s && s.saved ? el("button", { class: "small danger", onclick: (e) => removeHubToken(e.target, role) }, "Remove") : null)));
  };
  return el("div", { class: "panel" },
    el("h2", {}, "Model hub tokens"),
    el("p", { class: "muted" }, "Kept by the pool's supervisor in owner-only files. A token is sent once from here, tested with the hub, ",
      "and never shown again — not here, not in a log."),
    hubView.problem ? el("p", { class: "error" }, hubView.problem, " ",
      el("button", { class: "small", onclick: () => { hubView.saved = null; hubView.problem = null; render(); } }, "Try again")) : null,
    el("table", {}, el("tbody", {}, row("read"), row("write"))),
    saved && !secure ? el("p", { class: "warn-text" }, "This page is not on HTTPS or the pool's own machine, so a token cannot be typed in here.") : null);
}

function hubTokenDialog(role, saved) {
  const { dialog, opening } = providerDialog();
  const secret = secretField(HUB_ROLES[role].label, SECRET_HINT);
  const result = el("div", { role: "alert" });
  const save = el("button", { class: "primary", type: "submit", disabled: true }, "Test and save");
  secret.input.addEventListener("input", () => { save.disabled = !secret.input.value.trim(); });
  const form = el("form", { method: "dialog" });
  form.onsubmit = async (event) => {
    event.preventDefault();
    const value = secret.input.value.trim();
    if (!value) return;
    save.disabled = true;
    save.textContent = "testing…";
    try {
      await api.saveHubToken(role, value);
      if (providersView.opened === opening) dialog.close();  // never another dialog opened meanwhile
      await loadHubTokens();
      await render();
    } catch (error) {
      refill(result, el("p", { class: "error" }, error.message));
      save.disabled = false;
    } finally {
      save.textContent = "Test and save";
    }
  };
  fill(form,
    dialogTitle(`${saved && saved.saved ? "Replace" : "Type in"} the hub's ${role === "read" ? "read-only" : "write"} token`),
    el("p", { class: "muted" }, HUB_ROLES[role].use),
    secret.node, result,
    el("div", { class: "row" }, el("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), save));
  refill(dialog, form);
  dialog.showModal();
  secret.input.focus();
}

async function removeHubToken(button, role) {
  const ok = await confirmAction({ title: `Remove the hub's ${role === "read" ? "read-only" : "write"} token?`, okLabel: "Remove",
    body: role === "read" ? "Rented machines are then given no token: weights of a gated or private repository cannot be fetched."
      : "Files uploaded here can then not be put into your hub repository." });
  if (!ok) return;
  button.disabled = true;
  try {
    await api.removeHubToken(role);
    await loadHubTokens();
    await render();
  } catch (error) {
    alert(error.message);
    button.disabled = false;
  }
}

// --- Add a trained model (S15, D178–D182) ---
//
// A model the operator trained: an ONNX file — uploaded here or on the hub — whose inputs and
// outputs the pool reads from the file, each given how it arrives and what it means; or a container
// image by digest. Test holds the declarations to the file; Add writes the catalog, the model set
// and the hosts that hold it in one change. The draft lives across renders until it is added.
const trained = { kind: "onnx", tag: "", file: null, inputs: [], outputs: [], name: "", port: 8080,
  max_batch: 8, memory_gb: "", card: false, hosts: new Set(), problems: null, busy: "", start: "",
  weightsHub: "", weightsInclude: "", weightsFound: null,
  // What the image's registry said at Test (D331), what was not checked, and an example
  // input a rented machine's server must answer before it serves.
  imageFound: null, warnings: [], example: "", addedSaid: [],
  // Rented machines run it as a profile of its own (D211): its name, until the operator types one.
  rentAs: false, profileName: "",
  logins: null, login: { registry: "", username: "", password: "" } };

// A profile's name made from a model's, as the Profiles screen makes one; a name must start with a
// letter or digit.
const profileNameFor = (model) => profileName((model || "").trim().replace(/^[^A-Za-z0-9]+/, "")).trim();

function trainedBuild() {
  const needs = {};
  if (trained.memory_gb && trained.kind === "container") needs.memory_gb = Number(trained.memory_gb);
  if (trained.card) needs.card = true;
  const build = { tag: trained.tag.trim(), engine: trained.kind };
  if (Object.keys(needs).length) build.needs = needs;
  if (trained.kind === "container") {
    // One word a line: the argument list a rented machine starts the image's server with (D183).
    const start = trained.start.split("\n").map((w) => w.trim()).filter(Boolean);
    // Weights from the hub (D208): the agent fetches them onto each machine that holds the model.
    const include = trained.weightsInclude.split("\n").map((p) => p.trim()).filter(Boolean);
    const weights = trained.weightsHub.trim()
      ? { weights: { hub: trained.weightsHub.trim(), ...(include.length ? { include } : {}) } } : {};
    return { ...build, port: Number(trained.port), ...(start.length ? { start } : {}), ...weights, ...exampleOf() };
  }
  const numbers = (text) => text.split(",").map((v) => Number(v.trim())).filter((v) => !Number.isNaN(v));
  const inputs = {}, outputs = {};
  for (const i of trained.inputs) {
    const decl = { as: i.as, input: i.input };
    if (i.as === "image") {
      Object.assign(decl, { size: [Number(i.width), Number(i.height)], channels: i.channels, layout: i.layout });
      if (i.scale) decl.scale = Number(i.scale);
      if (i.mean.trim()) decl.mean = numbers(i.mean);
      if (i.std.trim()) decl.std = numbers(i.std);
    }
    if (i.as === "features") decl.names = i.names.split(",").map((n) => n.trim()).filter(Boolean);
    inputs[i.name] = decl;
  }
  for (const o of trained.outputs.filter((o) => o.keep)) {
    const decl = { as: o.as, output: o.output };
    if (o.as === "scores") {
      const labels = o.labels.split("\n").map((l) => l.trim()).filter(Boolean);
      if (labels.length) decl.labels = labels;
      if (o.softmax) decl.softmax = true;
      if (o.top_k) decl.top_k = Number(o.top_k);
    }
    outputs[o.name] = decl;
  }
  return { ...build, spec: { inputs, outputs }, max_batch: Number(trained.max_batch) || 1 };
}

// The example input a container build's rented machine is asked before it serves (D331):
// `inputs` as an app sends them, typed as JSON. Empty: none.
function exampleOf() {
  const typed = trained.example.trim();
  if (!typed) return {};
  let example;
  try { example = JSON.parse(typed); } catch { throw new Error("The example input is not JSON: write the inputs as an app sends them, e.g. {\"prompt\": \"a red apple\"}."); }
  if (!example || typeof example !== "object" || Array.isArray(example)) {
    throw new Error("The example input is one object: the inputs as an app sends them, e.g. {\"prompt\": \"a red apple\"}.");
  }
  return { example };
}

// What the image's registry said at Test (D331), in a line, where it found the image as its
// machines need it: the platforms it offers, its size, the cards it says it is built for, whose
// login. Its problems are said under "Not yet", and an image not checked among the warnings.
function imageFoundLine(found) {
  if (!found || !found.ok) return null;
  const parts = [`offers ${(found.platforms || []).join(", ") || "no platform it says"}`];
  if (found.size_bytes) parts.push(`${bytesWords(found.size_bytes)} to download`);
  parts.push(found.accelerator === "cuda" ? "built for NVIDIA's cards" : found.accelerator === "rocm" ? "built for AMD's cards"
    : "does not say which cards it is built for");
  parts.push(found.login ? `pulled with ${found.login}` : "pulled without a login");
  return el("p", { id: "image-found" }, pill("found in its registry", "ok"), ` ${parts.join(" · ")}`);
}

// Container images no machine is rented for, each having failed on a rented machine (D331):
// why, and a word to rent for it again. A build that names another digest needs none.
function failedImagesPanel(status) {
  const failed = status.failed_images || [];
  if (!failed.length) return null;
  const clear = (image) => async (e) => {
    const sure = await confirmAction({ title: "Rent for this image again?", okLabel: "Clear",
      body: el("p", {}, "Machines will be rented for ", el("span", { class: "mono" }, image),
        " again, under a lease that may rent. Clear it once its fault is fixed — a login saved, a registry back — ",
        "or a build that names another digest needs no clearing.") });
    if (sure) run(e.target, () => api.clearFailedImage(image));
  };
  return el("div", { class: "panel" },
    el("h3", {}, "Images not rented for"),
    el("p", { class: "muted" }, "Each failed on a rented machine — it could not be pulled, or its server did not serve as the ",
      "predict contract asks. The same image fails the same way on every machine, so none is rented for it until its build ",
      "names another digest — or, where it failed on its example input, another example — a machine serves it, or you ",
      "clear it here."),
    el("table", {}, el("tbody", {}, failed.map((f) => el("tr", {},
      el("td", { class: "mono" }, f.image), el("td", {}, f.example ? `${f.why} (on its example input)` : f.why),
      el("td", {}, clock(f.failed_at)),
      el("td", {}, el("button", { class: "small", onclick: clear(f.image) }, "Clear")))))));
}

function readDeclarations(found) {
  const safe = (n) => n.replace(/[^A-Za-z0-9_-]/g, "_").replace(/^[^A-Za-z_]/, "_").slice(0, 64) || "x";
  trained.inputs = found.inputs.map((i) => {
    const shape = i.shape || [];
    const picture = shape.length === 4;
    const nchw = picture && (shape[1] === 3 || shape[1] === 1);
    const side = (k) => (typeof shape[k] === "number" ? shape[k] : 224);
    return { name: safe(i.name), input: i.name, type: i.type, shape, as: picture ? "image" : shape.length === 2 ? "features" : "tensor",
      width: nchw ? side(3) : side(2), height: nchw ? side(2) : side(1), channels: (nchw ? shape[1] : shape[3]) === 1 ? "gray" : "rgb",
      layout: nchw || !picture ? "nchw" : "nhwc", scale: "255", mean: "", std: "",
      names: typeof shape[1] === "number" && shape.length === 2 ? Array.from({ length: shape[1] }, (_, k) => `f${k}`).join(", ") : "" };
  });
  trained.outputs = found.outputs.map((o) => ({ name: safe(o.name), output: o.name, type: o.type, shape: o.shape || [],
    keep: true, as: (o.shape || []).length === 2 ? "scores" : "tensor", labels: "", softmax: true, top_k: "" }));
}

// What Test found no longer stands once either weights field changes: taken off the page at once,
// since redrawing the form on every key would take the cursor out of the field.
function weightsChanged() {
  trained.weightsFound = null;
  document.getElementById("weights-found")?.remove();
}

function bytesWords(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

// Whether Add can give the model a profile of its own that the pool rents (D211), and if not, why:
// renting set up, a build of an engine a rented machine runs, and a pool that rents by profiles —
// a pool renting without them would have its rented machines hold this model alone.
function rentedProfileChoice(status) {
  const engine = status.engine || {};
  if (!status.renting) return { offered: false, why: null };
  if (!status.renting.set_up) return { offered: false, why: "renting is not set up yet (Rented capacity)" };
  if (!(engine.rentable || []).includes(trained.kind)) return { offered: false, why: `no rented machine runs ${trained.kind}` };
  if (!(engine.rent_profiles || []).length) {
    return { offered: false, why: "this pool rents without model profiles; set them up on Rented capacity → Profiles first" };
  }
  return { offered: true, taken: (engine.profiles || []).map((p) => p.name) };
}

function rentedProfileRow(renting) {
  if (!renting.offered) {
    return renting.why ? el("div", { class: "muted" }, el("span", { class: "k" }, "Rented machines "), renting.why) : null;
  }
  const fallback = profileNameFor(trained.name);
  const name = el("input", { id: "rent-profile-name", class: "mono", value: trained.profileName, size: 20,
    placeholder: fallback || "profile name", "aria-label": "profile name",
    oninput: (e) => { trained.profileName = e.target.value; } });
  return el("div", { class: "rent-profile" },
    el("label", {}, el("input", { type: "checkbox", checked: trained.rentAs,
      onchange: (e) => { trained.rentAs = e.target.checked; } }), " Rented machines: as profile "), name,
    el("p", { class: "muted" }, "Adds a model profile of this model alone and ticks it for the pool to rent, in the same write: ",
      "rented machines are bought for it as for any rented profile, under an open lease that may rent. ",
      "Saving shows what it changes first. ",
      renting.taken.length ? `Profiles already in the pool: ${renting.taken.join(", ")}.` : ""));
}

function trainedPanel(status) {
  const redraw = () => render();
  const field = (label, input) => el("label", { class: "field" }, el("span", { class: "k" }, label), input);
  const text = (value, set, attrs = {}) => el("input", { value, ...attrs, oninput: (e) => set(e.target.value) });
  const choice = (value, options, set) => el("select", { onchange: (e) => { set(e.target.value); redraw(); } },
    options.map((o) => el("option", { value: o, selected: o === value }, o)));
  const hosts = (status.hosts || []).filter((h) => h.engine === trained.kind);
  const busy = (what, work) => async () => {
    trained.busy = what; redraw();
    try { await work(); } catch (error) { alert(error.message); } finally { trained.busy = ""; redraw(); }
  };
  const read = busy("reading the file", async () => {
    if (trained.file) trained.tag = (await api.uploadModel(trained.file)).tag;
    readDeclarations(await api.inspectModel(trained.tag.startsWith("upload/") ? { upload: trained.tag } : { hub: trained.tag.trim() }));
    trained.problems = null;
  });
  // Patterns with no repository would be dropped from the build without a word.
  const weightsNamed = () => {
    if (trained.kind === "container" && trained.weightsInclude.trim() && !trained.weightsHub.trim()) {
      throw new Error("Name the repository the weights come from, or clear the list of files.");
    }
  };
  const renting = rentedProfileChoice(status);
  const test = busy("testing", async () => {
    weightsNamed();
    // Asked as for rented machines where the form will give it a profile (D331).
    const tested = await api.testModel(trainedBuild(), renting.offered && trained.rentAs);
    trained.problems = tested.problems;
    trained.warnings = tested.warnings || [];
    trained.weightsFound = tested.weights || null;
    trained.imageFound = tested.image || null;
  });
  const add = busy("adding", async () => {
    weightsNamed();
    const body = { name: trained.name.trim(), build: trainedBuild(), hosts: [...trained.hosts] };
    let added;
    if (renting.offered && trained.rentAs) {
      // A profile of its own, rented: the whole pool's renting changes, so its plan is shown first.
      body.profile = { name: (trained.profileName || profileNameFor(body.name)).trim(), rent: true };
      added = await planThenSave((extra) => api.addTrained({ ...body, ...extra }),
        `Add ${body.name} and rent machines for it as profile ${body.profile.name}?`, "Add");
      if (!added) return;
    } else {
      added = await api.addTrained(body);
    }
    Object.assign(trained, { tag: "", file: null, inputs: [], outputs: [], name: "", problems: null, hosts: new Set(),
      weightsHub: "", weightsInclude: "", weightsFound: null, rentAs: false, profileName: "",
      imageFound: null, warnings: [], example: "",
      // What was not checked is said after the form is cleared: its image was added unchecked.
      addedSaid: (added && added.warnings) || [] });
    await refresh();
  });
  const containers = async () => {
    if (status.containers_enabled) { await api.setContainers(false); await refresh(); return; }
    const sure = await confirmAction({
      title: "Turn containers on", retype: status.pool, retypeLabel: "Type the pool's name to confirm", okLabel: "Turn on",
      body: "A container build's image runs its own code on every machine that holds it whose owner has not set " +
        "run_containers: never. Anyone with the admin key can then add an image of their choosing (D180).",
    });
    if (sure) { await api.setContainers(true, status.pool); await refresh(); }
  };
  const registryLogins = () => {
    if (trained.logins === null) {
      trained.logins = [];
      // Their answer draws the screen again, as the hub's tokens' does — but never under a field
      // being typed into, which would lose its focus: the operator may begin to type before it
      // comes (found in CI). The next status update shows them once the field is left.
      api.registryLogins().then((r) => {
        trained.logins = r.logins || [];
        if (state.screen === "models" && !typingOnScreen()) render();
      }).catch(() => {});
    }
    const save = busy("saving the login", async () => {
      await api.saveRegistryLogin({ ...trained.login });
      trained.login = { registry: "", username: "", password: "" };
      trained.logins = (await api.registryLogins()).logins || [];
    });
    const remove = (registry) => busy("removing the login", async () => {
      await api.removeRegistryLogin(registry);
      trained.logins = (await api.registryLogins()).logins || [];
    });
    return el("div", {},
      el("h3", {}, "Private registries, for rented machines"),
      el("p", { class: "muted" }, "A login is kept by the pool and handed only to the provider's own create call, so the provider can pull ",
        "a private image. The rented machine's own Docker pulls it, so whoever runs that machine can capture the login: ",
        "give a pull-only token scoped to these images, never your password. Removing one removes the pool's copy only. ",
        "Your own machines use their own Docker login."),
      trained.logins.length
        ? el("table", {}, el("tbody", {}, trained.logins.map((l) => el("tr", {},
            el("td", { class: "mono" }, l.registry), el("td", {}, l.username),
            el("td", {}, el("button", { class: "small", onclick: remove(l.registry), disabled: !!trained.busy }, "Remove"))))))
        : el("p", { class: "muted" }, "No login saved."),
      el("div", {},
        field("Registry", text(trained.login.registry, (v) => { trained.login.registry = v; }, { placeholder: "ghcr.io", class: "mono" })),
        field("User", text(trained.login.username, (v) => { trained.login.username = v; })),
        field("Pull-only token", text(trained.login.password, (v) => { trained.login.password = v; }, { type: "password", autocomplete: "off" })),
        el("button", { onclick: save, disabled: !!trained.busy }, trained.busy === "saving the login" ? "saving…" : "Save login")));
  };
  const onnx = trained.kind === "onnx";
  return el("div", { class: "panel" },
    el("h2", {}, "Add a trained model"),
    el("p", { class: "muted" }, "A model you trained that is not a language or speech model — a classifier, a detector, a forecaster. ",
      "Apps ask it with POST /v1/predict: {model, inputs} → {model, outputs}."),
    field("Comes as", choice(trained.kind, ["onnx", "container"], (v) => { trained.kind = v; trained.inputs = []; trained.outputs = []; })),
    onnx
      ? el("div", {},
          field("The file", el("input", { type: "file", accept: ".onnx", onchange: (e) => { trained.file = e.target.files[0] || null; } })),
          field("…or on the hub", text(trained.tag, (v) => { trained.tag = v; }, { placeholder: "owner/repo/model.onnx", class: "mono" })),
          el("button", { onclick: read, disabled: !!trained.busy }, trained.busy === "reading the file" ? "reading…" : "Read the file"))
      : el("div", {},
          el("p", {}, "Containers are ", status.containers_enabled ? pill("on", "ok") : pill("off", "bad"), " ",
            el("button", { onclick: containers }, status.containers_enabled ? "Turn off" : "Turn on…")),
          field("Image, by digest", text(trained.tag, (v) => { trained.tag = v; }, { placeholder: "registry.example/me/model@sha256:…", class: "mono" })),
          field("Port it answers on", text(String(trained.port), (v) => { trained.port = v; }, { type: "number", min: 1, max: 65535 })),
          el("p", { class: "muted" }, "The image serves POST /v1/predict, GET /v1/models and GET /health on that port. One image per host."),
          field("Start on a rented machine", el("textarea", { rows: 3, class: "mono", placeholder: "one word a line, e.g.\npython\n-m\nserver",
            oninput: (e) => { trained.start = e.target.value; } }, trained.start)),
          el("p", { class: "muted" }, "Only for renting: a provider starts a rented machine with its own command, not the image's. ",
            "Your own machines run the image's own entrypoint."),
          field("Weights from the hub", text(trained.weightsHub, (v) => { trained.weightsHub = v; weightsChanged(); },
            { placeholder: "owner/repository — leave empty if the image carries them", class: "mono" })),
          el("div", {},
            field("Which files", el("textarea", { rows: 4, class: "mono",
              placeholder: "one pattern a line, e.g.\nmodel_index.json\ntransformer/*\nvae/*",
              oninput: (e) => { trained.weightsInclude = e.target.value; weightsChanged(); } }, trained.weightsInclude)),
            el("p", { class: "muted" }, "With weights named, the pool's agent fetches these onto each machine that holds the model — ",
              "a rented one with the hub's read-only token if one is saved and the repository needs it, your own with its own HF_TOKEN — and the server finds them ",
              "at $GPM_WEIGHTS (read-only, offline). Test reads the hub as a rented machine would."),
            el("p", { class: "muted" }, "No files listed: the agent's usual ",
              "choice — everything but documentation, one weight format. On rented machines the pool's agent must go on them ",
              "(agent_on_rented_hosts)."),
            trained.weightsFound ? el("p", { id: "weights-found" }, pill("found on the hub", "ok"),
              ` ${trained.weightsFound.all_files ? "at most " : ""}${trained.weightsFound.files} files, `
              + `${bytesWords(trained.weightsFound.size_bytes)} to fetch onto each machine`) : null),
          field("Example input", el("textarea", { rows: 3, class: "mono", placeholder: "optional, as JSON, e.g.\n{\"prompt\": \"a red apple\", \"steps\": 1}",
            oninput: (e) => { trained.example = e.target.value; } }, trained.example)),
          el("p", { class: "muted" }, "A rented machine serves once its server answers /health, lists a model on GET /v1/models ",
            "and — given an example — answers it on POST /v1/predict with outputs. One that answers what the contract does not ",
            "is given up and its image is not rented for again. Keep it small and quick: it is sent once to each rented machine."),
          el("p", { class: "muted" }, "Test asks the image's registry, with the login saved for it below: the digest is there, the login ",
            "can pull it, it offers linux/amd64 (what rented machines run) and its size. Nothing is downloaded."),
          registryLogins()),
    onnx && trained.inputs.length ? el("div", {},
      el("h3", {}, "What it takes in"),
      el("table", {}, el("tbody", {}, trained.inputs.map((i) => el("tr", {},
        el("td", { class: "mono" }, `${i.input}  ${i.type} [${i.shape.join(", ")}]`),
        el("td", {}, field("named", text(i.name, (v) => { i.name = v; }))),
        el("td", {}, field("arrives as", choice(i.as, ["tensor", "image", "features"], (v) => { i.as = v; }))),
        el("td", {}, i.as === "image" ? el("div", {},
            field("size", el("span", {}, text(String(i.width), (v) => { i.width = v; }, { size: 4 }), " × ", text(String(i.height), (v) => { i.height = v; }, { size: 4 }))),
            field("channels", choice(i.channels, ["rgb", "bgr", "gray"], (v) => { i.channels = v; })),
            field("layout", choice(i.layout, ["nchw", "nhwc"], (v) => { i.layout = v; })),
            field("divide by", text(i.scale, (v) => { i.scale = v; }, { size: 5 })),
            field("mean", text(i.mean, (v) => { i.mean = v; }, { placeholder: "0.485, 0.456, 0.406" })),
            field("std", text(i.std, (v) => { i.std = v; }, { placeholder: "0.229, 0.224, 0.225" })))
          : i.as === "features" ? field("names, in order", text(i.names, (v) => { i.names = v; }, { size: 40 }))
          : el("span", { class: "muted" }, "numbers as sent, one example")))))),
      el("h3", {}, "What it gives back"),
      el("table", {}, el("tbody", {}, trained.outputs.map((o) => el("tr", {},
        el("td", {}, el("input", { type: "checkbox", checked: o.keep, onchange: (e) => { o.keep = e.target.checked; } })),
        el("td", { class: "mono" }, `${o.output}  ${o.type} [${o.shape.join(", ")}]`),
        el("td", {}, field("named", text(o.name, (v) => { o.name = v; }))),
        el("td", {}, field("means", choice(o.as, ["tensor", "scores", "vector", "value"], (v) => { o.as = v; }))),
        el("td", {}, o.as === "scores" ? el("div", {},
            field("labels, one a line", el("textarea", { rows: 3, oninput: (e) => { o.labels = e.target.value; } }, o.labels)),
            field("softmax", el("input", { type: "checkbox", checked: o.softmax, onchange: (e) => { o.softmax = e.target.checked; } })),
            field("best", text(o.top_k, (v) => { o.top_k = v; }, { size: 4, placeholder: "all" })))
          : null))))),
      field("Requests run together, up to", text(String(trained.max_batch), (v) => { trained.max_batch = v; }, { type: "number", min: 1, max: 1024 }))) : null,
    trained.tag || trained.inputs.length ? el("div", {},
      field("Apps ask for it as", text(trained.name, (v) => {
        trained.name = v;
        // The profile's name follows the model's until the operator types one of their own.
        const named = document.getElementById("rent-profile-name");
        if (named && !trained.profileName) named.placeholder = profileNameFor(v) || "profile name";
      }, { class: "mono", placeholder: "my-classifier" })),
      onnx ? null : field("Memory it may use (GB)", text(trained.memory_gb, (v) => { trained.memory_gb = v; }, { type: "number", min: 0, step: "0.5" })),
      field("Needs a card", el("input", { type: "checkbox", checked: trained.card, onchange: (e) => { trained.card = e.target.checked; } })),
      el("div", {}, el("span", { class: "k" }, "Held by "),
        hosts.length ? hosts.map((h) => el("label", {}, el("input", { type: "checkbox", checked: trained.hosts.has(h.host_id),
          onchange: (e) => { e.target.checked ? trained.hosts.add(h.host_id) : trained.hosts.delete(h.host_id); } }), ` ${h.host_id} `))
          : el("span", { class: "muted" }, `no host of yours runs ${trained.kind} yet — add one under Hosts, with an agent`,
            renting.offered ? ", or rent machines for it below" : "")),
      rentedProfileRow(renting),
      trained.problems === null ? null : trained.problems.length
        ? el("div", { class: "panel" }, el("strong", {}, "Not yet: "), el("ul", {}, trained.problems.map((p) => el("li", {}, p))))
        : el("p", {}, pill(onnx ? "matches its file" : "passed", "ok"),
          onnx ? " — each machine also runs one made-up input through it before it serves." : ""),
      onnx ? null : imageFoundLine(trained.imageFound),
      trained.warnings.length ? el("div", {}, trained.warnings.map((w) => el("p", {}, pill("not checked", "warn"), ` ${w}`))) : null,
      el("div", {},
        el("button", { onclick: test, disabled: !!trained.busy }, trained.busy === "testing" ? "testing…" : "Test"), " ",
        el("button", { onclick: add, disabled: !!trained.busy }, trained.busy === "adding" ? "adding…" : "Add"))) : null,
    trained.addedSaid.length ? el("div", { role: "status" },
      trained.addedSaid.map((w) => el("p", {}, pill("added, not checked", "warn"), ` ${w}`))) : null,
    failedImagesPanel(status),
  );
}

screens.leases = async () => {
  const { leases } = await api.leases();
  const workers = el("input", { type: "number", value: "2", min: "1", style: "width:5rem" });
  const hours = el("input", { type: "number", value: "1", step: "0.5", style: "width:5rem" });
  const spend = el("input", { type: "number", value: "", step: "0.01", placeholder: "required", style: "width:7rem" });
  const allow = el("input", { type: "checkbox" });
  return [
    el("h1", {}, "Leases"),
    el("div", { class: "panel" }, el("h2", {}, "Open a lease"),
      el("p", { class: "muted" }, "A lease is the only thing that can spend. One that may rent must state its dollars."),
      el("div", { class: "row" },
        el("label", {}, "Workers ", workers),
        el("label", {}, "Max hours ", hours),
        el("label", {}, "Max spend ", spend),
        el("label", {}, "May rent ", allow),
        el("button", { class: "primary", onclick: async (e) => {
          const body = { workers: Number(workers.value), max_hours: Number(hours.value), allow_rent: allow.checked };
          if (spend.value !== "") body.max_spend = Number(spend.value);
          if (allow.checked) {
            const worst = el("div", {}, el("p", {}, `This authorises spending. Worst case: ${money(body.max_spend)} over ${body.max_hours}h.`));
            if (!(await confirmAction({ title: "Open a lease that can rent?", body: worst }))) return;
          }
          run(e.target, async () => {
            const opened = await api.openLease(body);
            leaseOpened.said = `${opened.lease_id} opened.${opened.stop_line ? ` ${opened.stop_line}` : ""}`;
          });
        } }, "Open lease")),
      leaseOpened.said ? el("p", { role: "status" }, leaseOpened.said) : null),
    ...leaseTables(leases),
  ];
};

// What the last lease opened here was told (D318): where it stops and why the margin held back
// is what it is. Kept in the view, not the page: the screen is drawn again after the open.
const leaseOpened = { said: null };

// Open leases first and always; the closed ones behind a filter (D86). A pool that has run for
// a day has dozens of closed leases, and the one that matters — the one spending money now —
// was at the bottom of an unfiltered list.
const leaseFilter = { show: "closed-recent", text: "" };

function leaseTables(leases) {
  const open = leases.filter((l) => l.state === "open");
  const closed = leases.filter((l) => l.state !== "open");

  const matches = (l) => {
    if (leaseFilter.text && !JSON.stringify(l).toLowerCase().includes(leaseFilter.text.toLowerCase())) return false;
    if (leaseFilter.show === "closed-none") return false;
    if (leaseFilter.show === "closed-spent") return (l.spent_enforced_on || 0) > 0;
    return true;
  };
  const showing = closed.filter(matches).slice(0, leaseFilter.show === "closed-all" ? 500 : 10);

  const search = el("input", {
    type: "search", placeholder: "filter by id or reason…", value: leaseFilter.text,
    style: "width:16rem", oninput: (e) => { leaseFilter.text = e.target.value; render(); },
  });
  const which = el("select", { onchange: (e) => { leaseFilter.show = e.target.value; render(); } },
    ...[["closed-recent", "the last 10"], ["closed-spent", "only those that spent"],
        ["closed-all", "all of them"], ["closed-none", "none"]].map(([v, label]) =>
      el("option", { value: v, ...(leaseFilter.show === v ? { selected: true } : {}) }, label)));

  return [
    el("h2", {}, `Open (${open.length})`),
    open.length ? leaseRows(open) : el("p", { class: "muted" }, "No open lease, so nothing can be rented."),
    el("h2", {}, `Closed (${closed.length})`),
    el("div", { class: "row" }, el("label", {}, "Show "), which, search,
      el("span", { class: "muted" }, `${showing.length} shown`)),
    showing.length ? leaseRows(showing) : el("p", { class: "muted" }, "Nothing matches."),
  ];
}

const leaseRows = (leases) => el("table", {},
  el("thead", {}, el("tr", {},
    el("th", {}, "Lease"), el("th", {}, "State"), el("th", { class: "num" }, "Workers"),
    el("th", { class: "num" }, "Spent (enforced)"), el("th", { class: "num" }, "Estimated"),
    el("th", { class: "num" }, "Cap"), el("th", { class: "num" }, "Left"), el("th", {}, ""))),
  el("tbody", {}, leases.map((lease) => el("tr", {},
    el("td", { class: "mono" }, lease.lease_id),
    el("td", {}, pill(lease.state, lease.state === "open" ? "ok" : ""), lease.closed_reason ? el("div", { class: "muted" }, lease.closed_reason) : null),
    el("td", { class: "num" }, lease.workers),
    el("td", { class: "num" }, money(lease.spent_enforced_on), lateCharges(lease)),
    el("td", { class: "num" }, money(lease.estimated_spend)),
    el("td", { class: "num" }, money(lease.max_spend)),
    el("td", { class: "num" }, money(lease.dollars_left)),
    el("td", {}, leaseActions(lease))))));

// What providers charged for a lease's machines after each was released, and those still asked
// for (D323): a lease's spent figure can move after it closed, and this says why.
const lateCharges = (lease) => {
  const said = [];
  if (lease.reported_after_release > 0) said.push(`${money(lease.reported_after_release)} reported after release`);
  if (lease.charges_awaited > 0) said.push(`${lease.charges_awaited} charge${lease.charges_awaited === 1 ? "" : "s"} still awaited`);
  return said.length ? el("div", { class: "muted", title: "providers' charges read after a machine was released (D323)" }, said.join(" · ")) : null;
};

// --- workloads (D115, docs/spec/workloads.md) ---

// The form, the last plan, a key just shown and which row is open, kept across redraws. The
// table refreshes itself every few seconds; the form and a key being copied are never redrawn
// under the operator.
const workloadDraft = {
  // One row per model, each with its own target (D118).
  name: "", rows: [{ model: "", latency: "30", parallel: "8", maxRun: "" }], placement: "auto", hours: "4", budget: "", kind: "roi",
  // The model profile its hosts are bought as (D211): null until the operator picks, "" for none
  // (rented.engine's builds); `profileUsed` is what is sent, the pick or, unpicked, the default.
  profile: null, profileUsed: "", profileFor: "",
  plan: null, planning: false, error: null, notice: null, shown: null, open: null,
  // Its serving plan (S19, D204): the plan every tab reads and writes, and the tab shown.
  serve: {}, serveTab: "builder", serveText: null, serveError: null, serveAdvanced: false, chatText: "",
  rowErrors: {}, timer: null, holder: null,
  // The form folds away once any workload is active, so the table stays in view; it opens on
  // request, and stays open while it holds a draft.
  formOpen: false, formHolder: null, hasLive: null,
};
const KIND_LABELS = { roi: "Cheapest by the numbers", on_demand: "On demand only", interruptible: "Interruptible only (bid or spot)" };
const KIND_HINTS = {
  roi: "on demand, a bid or a spot price — whichever is expected to cost less over its hours, interruptions counted",
  on_demand: "nothing can take it away; the listed price",
  interruptible: "cheapest; can be taken away, and a replacement is rented",
};
const WORKLOAD_STATES = { preparing: "warn", serving: "ok", ending: "", ended: "" };
const NAME_RULE = /^[a-z0-9][a-z0-9-]{0,39}$/;
const dollars = (n) => (n === null || n === undefined ? "—" : `$${Number(n).toFixed(2)}`);
const until = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—");

// One set of names everywhere — form, plan, table, CLI, spec (D118).
const PLACEMENT_LABELS = { auto: "Whichever costs less", together: "Together — every host holds every model",
  apart: "Apart — each model on hosts of its own" };
const PLACEMENT_HINTS = {
  auto: "priced both ways when you plan; the cheaper is kept (within 1% they count as equal: together)",
  together: "each host keeps a fixed share of its answers for each model",
  apart: "each model scales on hosts that hold only it",
};

// One model's target as the API takes it: its latency only where one is typed — a model that only makes
// clips has none (D394), and the pool refuses any other without it — and its longest run likewise (D314).
const workloadTarget = (r) => ({ model: r.model,
  ...(r.latency.trim() !== "" ? { latency_s: Number(r.latency) } : {}), parallel: Number(r.parallel),
  ...((r.maxRun || "").trim() !== "" ? { max_run_s: Number(r.maxRun) } : {}) });

function workloadBody() {
  const d = workloadDraft;
  const body = { name: d.name.trim(), hours: Number(d.hours), kind: d.kind };
  if (d.rows.length === 1) {
    Object.assign(body, workloadTarget(d.rows[0]));
  } else {
    body.models = d.rows.map(workloadTarget);
    body.placement = d.placement;
  }
  if (d.budget.trim() !== "") body.max_spend = Number(d.budget.replace(/^\$/, ""));
  if (d.profileUsed) body.profile = d.profileUsed;
  const serve = tidyServe(d.serve);
  if (Object.keys(serve).length) body.serve = serve;
  return body;
}

// A model rented.engine's machines can run: a catalog build for that engine, or one for any engine.
function byRentedEngine(status, model) {
  const builds = (status.catalog || {})[model];
  if (!builds || !builds.length) return true;
  const engine = (status.engine || {}).rented;
  return builds.some((b) => b.engine == null || b.engine === engine);
}

// Whether every build of the model makes clips and nothing else (D394): no answer's latency says
// anything of it.
function onlyClips(status, model) {
  const builds = (status.catalog || {})[model] || [];
  return builds.length > 0 && builds.every((b) => (b.kinds || []).includes("video") && b.kinds.every((k) => k === "video" || k === "predict"));
}

// The model profiles a workload may name (D211): each one the pool defines whose engine a rented
// machine can run, with the models it holds.
function workloadProfiles(status) {
  const engine = status.engine || {};
  const runs = engine.rentable && engine.rentable.length ? engine.rentable : null;
  return (engine.profiles || []).filter((p) => !runs || runs.includes(p.engine))
    .map((p) => ({ name: p.name, engine: p.engine, models: (p.models || []).map((m) => m.model) }));
}

// A model a workload can rent hosts for: rented.engine runs it, or a profile holds it.
function rentable(status, model) {
  return byRentedEngine(status, model) || workloadProfiles(status).some((p) => p.models.includes(model));
}

// The profile choice for the models in the form: the profiles holding every one of them, whether
// rented.engine runs them all (no profile), and the one sent — the operator's pick while it still
// holds them, else a profile where rented.engine cannot run them, else none.
function workloadProfileChoice(status) {
  const d = workloadDraft;
  const chosen = d.rows.map((r) => r.model).filter(Boolean);
  const holding = workloadProfiles(status).filter((p) => chosen.length && chosen.every((m) => p.models.includes(m)));
  const noneRuns = chosen.filter((m) => !byRentedEngine(status, m));
  // A pick is for the models it was made for: picking or changing a model makes the choice again.
  if (d.profile !== null && (d.profileFor !== chosen.join("\n") || (d.profile && !holding.some((p) => p.name === d.profile)))) {
    d.profile = null;
  }
  d.profileUsed = d.profile !== null ? d.profile : (noneRuns.length && holding.length ? holding[0].name : "");
  return { holding, noneRuns };
}

function workloadForm(status) {
  const d = workloadDraft;
  const onlyForWorkloads = status.workload_models || [];
  const models = [...new Set([...onlyForWorkloads, ...(status.model_set || [])])];
  // A model added beside the others is one a workload of them all can rent: rented.engine runs every
  // one, or a profile holds them all (D211) — else any rentable one, else any.
  const fits = (m) => {
    const all = [...d.rows.map((r) => r.model).filter(Boolean), m];
    return all.every((x) => byRentedEngine(status, x)) || workloadProfiles(status).some((p) => all.every((x) => p.models.includes(x)));
  };
  const firstFree = () => models.find((m) => fits(m) && !d.rows.some((r) => r.model === m))
    || models.find((m) => rentable(status, m) && !d.rows.some((r) => r.model === m))
    || models.find((m) => !d.rows.some((r) => r.model === m)) || models[0];
  for (const row of d.rows) {
    if (row.model || !models.length) continue;
    row.model = firstFree();
    if (onlyClips(status, row.model)) row.latency = "";
  }
  workloadProfileChoice(status);
  const label = (m) => `${m}${onlyForWorkloads.includes(m) ? " (workloads only)" : ""}${rentable(status, m) ? "" : " (no build for rented hosts)"}`;
  let planButton, planHolder, errorHolder, nameCheck, dupNote, profileSelect, profileHint;
  const rowSelects = [];
  const mostModels = Math.min(status.workload_max_models || 4, models.length);
  const nameOk = () => NAME_RULE.test(d.name.trim()) && !d.name.trim().startsWith("rented-");
  const twice = () => new Set(d.rows.map((r) => r.model)).size !== d.rows.length;
  const chosen = () => d.rows.map((r) => r.model);
  const sync = (focusPlan) => {
    // A model another row holds cannot be picked again: duplicates are prevented, not reported.
    rowSelects.forEach((select, i) => {
      for (const option of select.options) option.disabled = d.rows.some((r, j) => j !== i && r.model === option.value);
      select.setAttribute("aria-invalid", d.rows.some((r, j) => j !== i && r.model === d.rows[i].model) ? "true" : "false");
    });
    dupNote.textContent = twice() ? "Each model once: pick another for the repeated row." : "";
    // The profiles offered follow the models picked: those holding every one, and none.
    const { holding, noneRuns } = workloadProfileChoice(status);
    const engine = (status.engine || {}).rented || "the default engine";
    const noneText = `None: ${engine}'s builds` + (noneRuns.length ? ` (cannot run ${noneRuns.join(", ")})` : "");
    refill(profileSelect, el("option", { value: "" }, noneText),
      ...holding.map((p) => el("option", { value: p.name }, `${p.name} — runs ${p.engine}`)));
    profileSelect.value = d.profileUsed;
    const used = holding.find((p) => p.name === d.profileUsed);
    profileHint.textContent = used ? `its hosts are bought as ${used.name}: its builds, on ${used.engine}`
      : noneRuns.length ? (holding.length ? `${engine} cannot run ${noneRuns.join(", ")}: pick a profile that holds it`
        : `${engine} cannot run ${noneRuns.join(", ")}, and no profile holds ${chosen().length > 1
          ? `${chosen().join(" and ")} together` : "it"}`)
        : `the catalog's first build of each model for ${engine}`;
    planButton.disabled = d.planning || !nameOk() || twice() || Boolean(d.serveError);
    planButton.textContent = d.planning ? "Working it out…" : "Plan";
    planButton.title = !nameOk() ? "Name it first" : twice() ? "Each model once" : d.serveError ? "Fix the serving plan's JSON first" : "";
    nameCheck.textContent = d.name && !nameOk() ? "lower-case letters, digits and -, not starting with rented-" : "";
    refill(planHolder, ...(d.plan ? [workloadPlanView(d.plan)] : []));
    errorHolder.textContent = d.error || "";
    if (focusPlan && d.plan) planHolder.querySelector("[tabindex]")?.focus();
  };
  const changed = () => { d.plan = null; d.error = null; d.notice = null; sync(); };
  let hintId = 0;
  const wrap = (label, control, hint) => {
    const id = `wl-hint-${++hintId}`;
    if (hint) control.setAttribute("aria-describedby", id);
    return el("label", { class: "field" }, el("span", {}, label), control, hint ? el("small", { class: "muted", id }, hint) : null);
  };
  const input = (key, attrs) => el("input", { ...attrs, value: d[key], oninput: (e) => { d[key] = e.target.value; changed(); } });
  const select = (key, options) => el("select", { onchange: (e) => { d[key] = e.target.value; changed(); } },
    ...options.map(([v, text]) => el("option", { value: v, ...(v === d[key] ? { selected: true } : {}) }, text)));
  // A row's own fields: bound to that row, not to the draft's top level. Their hints are said
  // once, under the rows, and every row's fields point at them.
  const rowHints = "wl-row-hints";
  const rowField = (text, control) => {
    control.setAttribute("aria-describedby", rowHints);
    return el("label", { class: "field" }, el("span", {}, text), control);
  };
  const rowInput = (row, key, attrs) => el("input", { ...attrs, value: row[key], oninput: (e) => { row[key] = e.target.value; changed(); } });
  const rowSelect = (row) => {
    const select = el("select", { onchange: (e) => {
      const was = onlyClips(status, row.model);
      row.model = e.target.value;
      changed();
      if (onlyClips(status, row.model) !== was) {
        row.latency = was ? "30" : "";
        d.focusRow = d.rows.indexOf(row);
        drawWorkloadForm();
      }
    } },
      ...models.map((m) => el("option", { value: m, ...(m === row.model ? { selected: true } : {}) }, label(m))));
    rowSelects.push(select);
    return select;
  };
  const several = d.rows.length > 1;
  const modelRows = d.rows.map((row, i) => el("div", { class: "model-row", role: "group",
    "aria-label": several ? `Model ${i + 1} of ${d.rows.length}` : "Model" },
    rowField("Model", rowSelect(row)),
    rowField("Answer latency (p95, s)", rowInput(row, "latency", { type: "number", min: "0.1", step: "any",
      ...(onlyClips(status, row.model) ? { placeholder: "none: it makes clips" } : {}) })),
    rowField("Answers at once", rowInput(row, "parallel", { type: "number", min: "1", step: "1" })),
    rowField("Longest run (s)", rowInput(row, "maxRun", { type: "number", min: "0", step: "any", placeholder: "no limit" })),
    several ? el("button", { class: "small", "aria-label": `Remove model ${i + 1}`,
      onclick: () => { d.rows.splice(i, 1); d.plan = null; d.focusRow = Math.min(i, d.rows.length - 1); drawWorkloadForm(); } },
    "Remove") : null));
  const full = d.rows.length >= mostModels;
  const addModel = el("button", { class: "small", disabled: full,
    onclick: () => { d.rows.push({ model: "", latency: "30", parallel: "4", maxRun: "" }); d.plan = null; d.focusRow = d.rows.length - 1; drawWorkloadForm(); } },
  "Add model");
  const placementHint = el("small", { class: "muted" }, PLACEMENT_HINTS[d.placement]);
  const placementSelect = select("placement", Object.entries(PLACEMENT_LABELS));
  placementSelect.addEventListener("change", () => { placementHint.textContent = PLACEMENT_HINTS[d.placement]; });
  profileHint = el("small", { class: "muted", id: "wl-profile-hint" });
  profileSelect = el("select", { "aria-describedby": "wl-profile-hint",
    onchange: (e) => { d.profile = e.target.value; d.profileFor = chosen().join("\n"); changed(); } });
  const kindHint = el("small", { class: "muted" }, KIND_HINTS[d.kind]);
  const kindSelect = select("kind", Object.entries(KIND_LABELS));
  kindSelect.addEventListener("change", () => { kindHint.textContent = KIND_HINTS[d.kind]; });
  nameCheck = el("small", { class: "error", role: "status" });
  dupNote = el("small", { class: "error", role: "status" });
  planButton = el("button", { onclick: () => planWorkload(sync) }, "Plan");
  planHolder = el("div");
  errorHolder = el("span", { class: "error", role: "status" });
  const panel = el("div", { class: "panel" },
    el("h2", {}, "New workload"),
    el("p", { class: "muted" },
      "One or more models, each at its own latency and answers at once, for a time. It gets its own hosts, its own lease and its own key; nothing is rented until you create it."),
    el("div", { class: "form-grid" },
      el("div", { class: "field" }, wrap("Name", input("name", { type: "text", maxlength: "40", placeholder: "e.g. research-run",
        autocomplete: "off", pattern: "[a-z0-9][a-z0-9-]{0,39}" }), "lower-case letters, digits and -"), nameCheck)),
    el("div", { class: "model-rows", role: "group", "aria-label": "Models" }, ...modelRows,
      el("small", { class: "muted", id: rowHints },
        "Latency: the whole answer at p95, as the app receives it; left empty for a model that only makes clips. Answers at once: the most answers of this model at the same time, across its hosts. Longest run: past it the pool stops the model and the app is answered 504 run_limit_exceeded; empty, no limit. A workloads-only model is never fetched by the shared hosts."),
      el("div", { class: "row" }, addModel,
        full ? el("small", { class: "muted" }, models.length <= d.rows.length ? "every model is already in it"
          : `at most ${mostModels} models in one workload`) : null, dupNote)),
    el("div", { class: "form-grid" },
      several ? el("label", { class: "field" }, el("span", {}, "Placement"), placementSelect, placementHint) : null,
      wrap("Hours", input("hours", { type: "number", min: "0.5", step: "0.5" }), "then its hosts are released"),
      wrap("Budget ($)", input("budget", { type: "number", min: "0.01", step: "0.01", placeholder: "propose one for me" }),
        "its dollar cap; left empty, the plan proposes one"),
      el("label", { class: "field" }, el("span", {}, "Machines"), kindSelect, kindHint),
      // Only where the pool defines a profile: elsewhere every workload takes rented.engine's builds.
      workloadProfiles(status).length ? el("label", { class: "field" }, el("span", {}, "Profile"), profileSelect, profileHint) : null),
    servingPanel(changed, status),
    el("div", { class: "row" }, planButton, errorHolder),
    d.notice ? el("p", { class: "warn-text", role: "status" }, d.notice) : null,
    planHolder);
  sync();
  if (d.focusRow != null) {
    const at = d.focusRow;
    d.focusRow = null;
    setTimeout(() => rowSelects[at]?.focus(), 0);
  }
  return panel;
}

async function planWorkload(sync) {
  const d = workloadDraft;
  d.planning = true; d.error = null; sync();
  try {
    d.plan = (await api.planWorkload(workloadBody())).plan;
  } catch (error) {
    d.plan = null; d.error = error.message;
  } finally {
    d.planning = false; sync(true);
  }
}

function workloadPlanView(plan) {
  if (plan.hosts_at_start === undefined) {
    const counts = Object.entries(plan.rejected_by_reason || {}).slice(0, 4).map(([why, n]) => `${n} ${why}`);
    return el("div", { class: "plan refused", tabindex: "-1" }, el("strong", {}, "Cannot start: "), plan.refused,
      counts.length ? el("p", {}, "Machines turned away: ", counts.join(", "), ". See ",
        el("a", { href: "#rented/finding" }, "Rented capacity → Finding machines"), ".") : null,
      servingReadback(plan.serving));
  }
  const first = plan.first_host;
  const hosts = plan.hosts_at_start;
  const volumes = (plan.groups || []).map((g) => g.model_volume).filter(Boolean);
  const perHour = plan.hourly_total ?? hosts * first.hourly;
  const bid = first.kind !== "on_demand";
  const createButton = el("button", { class: "primary", disabled: Boolean(plan.refused),
    onclick: (e) => createWorkload(e.target) }, `Create — up to ${dollars(plan.max_spend)}`);
  const several = (plan.models || []).length > 1;
  const measured = plan.workers_measured ? pill("measured on this card", "ok")
    : el("span", { class: "muted" }, "— latency not measured on this card yet: sized from its rated capacity");
  const placementNames = { together: "Together — every host holds every model", apart: "Apart — each model on hosts of its own" };
  const hostsWord = (n) => `${n} host${n === 1 ? "" : "s"}`;
  // Why the kept placement was kept, in one line: asked for, cheaper, equal, or the only one the
  // pool's caps allow.
  const priced = plan.placements || {};
  const other = Object.entries(priced).find(([name]) => name !== plan.placement);
  const kept = priced[plan.placement] || {};
  let keptWhy = "as chosen";
  if (other) {
    const [otherName, o] = other;
    if (o.refused) keptWhy = `${otherName} is not possible here`;
    else if (kept.expected <= o.expected) keptWhy = `${dollars(o.expected - kept.expected)} less than ${otherName}`;
    else keptWhy = `within 1% of ${otherName}: equal, so together is kept`;
  }
  const splitLine = (g) => {
    const kind = `${g.first_host.kind !== "on_demand" ? "a bid" : "on demand"}, ${g.first_host.hardware}, ${rate(g.first_host.hourly)}`;
    if (!Object.keys(g.caps || {}).length) {
      return `${g.models[0]} — ${hostsWord(g.hosts_at_start)} × ${g.workers_per_host} answers at once (${g.hosts_at_start * g.workers_per_host} in all) · ${kind}`;
    }
    const each = g.models.map((m) => `${g.caps[m]} ${m}`).join(" and ");
    const all = g.models.map((m) => `${g.caps[m] * g.hosts_at_start} ${m}`).join(", ");
    return `${g.models.join(" + ")} — ${hostsWord(g.hosts_at_start)}, each takes at most ${each} answer${g.workers_per_host === 1 ? "" : "s"} at once (${all} in all) · ${kind}`;
  };
  // Several models (D118): both placements as priced, which was kept and why, and each group's split.
  const placementRows = several ? [
    el("div", { class: "k" }, "placement"),
    el("div", {}, el("strong", {}, placementNames[plan.placement] || plan.placement), ` — kept: ${keptWhy}`,
      ...Object.entries(priced).map(([name, o]) => el("div", { class: "muted" },
        `${name}: ${o.refused ? `not possible — ${o.refused}` : `${hostsWord(o.hosts)}, ${dollars(o.expected)} expected over ${plan.hours} h`}`
        + (name === plan.placement ? " (kept)" : "")))),
    el("div", { class: "k" }, "starts on"),
    el("div", {}, ...plan.groups.map((g) => el("div", {}, splitLine(g))), measured,
      plan.groups.some((g) => Object.keys(g.caps || {}).length)
        ? el("div", { class: "muted" }, "Fixed shares: a request past its model's share on a host waits, even while another model's share there is idle.")
        : null),
  ] : [
    el("div", { class: "k" }, "starts on"),
    el("div", {}, `${hosts} host${hosts === 1 ? "" : "s"}, ${plan.workers_per_host} answers at once each `, measured),
    el("div", { class: "k" }, "first host"),
    el("div", {}, `${bid ? "a bid" : "on demand"}: ${first.hardware}, ${rate(first.hourly)}`,
      bid ? el("span", { class: "muted" }, " — a bid can be taken away; the pool rents a replacement") : null),
  ];
  // Each model's longest run, where any has one (D314): past it the pool stops the model.
  const runRows = (plan.models || []).some((m) => m.max_run_s != null) ? [
    el("div", { class: "k" }, "longest run"),
    el("div", {}, (plan.models || []).map((m) => (several ? `${m.model}: ` : "")
      + (m.max_run_s != null ? `${m.max_run_s} s` : "no limit")).join("; "),
      el("span", { class: "muted" }, " — past it the run is stopped and answered 504 run_limit_exceeded")),
  ] : [];
  const borrowing = Object.entries(plan.borrow_by_model || {});
  const listed = (names) => `${names.join(", ")} ${names.length === 1 ? "is" : "are"}`;
  const whileStarting = several && borrowing.some(([, yes]) => yes) && borrowing.some(([, yes]) => !yes)
    ? ` — meanwhile ${listed(borrowing.filter(([, yes]) => yes).map(([m]) => m))} served on shared hosts; ${listed(borrowing.filter(([, yes]) => !yes).map(([m]) => m))} refused until ${plan.placement === "together" ? "the workload's first host is" : "its own hosts are"} ready`
    : plan.borrow_while_starting
      ? ` — meanwhile its requests are served on shared hosts that hold ${several ? "these models" : "this model"}`
      : ` — until then its requests are refused: no shared host serves ${several ? "these models" : "this model"}`;
  return el("div", { class: "plan" + (plan.refused ? " refused" : ""), tabindex: "-1" },
    el("div", { class: "kv" },
      ...placementRows,
      ...runRows,
      el("div", { class: "k" }, "cost per hour"),
      el("div", {}, !several && Math.abs(hosts * first.hourly - perHour) < 0.005
        ? `${hosts} host${hosts === 1 ? "" : "s"} × ${rate(first.hourly)} = ${rate(perHour)}` : rate(perHour)),
      // Where the provider keeps models between hosts (D139): said before anything is spent.
      ...(volumes.length ? [el("div", { class: "k" }, "model volume"),
        el("div", {}, ...volumes.map((v) => el("div", {},
          `${v.size_gb} GB at ${v.connection}, in the first host's data center — ${money(v.hourly)}/h, `
          + `${dollars(v.over_hours)} over ${plan.hours} h, in the budget; deleted when the workload ends`)))] : []),
      el("div", { class: "k" }, "budget"),
      el("div", {}, el("strong", {}, dollars(plan.max_spend)),
        plan.budget_derived ? ` — ${rate(perHour)} × ${plan.hours} h, plus 25%`
          // Twice what a download costs (D394): each machine's own, and one more should it be lost.
          + (plan.spare_download ? `, and ${dollars(2 * plan.spare_download)} to download its models, half of it `
            + "to spare should a machine be lost" : "") : " — as typed"),
      plan.pool_burn_cap ? el("div", { class: "k" }, "pool burn") : null,
      plan.pool_burn_cap ? el("div", {}, `${rate(plan.pool_burn_after)} of the ${rate(plan.pool_burn_cap)} cap after this (now ${rate(plan.pool_burn_now)})`) : null,
      el("div", { class: "k" }, "serving in about"),
      el("div", {}, `${Math.round(plan.minutes_to_serve)} minutes`, el("span", { class: "muted" }, whileStarting)),
      el("div", { class: "k" }, "at the end"),
      el("div", {}, "When the hours or the budget run out, its hosts are released and its key gets 503 workload_ended.")),
    el("details", {}, el("summary", {}, "How this was worked out"),
      el("ul", {}, ...(plan.reasons || []).map((line) => el("li", {}, line)),
        ...(plan.sizing || []).map((line) => el("li", {}, line)),
        ...(first.reasons || []).map((line) => el("li", {}, line)))),
    servingReadback(plan.serving),
    plan.refused ? el("p", { class: "error" }, el("strong", {}, "Cannot start: "), plan.refused) : null,
    el("div", { class: "row" }, createButton));
}

// --- The serving plan builder (S19 stage 7, D204; workloads.md §14) ---
// Four toggles in the form's own words, Advanced, a JSON tab that edits both ways, and code
// filled from a template with the plan as it stands — never written by a model. The plan itself
// (`workloadDraft.serve`) is what every tab reads and writes; the plan check says what it means.
// The builder changes only what its toggles name: a plan written as JSON keeps its order, its
// other sources and its rules.

const COVER_MACHINES = [
  ["shared", "free machines of the shared workload"],
  ["local", "the operator's local machines"],
  ["fixed", "the operator's fixed machines elsewhere"],
];
// The rule the "at certain hours" toggle writes, found again by its name.
const HOURS_RULE = "at certain hours";
const SOURCE_WORDS = ["local", "fixed", "shared", "rented", "hosted"];

const sourceType = (s) => (typeof s === "string" ? s : Object.keys(s || {}).find((k) => k !== "name"));
const sourceSettings = (s) => (typeof s === "string" ? {} : (s[sourceType(s)] || {}));
const asList = (value) => (Array.isArray(value) ? value : []);

// The plan with empty roles, defaults and rules left out: what is sent and shown.
function tidyServe(serve) {
  const out = {};
  for (const [key, value] of Object.entries(serve || {})) {
    if (Array.isArray(value) && !value.length) continue;
    if (value && typeof value === "object" && !Array.isArray(value) && !Object.keys(value).length) continue;
    if (value === "" || value === null || value === undefined) continue;
    out[key] = value;
  }
  // during and max_min say when until_ready is used: without it they are refused.
  if (!out.until_ready) { delete out.during; delete out.max_min; }
  return out;
}

function servePart(role, type) {
  return asList(workloadDraft.serve[role]).find((s) => sourceType(s) === type);
}

// Add or take away the one source of a type the builder manages, leaving the rest as written:
// a machine goes before the role's first hosted API (the order requests try them in), anything
// else at the end.
function setServePart(role, type, value) {
  const serve = workloadDraft.serve;
  const list = [...asList(serve[role])];
  const at = list.findIndex((s) => sourceType(s) === type);
  if (!value) {
    if (at >= 0) list.splice(at, 1);
  } else if (at >= 0) {
    list[at] = value;
  } else {
    const hosted = list.findIndex((s) => sourceType(s) === "hosted");
    const machine = ["shared", "local", "fixed"].includes(type);
    list.splice(machine && hosted >= 0 ? hosted : list.length, 0, value);
  }
  serve[role] = list;
  pruneDangling(serve);
}

// A role's word for a source another role defined by name is dropped with that source; so is the
// hours rule once no hosted source is left for it to keep requests off.
function pruneDangling(serve) {
  const defined = new Set([...asList(serve.until_ready), ...asList(serve.when_full)]
    .filter((s) => s && typeof s === "object" && s.name).map((s) => s.name));
  for (const role of ["until_ready", "when_full"]) {
    if (Array.isArray(serve[role])) {
      serve[role] = serve[role].filter((s) => typeof s !== "string" || SOURCE_WORDS.includes(s) || defined.has(s));
    }
  }
  if (hoursRule() && !hostedNames(serve).length) setHoursRule(null);
}

function hostedNames(serve) {
  return [...asList(serve.until_ready), ...asList(serve.when_full)]
    .filter((s) => sourceType(s) === "hosted").map((s) => (typeof s === "object" && s.name) || "hosted");
}

function hoursRule() {
  return asList(workloadDraft.serve.rules).find((r) => r && r.name === HOURS_RULE
    && r.when && typeof r.when.between === "string" && r.when.between.includes("-"));
}

function setHoursRule(rule) {
  const rules = asList(workloadDraft.serve.rules).filter((r) => !(r && r.name === HOURS_RULE));
  if (rule) rules.push(rule);
  workloadDraft.serve.rules = rules;
}

// A budget's one limit set or cleared; its other limits are kept as written.
function setBudget(settings, key, value) {
  const budget = { ...(settings.budget || {}) };
  if (value === null) delete budget[key]; else budget[key] = value;
  settings.budget = budget;
}

// A number field bound to one setting of a source; empty leaves it out.
function numberSetting(label, value, onValue, attrs = {}) {
  const input = el("input", { type: "number", step: "any", min: "0.01", value: value ?? "", ...attrs,
    oninput: (e) => onValue(e.target.value === "" ? null : Number(e.target.value)) });
  return el("label", { class: "field" }, el("span", {}, label), input);
}

// Redrawn whole, the form keeps the control that had the focus.
function redrawKeepingFocus() {
  const id = document.activeElement && document.activeElement.id;
  drawWorkloadForm();
  if (id) document.getElementById(id)?.focus();
}

function servingBuilder(changed) {
  const d = workloadDraft;
  const serve = d.serve;
  const redraw = () => { changed(); redrawKeepingFocus(); };
  const toggle = (key, label, on, onChange, ...body) => el("fieldset", { class: "toggle" },
    el("legend", {}, el("label", {}, el("input", { type: "checkbox", id: `sp-${key}`, ...(on ? { checked: true } : {}),
      onchange: (e) => { onChange(e.target.checked); redraw(); } }), ` ${label}`)),
    on ? el("div", { class: "form-grid" }, ...body) : null);
  const check = (key, words, on, onChange) => el("label", { class: "field check" },
    el("input", { type: "checkbox", id: `sp-${key}`, ...(on ? { checked: true } : {}),
      onchange: (e) => { onChange(e.target.checked); redraw(); } }),
    el("span", {}, ` ${words}`));

  // 1. Cover start-up and replacements with…
  const coverHosted = servePart("until_ready", "hosted");
  const cover = toggle("cover", "Cover start-up and replacements with…", asList(serve.until_ready).length > 0,
    (on) => { serve.until_ready = on ? ["shared"] : []; pruneDangling(serve); },
    ...COVER_MACHINES.map(([type, words]) => check(`cover-${type}`, words, Boolean(servePart("until_ready", type)),
      (on) => setServePart("until_ready", type, on ? type : null))),
    check("cover-hosted", "hosted APIs, within a budget", Boolean(coverHosted),
      (on) => setServePart("until_ready", "hosted", on ? { name: "hosted-cover", hosted: { budget: { per_day: 10 } } } : null)),
    coverHosted ? numberSetting("Hosted, $ a day", sourceSettings(coverHosted).budget?.per_day,
      (v) => { setBudget(sourceSettings(coverHosted), "per_day", v); changed(); }) : null);

  // 2. When full, also use…
  const fullHosted = servePart("when_full", "hosted");
  const fullRented = servePart("when_full", "rented");
  const full = toggle("full", "When every worker is busy, also use…", asList(serve.when_full).length > 0,
    (on) => { serve.when_full = on ? [{ name: "hosted-burst", hosted: { after_s: 5, budget: { per_day: 20 } } }] : [];
      pruneDangling(serve); },
    check("full-hosted", "hosted APIs", Boolean(fullHosted),
      (on) => setServePart("when_full", "hosted", on ? { name: "hosted-burst", hosted: { after_s: 5, budget: { per_day: 20 } } } : null)),
    fullHosted ? numberSetting("…after waiting (s)", sourceSettings(fullHosted).after_s,
      (v) => { if (v === null) delete sourceSettings(fullHosted).after_s; else sourceSettings(fullHosted).after_s = v; changed(); },
      { min: "0" }) : null,
    fullHosted ? numberSetting("Hosted, $ a day", sourceSettings(fullHosted).budget?.per_day,
      (v) => { setBudget(sourceSettings(fullHosted), "per_day", v); changed(); }) : null,
    check("full-rented", "more rented machines", Boolean(fullRented),
      (on) => setServePart("when_full", "rented", on ? { rented: { after_min: 10, max_hosts: 2, budget: { per_day: 40 } } } : null)),
    fullRented ? numberSetting("…after it has been full (min)", sourceSettings(fullRented).after_min,
      (v) => { if (v === null) delete sourceSettings(fullRented).after_min; else sourceSettings(fullRented).after_min = v; changed(); },
      { min: "0" }) : null,
    fullRented ? numberSetting("At most, more hosts", sourceSettings(fullRented).max_hosts,
      (v) => { if (v === null) delete sourceSettings(fullRented).max_hosts; else sourceSettings(fullRented).max_hosts = Math.max(1, Math.round(v)); changed(); },
      { step: "1", min: "1" }) : null,
    fullRented ? numberSetting("Rented, $ a day", sourceSettings(fullRented).budget?.per_day,
      (v) => { setBudget(sourceSettings(fullRented), "per_day", v); changed(); }) : null);

  // 3. Keep some requests off hosted APIs…
  const keepOff = (serve.defaults || {}).keep_on === "no_hosted";
  const keep = toggle("keep", "Keep requests that say nothing off hosted APIs", keepOff,
    (on) => {
      const rest = { ...(serve.defaults || {}) };
      if (on) rest.keep_on = "no_hosted"; else delete rest.keep_on;
      serve.defaults = rest;
    },
    el("p", { class: "muted" }, "A request may still send X-GPM-Keep-On: any (or keep_on=\"any\" in the SDK) to use them."));

  // 4. At certain hours… — only where there is a hosted source to keep requests off.
  const hours = hoursRule();
  const hosted = hostedNames(serve);
  const setBetween = (i, value) => {
    const rule = hoursRule();
    const parts = rule.when.between.split("-");
    parts[i] = value;
    rule.when.between = parts.join("-"); changed();
  };
  const between = hours ? hours.when.between.split("-") : [];
  const hoursBody = hours ? [
    el("label", { class: "field" }, el("span", {}, "From"),
      el("input", { type: "time", id: "sp-hours-from", value: between[0], oninput: (e) => setBetween(0, e.target.value) })),
    el("label", { class: "field" }, el("span", {}, "Until"),
      el("input", { type: "time", id: "sp-hours-until", value: between[1], oninput: (e) => setBetween(1, e.target.value) })),
    el("label", { class: "field" }, el("span", {}, "Time zone"),
      el("input", { type: "text", id: "sp-hours-tz", value: serve.tz || "UTC", placeholder: "America/New_York",
        oninput: (e) => { serve.tz = e.target.value.trim() || undefined; changed(); } })),
  ] : [];
  const atHours = toggle("hours", "At certain hours, keep off hosted APIs", Boolean(hours),
    (on) => setHoursRule(on ? { name: HOURS_RULE, when: { between: "22:00-06:00" }, then: { never_use: ["hosted"] } } : null),
    ...hoursBody);
  if (!hours && !hosted.length) {
    atHours.querySelector("input").disabled = true;
    atHours.append(el("small", { class: "muted" }, "Add hosted APIs above first: this keeps requests off them."));
  }

  // Advanced: how long a stop-gap may last, covering scale-ups, and every other rule (as JSON).
  const during = asList(serve.during).length ? asList(serve.during) : ["start", "replacement"];
  const otherRules = asList(serve.rules).filter((r) => !(r && r.name === HOURS_RULE));
  const advanced = el("details", { class: "advanced", ...(d.serveAdvanced ? { open: true } : {}),
    ontoggle: (e) => { d.serveAdvanced = e.target.open; } },
    el("summary", {}, "Advanced"),
    el("div", { class: "form-grid" },
      numberSetting("Stop-gap at most (min)", serve.max_min ?? "", (v) => {
        if (v === null) delete serve.max_min; else serve.max_min = v; changed(); }, { min: "1", placeholder: "60" }),
      check("scale-up", "cover a scale-up too, while its machine is prepared", during.includes("scale_up"), (on) => {
        const kept = during.filter((m) => m !== "scale_up");
        serve.during = on ? [...kept, "scale_up"] : kept;
        if (serve.during.join() === "start,replacement") delete serve.during;
      })),
    el("p", { class: "muted" }, otherRules.length
      ? `${otherRules.length} more rule${otherRules.length === 1 ? "" : "s"}: ${otherRules.map((r) => (r && r.name) || "unnamed").join(", ")} — edit them in the JSON tab.`
      : "Rules on spending, evictions and a request's options, and a switch of where it runs, are written in the JSON tab."));

  return el("div", { class: "builder" },
    d.serveError ? el("p", { class: "warn-text", role: "status" },
      "The JSON tab holds text that is not a plan yet; the builder shows the last plan that was.") : null,
    cover, full, keep, atHours, advanced);
}

const JSON_NOTE = "Edits here are the builder's too; the plan check says what the plan means.";

function servingJson(changed) {
  const d = workloadDraft;
  if (d.serveText === null) d.serveText = JSON.stringify(tidyServe(d.serve), null, 2);
  const note = el("small", { class: d.serveError ? "error" : "muted", role: "status", id: "sp-json-note" },
    d.serveError || JSON_NOTE);
  const area = el("textarea", { class: "mono", rows: "16", spellcheck: "false", id: "sp-json",
    "aria-label": "The serving plan, as JSON", "aria-describedby": "sp-json-note",
    oninput: (e) => {
      d.serveText = e.target.value;
      try {
        const parsed = e.target.value.trim() ? JSON.parse(e.target.value) : {};
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("a serving plan is a JSON object");
        d.serve = parsed; d.serveError = null;
      } catch (error) {
        d.serveError = `Not a plan yet: ${error.message}`;
      }
      note.className = d.serveError ? "error" : "muted";
      note.textContent = d.serveError || JSON_NOTE;
      changed(true);
    } });
  area.value = d.serveText;
  return el("div", {}, area, note);
}

// A JSON value written as Python.
function asPython(value, indent = 0) {
  const pad = " ".repeat(indent);
  if (value === null || value === undefined) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "number") return String(value);
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    return `[\n${value.map((v) => `${pad}    ${asPython(v, indent + 4)}`).join(",\n")},\n${pad}]`;
  }
  const keys = Object.keys(value);
  if (!keys.length) return "{}";
  return `{\n${keys.map((k) => `${pad}    ${JSON.stringify(k)}: ${asPython(value[k], indent + 4)}`).join(",\n")},\n${pad}}`;
}

// What only the operator may send (§14.2): a program's key is refused it.
function operatorOnly(serve) {
  const said = [];
  if (serve.reserve) said.push("reserve");
  if (serve.steady === "local" || serve.steady === "fixed") said.push(`steady ${serve.steady}`);
  for (const role of ["until_ready", "when_full"]) {
    for (const s of asList(serve[role])) {
      if (sourceType(s) === "local" || sourceType(s) === "fixed") said.push(`${sourceType(s)} (unless its grant's sources allow it)`);
    }
  }
  return [...new Set(said)];
}

function servingCode() {
  const d = workloadDraft;
  const body = workloadBody();
  const serve = tidyServe(d.serve);
  const name = body.name || "my-workload";
  const only = operatorOnly(serve);
  const targets = body.models || [{ model: body.model, latency_s: body.latency_s, parallel: body.parallel, max_run_s: body.max_run_s }];
  const several = targets.length > 1;
  const models = several
    ? `models={${targets.map((t) => `${JSON.stringify(t.model)}: {${t.latency_s ? `"latency_s": ${t.latency_s}, ` : ""}"parallel": ${t.parallel}`
        + `${t.max_run_s !== undefined ? `, "max_run_s": ${t.max_run_s}` : ""}}`).join(", ")}},\n    `
      + `placement=${JSON.stringify(body.placement || "auto")},\n    `
    : `${JSON.stringify(targets[0].model)},${targets[0].latency_s ? ` latency_s=${targets[0].latency_s},` : ""} parallel=${targets[0].parallel},`
      + `${targets[0].max_run_s !== undefined ? ` max_run_s=${targets[0].max_run_s},` : ""}\n    `;
  const spend = body.max_spend !== undefined
    ? `max_spend=${body.max_spend},`
    : "max_spend=None,  # a program must say what it will spend: type a budget in the form";
  const sdk = [
    "from gpm_client import WorkloadProvisioner",
    "",
    "# A program's provisioning key, from GPM_PROVISIONING_KEY; the pool's URL from GPM_URL.",
    ...(only.length ? [`# A program's key cannot send ${only.join(", ")}: the operator's alone. Create it as an operator.`] : []),
    "provisioner = WorkloadProvisioner()",
    `workload = provisioner.workload(\n    ${models}hours=${body.hours}, machines=${JSON.stringify(body.kind || "roi")},\n`
      + (body.profile ? `    profile=${JSON.stringify(body.profile)},\n` : "")
      + `    ${spend}\n    serve=${asPython(serve, 4)},\n)`,
  ].join("\n");
  // --max-run once for each model or not at all (D314): `unlimited` for one with none.
  const anyLimit = targets.some((t) => t.max_run_s !== undefined);
  const flags = targets.map((t) => `--model ${t.model}${t.latency_s ? ` --latency ${t.latency_s}` : ""} --parallel ${t.parallel}`
    + (anyLimit ? ` --max-run ${t.max_run_s !== undefined ? t.max_run_s : "unlimited"}` : "")).join(" ");
  const confirm = body.max_spend !== undefined ? ""
    : d.plan && d.plan.max_spend !== undefined ? ` --confirm-max-spend ${d.plan.max_spend.toFixed(2)}` : null;
  const cli = [
    ...(confirm === null ? ["# No budget typed: Plan first, then this line carries the proposed budget to confirm."] : []),
    `gpm workload create ${name} ${flags} --hours ${body.hours}`
      + (body.max_spend !== undefined ? ` --max-spend ${body.max_spend}` : confirm || "")
      + (several ? ` --placement ${body.placement || "auto"}` : "")
      + (body.profile ? ` --profile '${body.profile.replace(/'/g, "'\\''")}'` : "")
      + (body.kind && body.kind !== "roi" ? ` --kind ${body.kind}` : "") + " \\",
    "    --serve - <<'EOF'",
    JSON.stringify(serve, null, 2),
    "EOF",
  ].join("\n");
  const http = [
    "# The control API, with the operator's admin key; a budget not typed is sent back as confirm_max_spend.",
    "curl -sS -X POST \"$GPM_CONTROL_URL/pool/workloads\" -H \"Authorization: Bearer $GPM_ADMIN_KEY\" \\",
    "    -H 'Content-Type: application/json' -d @- <<'EOF'",
    JSON.stringify({ ...body, name, serve }, null, 2),
    "EOF",
  ].join("\n");
  const block = (title, text) => el("div", { class: "code-block" },
    el("div", { class: "row" }, el("strong", {}, title),
      el("button", { class: "small", onclick: async (e) => {
        try { await navigator.clipboard.writeText(text); e.target.textContent = "Copied"; } catch { e.target.textContent = "Select and copy"; }
      } }, "Copy")),
    el("pre", { class: "mono" }, text));
  return el("div", {},
    el("p", { class: "muted" }, "Filled from a template with the plan as it stands; nothing here is written by a model."),
    block("SDK — for a program", sdk), block("Command line — for an operator", cli), block("HTTP — for an operator", http));
}

const SERVE_TABS = [["builder", "Builder"], ["json", "JSON"], ["code", "Code"]];

function servingPanel(changed, status) {
  const d = workloadDraft;
  const pick = (tab) => {
    // The JSON tab is written again from the plan as it stands — unless it holds text that is
    // not a plan yet, which is kept, with its error, for the operator to finish.
    if (tab === "json" && !d.serveError) d.serveText = null;
    d.serveTab = tab;
    drawWorkloadForm();
    document.getElementById(`sp-tab-${tab}`)?.focus();
  };
  let body;
  try {
    body = d.serveTab === "json" ? servingJson(changed) : d.serveTab === "code" ? servingCode() : servingBuilder(changed);
  } catch {
    body = el("p", { class: "warn-text", role: "status" }, "This plan is beyond the builder: edit it in the JSON tab.");
  }
  return el("section", { class: "serving-plan", "aria-label": "Serving plan" },
    el("h3", {}, "Serving plan"),
    el("p", { class: "muted" }, "Where its requests go and when: its own machines, then what covers while they start, then what helps when they are full. Plan to read it back."),
    planChatPanel(status),
    el("div", { class: "tabs", role: "tablist", "aria-label": "Serving plan as",
      onkeydown: (e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        const at = SERVE_TABS.findIndex(([tab]) => tab === d.serveTab);
        pick(SERVE_TABS[(at + (e.key === "ArrowRight" ? 1 : SERVE_TABS.length - 1)) % SERVE_TABS.length][0]);
      } },
    ...SERVE_TABS.map(([tab, text]) => el("button", {
      role: "tab", id: `sp-tab-${tab}`, class: "small" + (d.serveTab === tab ? " active" : ""),
      "aria-selected": d.serveTab === tab ? "true" : "false", "aria-controls": "sp-panel",
      tabindex: d.serveTab === tab ? "0" : "-1", onclick: () => pick(tab) }, text))),
    el("div", { role: "tabpanel", id: "sp-panel", "aria-labelledby": `sp-tab-${d.serveTab}` }, body));
}

// The plan check's reading of the plan (§14.6), under the plan.
function servingReadback(serving) {
  if (!serving) return null;
  const most = serving.most_it_can_spend || {};
  return el("div", { class: "readback" },
    el("h3", {}, "What it will do"),
    el("ul", {}, ...(serving.readback || []).map((line) => el("li", {}, line))),
    (serving.timeline || []).length ? el("table", {},
      el("caption", {}, `Timeline (${serving.tz || "UTC"})`),
      el("thead", {}, el("tr", {}, ...["From", "Until", "Phase", "Where requests go", "Workers", "Per hour"].map((h) => el("th", {}, h)))),
      el("tbody", {}, ...serving.timeline.map((p) => el("tr", {},
        el("td", {}, p.from), el("td", {}, p.to), el("td", {}, p.phase),
        el("td", {}, p.said, p.minutes ? el("div", { class: "muted" },
          `about ${p.minutes.median} min (90%: ${p.minutes.p90})${p.minutes.measured ? "" : ", estimated"}`) : null),
        el("td", { class: "num" }, String(p.workers || 0)), el("td", { class: "num" }, rate(p.hourly_usd)))))) : null,
    (serving.conditions || []).length ? el("details", {}, el("summary", {}, "What can change it"),
      el("ul", {}, ...serving.conditions.map((c) => el("li", {}, `If ${c.condition}: ${c.effect}`
        + (c.rule ? ` (rule ${c.rule})` : ""))))) : null,
    most.said ? el("p", {}, el("strong", {}, "Most it can spend: "), most.said) : null,
    ...(serving.warnings || []).map((w) => el("p", { class: "warn-text" }, `Note: ${w}`)),
    (serving.providers || []).length ? el("p", { class: "muted" },
      `Hosted APIs serving its models (for providers): ${serving.providers.join(", ")}`) : null);
}

// A workload with no plan, its fields written as the plan they mean (workloads.md §14.1): its
// bursts as when_full, its borrowing while it starts and its hosted burst as until_ready.
function planOfFields(w) {
  const policy = w.policy || {};
  const plan = {};
  const hosted = policy.hosted ? { name: "hosted-burst", hosted: { ...policy.hosted } } : null;
  const until = [];
  if ((w.plan || {}).may_borrow !== false) until.push("shared");
  if (hosted) until.push("hosted-burst");
  if (until.length) { plan.until_ready = until; plan.during = ["start"]; }
  const full = [];
  if (hosted) full.push(hosted);
  if (policy.rented) full.push({ rented: { ...policy.rented } });
  if (full.length) plan.when_full = full;
  // A source is defined where it is first listed: until_ready names the hosted burst by name.
  if (hosted && until.includes("hosted-burst")) {
    plan.until_ready = until.map((s) => (s === "hosted-burst" ? hosted : s));
    plan.when_full = full.map((s) => (s === hosted ? "hosted-burst" : s));
  }
  return plan;
}

// A running workload's plan changed, current and proposed side by side (D204).
async function changeServingPlan(button, w) {
  const current = (w.policy || {}).serve || null;
  const proposed = el("textarea", { class: "mono", rows: "16", spellcheck: "false", "aria-label": "Proposed serving plan, as JSON" });
  proposed.value = JSON.stringify(current || planOfFields(w), null, 2);
  const problem = el("p", { class: "error", role: "status" });
  for (;;) {
    const ok = await confirmAction({
      title: `Change the serving plan of ${w.name}?`,
      body: el("div", {},
        el("div", { class: "side-by-side" },
          el("div", {}, el("strong", {}, "Current"),
            el("pre", { class: "mono" }, current ? JSON.stringify(current, null, 2)
              : "No plan: its fields, written as a plan on the right. A plan replaces its bursts.")),
          el("div", {}, el("strong", {}, "Proposed"), proposed)),
        problem,
        el("p", { class: "muted" }, "The proposed plan replaces the whole plan. It takes effect within seconds; today's spend still counts.")),
      okLabel: "Change serving plan",
    });
    if (!ok) return;
    try {
      const serve = JSON.parse(proposed.value);
      if (!serve || typeof serve !== "object" || Array.isArray(serve)) throw new Error("a serving plan is a JSON object");
      workloadAction(button, w, () => api.setWorkloadPolicy(w.name, { serve }));
      return;
    } catch (error) {
      problem.textContent = `Not JSON yet: ${error.message}`;  // asked again, with what was typed
    }
  }
}

// --- The plan chat (S19 stage 8, D204; threat model T42) ---
// A description becomes the plan's JSON, by a model the pool serves on its own machines. It only
// proposes: its plan is shown as a change to the builder, with Undo; Create stays the builder's.

const planChat = { id: null, asking: false, said: null, undo: null, seq: 0, wake: null };

function planChatPanel(status) {
  const assistant = status && status.plan_assistant;
  if (!assistant) {
    return el("p", { class: "muted" },
      "A chat can write this plan from a description: set console.plan_assistant.model in the pool's configuration "
      + "to a chat model this pool serves on its own machines.");
  }
  const d = workloadDraft;
  const box = el("textarea", { rows: "3", id: "sp-chat", "aria-label": "Describe the plan",
    placeholder: "e.g. cover the start with free machines, then hosted APIs up to $10 a day; keep batch requests off hosted APIs",
    oninput: (e) => { d.chatText = e.target.value; } });
  box.value = d.chatText || "";
  const ask = el("button", { class: "small", id: "sp-chat-ask", disabled: planChat.asking,
    onclick: () => askPlanChat(assistant.model, box.value) }, "Propose a plan");
  return el("div", { class: "plan-chat" },
    el("label", { class: "field" }, el("span", {}, `Describe it — ${assistant.model} on this pool writes the plan`), box),
    el("div", { class: "row", role: "status", "aria-live": "polite" }, ask,
      planChat.asking ? el("span", {}, `Asking ${assistant.model} on this pool… `,
        el("button", { class: "small", id: "sp-chat-cancel", onclick: cancelPlanChat }, "Cancel")) : null,
      planChat.undo ? el("span", {}, planChat.said || "The chat's plan is in the builder. ",
        el("button", { class: "small", id: "sp-chat-undo", onclick: undoPlanChat }, "Undo")) : null,
      !planChat.undo && planChat.said ? el("span", { class: "error" }, planChat.said) : null),
    el("small", { class: "muted" }, "It only proposes: read the plan back with Plan, and Create as always."));
}

const pause = (ms) => new Promise((resolve) => { planChat.wake = resolve; setTimeout(resolve, ms); });

async function askPlanChat(model, description) {
  if (!description.trim()) return;
  const d = workloadDraft;
  // Each ask has its own number; a Cancel, or a newer ask, makes an older one stop and touch nothing.
  const mine = ++planChat.seq;
  const current = () => planChat.seq === mine;
  planChat.asking = true; planChat.said = null; planChat.undo = null; planChat.id = null;
  drawWorkloadForm();
  document.getElementById("sp-chat-cancel")?.focus();
  try {
    let id;
    try {
      id = (await api.askPlanChat({ description, plan: tidyServe(d.serve) })).id;
    } catch (error) {
      // One in flight already — this console's, before a reload: wait on it, with Cancel.
      if (!(error.status === 409 && error.body && error.body.id)) throw error;
      id = error.body.id;
    }
    if (!current()) { api.cancelPlanChat(id).catch(() => {}); return; }  // cancelled while it was sent
    planChat.id = id;
    for (;;) {
      await pause(700);
      if (!current()) return;
      const seen = await api.readPlanChat(id);
      if (!current()) return;  // cancelled while it was read: its answer is not applied
      if (seen.state !== "answered") continue;
      if (seen.plan) {
        // Shown as a change to the builder, with Undo.
        planChat.undo = JSON.stringify(d.serve);
        d.serve = seen.plan; d.serveText = null; d.serveError = null; d.plan = null;
        planChat.said = `${model} proposed a plan; it is in the builder now. `;
      } else if (seen.words !== undefined) {
        // Still refused after two tries: opened in the JSON tab with its refusals.
        planChat.undo = JSON.stringify(d.serve);
        d.serveTab = "json"; d.serveText = seen.words;
        d.serveError = `The pool refused what ${model} wrote: ${(seen.refusals || []).join("; ")}`;
        planChat.said = `${model}'s answer did not make a plan the pool accepts; it is in the JSON tab with why. `;
      } else {
        planChat.said = seen.error || "The chat did not answer.";
      }
      break;
    }
  } catch (error) {
    if (!current()) return;
    planChat.said = error.message;
  }
  planChat.asking = false; planChat.id = null;
  drawWorkloadForm();
  (document.getElementById("sp-chat-undo") || document.getElementById("sp-chat-ask"))?.focus();
}

async function cancelPlanChat() {
  const id = planChat.id;
  planChat.seq += 1;  // the ask in flight stops, whatever it was waiting on
  planChat.asking = false; planChat.id = null; planChat.said = "Cancelled.";
  if (planChat.wake) planChat.wake();
  if (id) { try { await api.cancelPlanChat(id); } catch { /* gone already */ } }
  drawWorkloadForm();
  document.getElementById("sp-chat-ask")?.focus();
}

function undoPlanChat() {
  const d = workloadDraft;
  d.serve = JSON.parse(planChat.undo || "{}"); d.serveText = null; d.serveError = null; d.plan = null;
  planChat.undo = null; planChat.said = null;
  drawWorkloadForm();
}

async function createWorkload(button) {
  const d = workloadDraft;
  const plan = d.plan;
  const body = workloadBody();
  const budget = plan.max_spend.toFixed(2);
  const ok = await confirmAction({
    title: `Create workload ${body.name}?`,
    body: el("div", {},
      el("p", {}, `This opens a lease that may spend up to $${budget} over ${body.hours} h, and rents ${plan.hosts_at_start} host${plan.hosts_at_start === 1 ? "" : "s"} now.`)),
    retype: plan.budget_derived ? budget : null,
    retypeLabel: `Type ${budget} to accept this budget`,
    okLabel: "Create workload",
  });
  if (!ok) return;
  if (plan.budget_derived) body.confirm_max_spend = Number(budget);
  button.disabled = true;
  try {
    const made = await api.createWorkload(body);
    const targets = body.models || [{ model: body.model, latency_s: body.latency_s, parallel: body.parallel }];
    d.shown = { name: body.name, model: targets.map((t) => t.model).join(", "), connection: made.connection, rotated: false,
                endsAt: made.workload.ends_at, targets };
    Object.assign(d, { name: "", budget: "", plan: null, error: null, notice: null, formOpen: false,
      rows: [{ model: "", latency: "30", parallel: "8", maxRun: "" }], placement: "auto", profile: null, profileUsed: "", profileFor: "",
      serve: {}, serveTab: "builder", serveText: null, serveError: null });
  } catch (error) {
    if (plan.budget_derived && /derived one is/.test(error.message)) {
      // The market moved between the plan and now: plan again and say so, rather than dead-end.
      const before = budget;
      try {
        d.plan = (await api.planWorkload(workloadWithout(body))).plan;
        d.notice = `The price moved: the proposed budget is now ${dollars(d.plan.max_spend)} (was $${before}). Review it and create again.`;
      } catch (again) { d.error = again.message; }
    } else {
      d.error = error.message;
    }
  } finally {
    button.disabled = false;
    render();
  }
}

const workloadWithout = (body) => { const copy = { ...body }; delete copy.confirm_max_spend; return copy; };

function copyButton(text, label = "Copy", ariaLabel = null) {
  return el("button", { class: "small", ...(ariaLabel ? { "aria-label": ariaLabel } : {}), onclick: async (e) => {
    try { await navigator.clipboard.writeText(text); e.target.textContent = "Copied"; }
    catch { e.target.textContent = "Select it and copy"; }
    setTimeout(() => { e.target.textContent = label; }, 1500);
  } }, label);
}

// Leaving the page while a key is on it loses the key for good.
const keepKey = (e) => { if (workloadDraft.shown || programDraft.shown || appKeysDraft.shown) { e.preventDefault(); e.returnValue = ""; } };
window.addEventListener("beforeunload", keepKey);

function keyPanel() {
  const shown = workloadDraft.shown;
  if (!shown) return null;
  const c = shown.connection;
  const targets = shown.targets || [];
  const several = targets.length > 1;
  const handoff = [
    `base_url: ${c.base_url}`, `api_key: ${c.api_key}`, `${several ? "models" : "model"}: ${shown.model}`,
    shown.endsAt ? `valid until: ${until(shown.endsAt)} (while the workload runs)` : null,
    ...targets.map((t) => `${several ? `${t.model}: ` : ""}at most ${t.parallel} answers at once${t.latency_s ? `, target ${t.latency_s} s per answer` : ""}`),
  ].filter(Boolean).join("\n");
  const heading = el("h2", { tabindex: "-1" }, shown.rotated ? `New key for ${shown.name}` : `${shown.name} is created — give its app owner these`);
  const panel = el("div", { class: "panel key-panel", "aria-live": "polite" },
    heading,
    el("p", {}, el("strong", {}, "The key is shown this once."), " Only its hash is kept; if it is lost, mint a new one."),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "base_url"), el("div", { class: "row" }, el("code", {}, c.base_url), copyButton(c.base_url, "Copy", "Copy base URL")),
      el("div", { class: "k" }, "api_key"), el("div", { class: "row" }, el("code", { class: "secret" }, c.api_key), copyButton(c.api_key, "Copy", "Copy API key")),
      el("div", { class: "k" }, several ? "models" : "model"),
      several
        ? el("div", {}, ...targets.map((t) => el("div", { class: "row" }, el("code", {}, t.model),
          copyButton(t.model, "Copy", `Copy model name ${t.model}`),
          el("span", { class: "muted" }, `up to ${t.parallel} at once${t.latency_s ? `, p95 ${t.latency_s} s` : ""}`))))
        : el("div", { class: "row" }, el("code", {}, shown.model), copyButton(shown.model, "Copy", "Copy model name"))),
    el("p", { class: "muted" },
      several ? "One URL and one key for all its models; each request names its model. "
        : "Any OpenAI-compatible client takes these: base URL, API key, and the model name. ",
      c.tls ? "The client must trust the pool's certificate: a public one, or give the app owner the pool's CA file."
        : "The pool listens without TLS here, so the key must not leave this machine."),
    shown.rotated ? el("p", { class: "muted" }, `The old key keeps working until ${until(shown.graceUntil)}.`) : null,
    el("div", { class: "row" },
      copyButton(handoff, "Copy all for the app owner"),
      el("button", { onclick: async () => {
        const ok = await confirmAction({ title: "Put the key away?",
          body: "It will not be shown again. If it is lost, the workload needs a new key.", okLabel: "I have saved it" });
        if (ok) { workloadDraft.shown = null; render(); }
      } }, "I have saved it")));
  // Focused once, when the key first appears — not on every redraw.
  if (!shown.focused) { shown.focused = true; setTimeout(() => heading.focus(), 0); }
  return panel;
}

function latencyCell(w) {
  const answers = w.answers || {};
  const byModel = Object.entries(answers.by_model || {});
  // Models that only make clips have no latency target (D394).
  if (byModel.length > 1 ? byModel.every(([, a]) => !a.latency_s) : !w.latency_s) return el("td", { class: "num" }, "—");
  if (byModel.length > 1) {
    // One line per model, against its own target (D118).
    return el("td", { class: "num" }, ...byModel.map(([model, a]) => {
      const over = a.meets_target === false;
      const said = !a.count ? "no answers yet" : a.count < 20 ? `too few (${a.count})` : `${a.p95_s.toFixed(1)} s`;
      // Said in words, not only in colour.
      return el("div", { class: over ? "error" : "" }, `${model}: ${said}`,
        el("span", { class: over ? "" : "muted" }, a.latency_s ? ` of ${a.latency_s} s target${over ? " — over" : ""}` : ""));
    }));
  }
  if (!answers.count) return el("td", { class: "num" }, "—", el("div", { class: "muted" }, `target ${w.latency_s} s`));
  if (answers.count < 20) {
    return el("td", { class: "num" }, "too few answers yet", el("div", { class: "muted" }, `${answers.count} · target ${w.latency_s} s`));
  }
  const over = answers.meets_target === false;
  return el("td", { class: "num" }, `${answers.p95_s.toFixed(1)} s · ${answers.count} answers`,
    el("div", { class: over ? "error" : "muted" }, over ? `over target (${w.latency_s} s)` : `within ${w.latency_s} s`));
}

function spendCell(w) {
  const cap = w.lease.max_spend || 0;
  const share = cap ? Math.min(1, (w.lease.spent || 0) / cap) : 0;
  return el("td", { class: "num" }, `${dollars(w.lease.spent)} of ${dollars(cap)}`,
    el("div", { class: `burn${share >= 0.95 ? " bad" : share >= 0.8 ? " warn" : ""}`,
      role: "img", "aria-label": `${Math.round(share * 100)}% of its budget spent` },
      el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
}

// Whichever limit comes first: its hours, or its budget at what it costs now.
function timeLeftCell(w) {
  if (!w.lease.open) {
    return el("td", { class: "num" }, w.ended_at ? `ended ${until(w.ended_at)}` : "—");
  }
  const perHour = w.hosts.reduce((sum, h) => sum + (h.hourly || 0), 0);
  const money = perHour > 0 ? Math.max(0, (w.lease.max_spend - w.lease.spent)) / perHour : Infinity;
  const hours = w.lease.hours_left;
  return money < hours
    ? el("td", { class: "num" }, `${money.toFixed(1)} h`, el("div", { class: "warn-text" }, "the budget runs out first"))
    : el("td", { class: "num" }, `${hours.toFixed(1)} h`, el("div", { class: "muted" }, `until ${until(w.ends_at)}`));
}

// While it starts, where each model's requests go now: its own hosts, shared hosts, or refused.
function modelStartLines(w) {
  const ready = new Set(w.hosts.filter((h) => h.state === "ready").flatMap((h) => h.models || []));
  return (w.models || [w.model]).map((m) => ready.has(m) ? `${m}: served on its hosts`
    : (w.borrowing_models || []).includes(m) ? `${m}: on shared hosts meanwhile`
      : `${m}: refused (503) until its hosts are ready`);
}

function stateCell(w) {
  const several = (w.models || []).length > 1;
  const note = w.state === "preparing"
    ? (several ? null : w.borrowing ? "borrowing shared hosts" : `waiting — no shared host serves ${w.model}`)
    : w.state === "ending" ? "draining, key refused" : null;
  const perModel = w.state === "preparing" && several ? modelStartLines(w).map((line) => el("div", { class: "muted" }, line)) : [];
  let eta = null;
  if (w.state === "preparing" && w.plan && w.plan.minutes_to_serve) {
    const left = Math.max(0, Math.round((w.created_at + w.plan.minutes_to_serve * 60 - Date.now() / 1000) / 60));
    eta = left > 0 ? `serving in ~${left} min (planned)` : "due to serve any moment";
  }
  return el("td", {}, pill(w.state, WORKLOAD_STATES[w.state]),
    note ? el("div", { class: "muted" }, note) : null, ...perModel, eta ? el("div", { class: "muted" }, eta) : null);
}

function workloadRow(w) {
  const open = workloadDraft.open === w.name;
  const ready = w.hosts.filter((h) => h.state === "ready").length;
  const planned = Math.max(w.hosts_at_start || 0, w.hosts.length);
  const rows = [el("tr", {},
    el("td", {},
      el("button", { class: "link", "aria-expanded": open ? "true" : "false",
        onclick: () => { workloadDraft.open = open ? null : w.name; drawWorkloadTables(); } },
        el("span", { "aria-hidden": "true" }, open ? "▾ " : "▸ "), el("strong", {}, w.name)),
      el("div", { class: "muted mono" }, (w.models || [w.model]).join(", ")),
      (w.models || []).length > 1 ? el("div", { class: "muted" }, w.placement === "apart" ? "apart" : "together") : null,
      w.provisioner ? el("div", { class: "muted" }, `made by ${w.provisioner}`) : null),
    stateCell(w),
    w.state === "preparing" || w.state === "serving"
      ? el("td", { class: "num" }, `${ready} of ${planned}`, el("div", { class: "muted" }, "planned"))
      : el("td", { class: "num" }, w.hosts.length ? `${w.hosts.length} draining` : "—"),
    latencyCell(w),
    spendCell(w),
    timeLeftCell(w),
    el("td", {}, workloadActions(w), workloadDraft.rowErrors[w.name] ? el("div", { class: "error", role: "status" }, workloadDraft.rowErrors[w.name]) : null))];
  if (open) rows.push(el("tr", { class: "detail" }, el("td", { colspan: "7" }, workloadDetail(w))));
  return rows;
}

function workloadActions(w) {
  const live = w.state === "preparing" || w.state === "serving";
  if (!live) return el("span", { class: "muted" }, w.state === "ended" ? "" : "ending…");
  return el("div", { class: "row" },
    el("button", { class: "small", onclick: (e) => extendWorkload(e.target, w) }, "Extend…"),
    el("button", { class: "small", onclick: (e) => rotateWorkloadKey(e.target, w) }, "New key…"),
    el("button", { class: "small", onclick: (e) => changeServingPlan(e.target, w) }, "Change serving plan…"),
    el("button", { class: "small danger", onclick: (e) => endWorkload(e.target, w) }, "End…"));
}

// A workload's model volume, in one line (D139): where, how big, what it holds, what it costs.
const VOLUME_STATES = {
  filling: (v) => el("span", {}, "being filled by ", v.filler ? hostLink(v.filler) : "a host"),
  ready: (v) => `ready (${v.models.join(", ")})`,
  empty: () => "empty — the next host in that data center fills it",
  stale: () => "holds an older build — the next host in that data center fills the new one",
};

function volumeLine(v) {
  const state = (VOLUME_STATES[v.state] || (() => v.state || "?"))(v);
  // A month, not an hour: a few GB costs fractions of a cent an hour, which would read as $0.
  return el("div", {}, `${v.connection} · ${v.location} · ${v.size_gb} GB · `,
    el("span", { class: v.state === "ready" ? "ok-text" : v.state === "filling" ? "" : "warn-text" }, state),
    el("span", { class: "muted" }, ` · $${(v.hourly * 720).toFixed(2)} a month, ${money(v.spent)} so far`));
}

function workloadDetail(w) {
  const answers = w.answers || {};
  const keyState = (k) => {
    if (w.state === "ending") return " — refused: the workload is ending";
    if (w.state !== "preparing" && w.state !== "serving") return " — refused: the workload has ended";
    if (k.not_after) return ` — works until ${until(k.not_after)}`;
    return " — in use";
  };
  const hostsLine = w.hosts.length ? null
    : w.state === "preparing" ? ((w.models || []).length > 1 ? `Its first hosts are being rented. ${modelStartLines(w).join("; ")}.`
      : w.borrowing ? "Its first hosts are being rented; meanwhile it is served on shared hosts."
        : `Its first hosts are being rented; until one is ready its requests are refused (no shared host serves ${w.model}).`)
    : w.state === "ending" ? "All its hosts are released; closing." : "No hosts.";
  return el("div", {},
    // The Now line (S19, §14.6): which role serves, where the next request goes, budgets, rules.
    w.now && w.now.said ? el("p", { role: "status" }, el("strong", {}, "Now: "), w.now.said) : null,
    el("div", { class: "kv" },
      ...((w.models || []).length > 1 ? [
        el("div", { class: "k" }, "models"),
        el("div", {}, ...(w.targets || []).map((t) => {
          const share = (w.answers?.by_model || {})[t.model]?.cap_per_host;
          return el("div", {}, `${t.model}: ${t.parallel} answers at once in all${t.latency_s ? `, p95 within ${t.latency_s} s` : ""}`
            + (share ? `; at most ${share} per host` : "")
            + (t.max_run_s !== undefined && t.max_run_s !== null ? `; a run ended past ${t.max_run_s} s` : ""));
        })),
        el("div", { class: "k" }, "hosts"),
        el("div", {}, `${w.placement === "apart" ? "Apart" : "Together"} — `, ...(w.groups || []).map((g) => {
          const ready = w.hosts.filter((h) => h.state === "ready" && (h.models || []).join() === g.models.join()).length;
          return el("div", {}, `${g.models.join(" + ")}: ${ready} of ${g.hosts_at_start} ready, ${g.workers_per_host} answers at once each`);
        })),
      ] : [
        el("div", { class: "k" }, "answers at once"), el("div", {}, `${w.parallel}, on up to ${w.workers_per_host} per host`),
        // Its longest run (D314), where it set one.
        ...((w.targets || [])[0]?.max_run_s != null ? [el("div", { class: "k" }, "longest run"),
          el("div", {}, `${w.targets[0].max_run_s} s — past it the run is stopped and answered 504 run_limit_exceeded`)] : []),
      ]),
      el("div", { class: "k" }, "machines"), el("div", {}, `${KIND_LABELS[w.kind] || w.kind} — ${KIND_HINTS[w.kind] || ""}`),
      el("div", { class: "k" }, "answers so far"),
      el("div", {}, `${answers.count || 0} served, ${answers.borrowed || 0} on shared hosts while starting, ${answers.refused || 0} refused`),
      el("div", { class: "k" }, "made by"), el("div", {}, w.provisioner ? `a program, with provisioning key ${w.provisioner}` : "an operator"),
      el("div", { class: "k" }, "lease"), el("div", { class: "mono" }, w.lease.lease_id),
      ...((w.volumes || []).length ? [el("div", { class: "k" }, w.volumes.length === 1 ? "model volume" : "model volumes"),
        el("div", {}, w.volumes.map(volumeLine))] : []),
      el("div", { class: "k" }, "keys"),
      el("div", {}, (w.keys || []).map((k) => el("div", {}, el("span", { class: "mono" }, k.key_id),
        el("span", { class: "muted" }, ` made ${until(k.created_at)}${keyState(k)}`))))),
    w.state === "ending" && w.hosts.length ? el("p", { class: "muted" }, `Draining: ${w.hosts.length} host${w.hosts.length === 1 ? "" : "s"} finishing their answers, then released.`) : null,
    w.hosts.length
      ? el("table", {}, el("thead", {}, el("tr", {}, ...["Host", "State", "Models", "Machine", "Kind", "Answers at once", "Price"].map((h) => el("th", {}, h)))),
          el("tbody", {}, w.hosts.map((h) => el("tr", {},
            el("td", {}, hostLink(h.host_id)), el("td", {}, pill(h.state)),
            el("td", {}, el("span", { class: "mono" }, (h.models || []).join(", ")),
              h.models_source && h.models_source !== "hub"
                ? el("div", { class: "muted" }, h.models_source === "volume" ? "copied from its model volume" : "copied from another of its hosts") : null),
            el("td", {}, h.hardware),
            el("td", {}, pricedPill(h), h.connection ? el("div", { class: "muted" }, h.connection) : null),
            el("td", { class: "num" }, h.workers),
            el("td", { class: "num" }, rate(h.hourly))))))
      : el("p", { class: "muted" }, hostsLine));
}

async function workloadAction(button, w, work) {
  delete workloadDraft.rowErrors[w.name];
  button.disabled = true;
  try { await work(); }
  catch (error) { workloadDraft.rowErrors[w.name] = error.message; }
  finally { button.disabled = false; await drawWorkloadTables(); }
}

async function extendWorkload(button, w) {
  const hours = el("input", { type: "number", min: "0.5", step: "0.5", placeholder: "none", style: "width:6rem" });
  const spend = el("input", { type: "number", min: "0.01", step: "0.01", value: (w.lease.max_spend ?? 0).toFixed(2), style: "width:7rem" });
  const perHour = w.hosts.reduce((sum, h) => sum + (h.hourly || 0), 0);
  const outcome = el("p", { class: "muted" });
  const describe = () => {
    const added = Number(hours.value) || 0;
    const cap = Number(spend.value) || w.lease.max_spend;
    const ends = (w.ends_at || 0) + added * 3600;
    let line = `Ends at ${until(ends)}${added ? ` (was ${until(w.ends_at)})` : ""}.`;
    if (perHour > 0) {
      const runsOut = Date.now() / 1000 + Math.max(0, cap - w.lease.spent) / perHour * 3600;
      line += ` At ${rate(perHour)} the budget of ${dollars(cap)} runs out at ${until(runsOut)}` + (runsOut < ends ? " — before its hours do." : ".");
    }
    outcome.textContent = line;
  };
  hours.addEventListener("input", describe); spend.addEventListener("input", describe); describe();
  const ok = await confirmAction({
    title: `Extend ${w.name}`,
    body: el("div", {},
      el("div", { class: "row" }, el("label", {}, "Add hours ", hours), el("label", {}, "Budget ($) ", spend)),
      outcome,
      el("p", { class: "muted" }, "Each raise is typed again on the next step.")),
    okLabel: "Next",
  });
  if (!ok) return;
  const body = {};
  const added = Number(hours.value);
  const cap = Number(spend.value);
  if (added > 0) {
    if (!(await confirmAction({ title: `Add ${added} hour${added === 1 ? "" : "s"} to ${w.name}?`, body: "More time is more spend.",
      retype: String(added), retypeLabel: `Type ${added} to add ${added} hour${added === 1 ? "" : "s"}`, okLabel: "Add hours" }))) return;
    body.hours = added; body.confirm_hours = added;
  }
  if (cap && cap !== w.lease.max_spend) {
    body.max_spend = cap;
    if (cap > w.lease.max_spend) {
      if (!(await confirmAction({ title: `Raise ${w.name}'s budget to ${dollars(cap)}?`, body: "Raising a dollar cap is loosening a limit.",
        retype: cap.toFixed(2), retypeLabel: `Type ${cap.toFixed(2)} to raise the budget`, okLabel: "Raise budget" }))) return;
      body.confirm = cap;
    }
  }
  if (!Object.keys(body).length) return;
  workloadAction(button, w, () => api.extendWorkload(w.name, body));
}

async function rotateWorkloadKey(button, w) {
  const ok = await confirmAction({ title: `A new key for ${w.name}?`, okLabel: "Make a new key",
    body: "The new key is shown once. The current one keeps working for the rotation grace, so the app can be switched without a gap." });
  if (!ok) return;
  workloadAction(button, w, async () => {
    const answer = await api.rotateWorkloadKey(w.name);
    workloadDraft.shown = { name: w.name, model: (w.models || [w.model]).join(", "), connection: answer.connection, rotated: true,
                            graceUntil: Date.now() / 1000 + answer.old_keys_valid_minutes * 60,
                            endsAt: w.ends_at, targets: w.targets || [] };
    render();
  });
}

async function endWorkload(button, w) {
  const ok = await confirmAction({
    title: `End ${w.name}?`,
    body: el("div", {},
      el("p", {}, `Spent so far ${dollars(w.lease.spent)} of ${dollars(w.lease.max_spend)}. Its lease closes, its ${w.hosts.length} host${w.hosts.length === 1 ? "" : "s"} finish what they are serving and are released, and its app gets 503 workload_ended from now.`),
      el("p", { class: "muted" }, "This cannot be undone: a new workload needs a new name.")),
    retype: w.name, retypeLabel: `Type ${w.name} to end it`, okLabel: "End workload",
  });
  if (ok) workloadAction(button, w, () => api.endWorkload(w.name));
}

// The tables only: refreshed every few seconds while this screen shows, and after each action,
// without touching the form or a key being copied.
async function drawWorkloadTables() {
  const holder = workloadDraft.holder;
  if (!holder || !holder.isConnected) return;
  let workloads;
  try { ({ workloads } = await api.workloads()); }
  catch (error) { refill(holder, el("p", { class: "error" }, error.message)); return; }
  const live = workloads.filter((w) => w.state !== "ended");
  const ended = workloads.filter((w) => w.state === "ended");
  const head = () => el("thead", {}, el("tr", {},
    el("th", {}, "Workload"), el("th", {}, "State"), el("th", { class: "num" }, "Hosts ready"),
    el("th", { class: "num" }, "Latency p95"), el("th", { class: "num" }, "Spent"), el("th", { class: "num" }, "Time left"), el("th", {}, "")));
  const endedOpen = holder.querySelector("details.ended")?.open;
  const hadLive = workloadDraft.hasLive;
  workloadDraft.hasLive = live.length > 0;
  if (hadLive !== workloadDraft.hasLive) drawWorkloadForm();
  refill(holder, ...[
    el("h2", {}, `Active (${live.length})`),
    live.length ? el("table", { class: "workloads" }, head(), el("tbody", {}, live.flatMap(workloadRow)))
      : el("p", { class: "muted" }, "None. Apps with the pool's app key are served by the shared hosts."),
    ended.length ? el("details", { class: "ended", ...(endedOpen ? { open: true } : {}) }, el("summary", {}, `Ended (${ended.length})`),
      el("table", { class: "workloads" }, head(), el("tbody", {}, ended.flatMap(workloadRow)))) : null,
  ].filter(Boolean));  // replaceChildren would print a null; el() skips them, this does not
}

function drawWorkloadForm() {
  const d = workloadDraft;
  const holder = d.formHolder;
  if (!holder || !holder.isConnected || !state.status) return;
  const drafting = d.formOpen || d.name.trim() || d.plan || d.hasLive === false;
  if (drafting) {
    refill(holder, workloadForm(state.status));
    return;
  }
  if (d.hasLive === null) { holder.replaceChildren(); return; }  // not known yet: nothing to fold
  refill(holder, el("button", { class: "primary", onclick: () => { d.formOpen = true; drawWorkloadForm(); } },
    "New workload…"));
}

// --- applications that create their own workloads (D117) ---

const programDraft = { open: false, name: "", models: [], maxOpen: "1", perWorkload: "10", perDay: "20",
  hours: "8", certs: "optional", error: null, shown: null, holder: null };
const PROGRAM_NAME = /^[a-z0-9][a-z0-9-]{0,23}$/;

// Why "Create key" cannot be pressed yet, or null when it can.
function programBlocker(d) {
  const name = d.name.trim();
  if (!PROGRAM_NAME.test(name) || name.startsWith("rented")) return "The name is lower-case letters, digits and '-', up to 24";
  if (!d.models.length) return "Pick at least one model";
  if (!(Number(d.maxOpen) >= 1)) return "At least one workload at once";
  if (!(Number(d.perWorkload) > 0) || !(Number(d.perDay) > 0)) return "Budgets are above zero";
  if (Number(d.perWorkload) > Number(d.perDay)) return "One workload's budget cannot be above the day's";
  if (!(Number(d.hours) > 0)) return "Hours are above zero";
  return null;
}

function programKeyPanel(d, poolUrl) {
  const shown = d.shown;
  const heading = el("h2", { tabindex: "-1" }, `Provisioning key for ${shown.name} — give the application these`);
  const handoff = `GPM_URL=${poolUrl}\nGPM_PROVISIONING_KEY=${shown.key}`;
  const panel = el("div", { class: "panel key-panel", "aria-live": "polite" },
    heading,
    el("p", {}, el("strong", {}, "The key is shown this once."),
      " Only its hash is kept. It can create, use and end the application's own workloads within this grant, and nothing else."),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "GPM_URL"), el("div", { class: "row" }, el("code", {}, poolUrl), copyButton(poolUrl)),
      el("div", { class: "k" }, "GPM_PROVISIONING_KEY"),
      el("div", { class: "row" }, el("code", { class: "secret" }, shown.key), copyButton(shown.key))),
    el("div", { class: "row" },
      copyButton(handoff, "Copy both for the application"),
      el("button", { onclick: async () => {
        if (await confirmAction({ title: "Put the key away?", body: "It will not be shown again. If it is lost, make a new key.",
          okLabel: "I have saved it" })) {
          d.shown = null; drawPrograms();
        }
      } }, "I have saved it")));
  if (!shown.focused) { shown.focused = true; setTimeout(() => { heading.scrollIntoView({ block: "start" }); heading.focus(); }, 0); }
  return panel;
}

function programRow(p, d) {
  const g = p.grant;
  const revoke = async (e, end) => {
    const open = p.open_now || 0;
    const ok = end
      ? await confirmAction({ title: `Revoke ${p.name} and end its workloads?`, okLabel: `Revoke and end ${open}`,
        body: el("div", {}, el("p", {}, `It can make no more workloads, and its ${open} open workload${open === 1 ? "" : "s"} end now: their hosts drain and are released.`),
          el("p", { class: "muted" }, "Answers in flight finish; new ones are refused.")),
        retype: p.name, retypeLabel: `Type ${p.name} to end them` })
      : await confirmAction({ title: `Revoke ${p.name}?`, okLabel: "Revoke",
        body: el("div", {}, el("p", {}, "It can make no more workloads, from now."),
          el("p", { class: "muted" }, open
            ? `Its ${open} open workload${open === 1 ? "" : "s"} keep running — and spending — until ended, out of hours or budget, or unused for their idle cutoff. "Revoke and end" stops them now.`
            : "It has no open workloads.")) });
    if (!ok) return;
    e.target.disabled = true;
    d.error = null;
    try { await api.revokeProvisioner(p.name, end); } catch (error) { d.error = `Revoking ${p.name}: ${error.message}`; }
    drawPrograms(); drawWorkloadTables();
  };
  return el("tr", {},
    el("td", {}, el("strong", {}, p.name), p.usable ? null : el("div", { class: "muted" }, p.revoked_at ? "revoked" : "expired")),
    el("td", {}, g.models.join(", ")),
    el("td", { class: "num" }, `${p.open_now || 0} of ${g.max_open}`),
    el("td", { class: "num" }, dollars(g.max_spend)),
    el("td", { class: "num" }, `${dollars(p.committed_today)} of ${dollars(g.max_spend_per_day)}`),
    el("td", { class: "num" }, `${g.max_hours} h`),
    el("td", {}, g.certs === "required" ? "key and certificate" : "key only"),
    el("td", {}, p.usable ? el("div", { class: "row" },
      el("button", { class: "small danger", onclick: (e) => revoke(e, false) }, "Revoke…"),
      p.open_now ? el("button", { class: "small danger", onclick: (e) => revoke(e, true) }, `Revoke and end ${p.open_now}…`) : null) : null));
}

function programTable(list, d) {
  return el("table", { class: "programs-table" }, el("thead", {}, el("tr", {},
    ...["Application", "Models", "Open now", "Per workload", "Committed today", "Hours", "Access", ""]
      .map((h, i) => el("th", i >= 2 && i <= 5 ? { class: "num" } : {}, h)))),
  el("tbody", {}, list.map((p) => programRow(p, d))));
}

function programForm(d, models) {
  const create = el("button", { class: "primary" }, "Create key");
  const sync = () => { const why = programBlocker(d); create.disabled = !!why; create.title = why || ""; };
  const field = (label, key, attrs, hint) => el("label", { class: "field" }, el("span", {}, label),
    el("input", { ...attrs, value: d[key], oninput: (e) => { d[key] = e.target.value; sync(); } }),
    hint ? el("small", { class: "muted" }, hint) : null);
  create.onclick = async (e) => {
    const body = { name: d.name.trim(), models: d.models, max_open: Number(d.maxOpen), max_spend: Number(d.perWorkload),
      max_spend_per_day: Number(d.perDay), max_hours: Number(d.hours), certs: d.certs };
    const ok = await confirmAction({ title: `A provisioning key for ${body.name}?`, okLabel: "Create key",
      body: `It may commit up to ${dollars(body.max_spend_per_day)} a day, in workloads of up to ${dollars(body.max_spend)} each. Type the daily budget to confirm.`,
      retype: body.max_spend_per_day.toFixed(2), retypeLabel: `Type ${body.max_spend_per_day.toFixed(2)} to allow it` });
    if (!ok) return;
    e.target.disabled = true;
    try {
      const made = await api.createProvisioner(body);
      Object.assign(d, { shown: { name: body.name, key: made.key }, open: false, name: "", models: [], error: null });
    } catch (error) { d.error = error.message; }
    drawPrograms();
  };
  sync();
  return el("div", { class: "panel" },
    el("h3", {}, "New provisioning key"),
    el("p", { class: "muted" }, "Lets one application create, use and end its own workloads through the SDK, within these limits. The pool's own daily cap still bounds all of them together."),
    el("div", { class: "form-grid" },
      field("Application", "name", { type: "text", maxlength: "24", placeholder: "e.g. nightly-evals" },
        "lower-case letters, digits and '-'"),
      el("fieldset", { class: "field" }, el("legend", {}, "Models"),
        ...models.map((m) => el("label", { class: "pick" },
          el("input", { type: "checkbox", value: m, ...(d.models.includes(m) ? { checked: true } : {}),
            onchange: (e) => {
              d.models = e.target.checked ? [...d.models, m] : d.models.filter((x) => x !== m);
              sync();
            } }),
          el("span", { class: "mono" }, m)))),
      field("Workloads at once", "maxOpen", { type: "number", min: "1", step: "1" }),
      field("Budget per workload ($)", "perWorkload", { type: "number", min: "0.01", step: "0.01" }),
      field("Budget per day ($)", "perDay", { type: "number", min: "0.01", step: "0.01" }, "all its workloads together, over any 24 hours"),
      field("Most hours", "hours", { type: "number", min: "0.5", step: "0.5" }, "per workload"),
      el("label", { class: "field" }, el("span", {}, "Client certificate"),
        el("select", { onchange: (e) => { d.certs = e.target.value; } },
          ...[["optional", "not needed"], ["required", "required"]].map(([v, t]) => el("option", { value: v, ...(d.certs === v ? { selected: true } : {}) }, t))),
        el("small", { class: "muted" }, "required: the application must also present a certificate the pool signed for the workload"))),
    el("div", { class: "row" },
      create,
      el("button", { onclick: () => { d.open = false; d.error = null; drawPrograms(); } }, "Cancel")));
}

async function drawPrograms() {
  const d = programDraft;
  const holder = d.holder;
  if (!holder || !holder.isConnected) return;
  let answer;
  try { answer = await api.provisioners(); }
  catch (error) { refill(holder, el("p", { class: "error" }, error.message)); return; }
  const provisioners = answer.provisioners || [];
  const status = state.status || {};
  const models = [...new Set([...(status.workload_models || []), ...(status.model_set || [])])];
  const usable = provisioners.filter((p) => p.usable);
  const gone = provisioners.filter((p) => !p.usable);
  const goneOpen = holder.querySelector("details.gone")?.open;
  refill(holder, ...[
    el("h2", {}, `Applications that create workloads (${usable.length})`),
    el("p", { class: "muted" }, "An application holding a provisioning key creates its own workloads through the SDK, within its grant.",
      answer.max_spend_per_day ? ` All of them together commit at most ${dollars(answer.max_spend_per_day)} a day.` : ""),
    d.error ? el("p", { class: "error", role: "status" }, d.error) : null,
    d.shown ? programKeyPanel(d, answer.pool_url || "") : null,
    usable.length ? programTable(usable, d) : el("p", { class: "muted" }, "None: only operators create workloads."),
    gone.length ? el("details", { class: "gone", ...(goneOpen ? { open: true } : {}) },
      el("summary", {}, `Revoked or expired (${gone.length})`), programTable(gone, d)) : null,
    d.open ? programForm(d, models) : el("button", { onclick: () => { d.open = true; drawPrograms(); } }, "New provisioning key…"),
  ].filter(Boolean));
}

screens.workloads = (status) => {
  const holder = el("div", {}, el("p", { class: "muted" }, "Loading workloads…"));
  workloadDraft.holder = holder;
  workloadDraft.formHolder = el("div", { class: "form-holder" });
  clearInterval(workloadDraft.timer);
  workloadDraft.timer = setInterval(() => {
    if (state.screen !== "workloads") { clearInterval(workloadDraft.timer); return; }
    // Not under the operator: a dialog open, focus in the table, or text being selected.
    if (document.querySelector("dialog[open]") || workloadDraft.holder?.contains(document.activeElement)
        || String(getSelection()).length) return;
    drawWorkloadTables();
  }, 5000);
  programDraft.holder = el("div", { class: "programs" });
  appKeysDraft.holder = el("div", { class: "app-keys" });
  setTimeout(() => { drawWorkloadTables(); drawWorkloadForm(); drawPrograms(); drawAppKeys(); }, 0);
  return [el("h1", {}, "Workloads"), keyPanel(), holder, workloadDraft.formHolder, appKeysDraft.holder, programDraft.holder];
};

// --- named app keys for the shared pool (D193) ---
//
// Several apps may share the shared workload; each with a key of its own is counted apart on the
// dashboards. A named key does exactly what the app key does — requests on the shared pool — and
// reaches nothing here. Shown once when made; only its hash is kept.

const appKeysDraft = { holder: null, name: "", shown: null, error: null };
const APP_NAME = /^[a-z0-9][a-z0-9_-]{0,39}$/;

function appKeyPanel(d) {
  const shown = d.shown;
  const c = shown.connection;
  const heading = el("h2", { tabindex: "-1" }, `Key for ${shown.app} — give the app these`);
  const panel = el("div", { class: "panel key-panel", "aria-live": "polite" },
    heading,
    el("p", {}, el("strong", {}, "The key is shown this once."),
      " Only its hash is kept. It reaches the shared pool as the app key does, and its requests are counted under ",
      el("strong", {}, shown.app), "."),
    el("div", { class: "kv" },
      el("div", { class: "k" }, "base_url"), el("div", { class: "row" }, el("code", {}, c.base_url), copyButton(c.base_url, "Copy", "Copy base URL")),
      el("div", { class: "k" }, "api_key"),
      el("div", { class: "row" }, el("code", { class: "secret" }, c.api_key), copyButton(c.api_key, "Copy", "Copy API key"))),
    el("div", { class: "row" },
      copyButton(`base_url: ${c.base_url}\napi_key: ${c.api_key}`, "Copy both for the app"),
      el("button", { onclick: async () => {
        if (await confirmAction({ title: "Put the key away?", body: "It will not be shown again. If it is lost, make a new key for the app.",
          okLabel: "I have saved it" })) {
          d.shown = null; drawAppKeys();
        }
      } }, "I have saved it")));
  if (!shown.focused) { shown.focused = true; setTimeout(() => heading.focus(), 0); }
  return panel;
}

async function makeAppKey(button, name) {
  const d = appKeysDraft;
  button.disabled = true;
  d.error = null;
  try {
    const made = await api.createAppKey(name);
    d.shown = { app: made.app, connection: made.connection };
    d.name = "";
  } catch (error) { d.error = error.message; }
  drawAppKeys();
}

function appRow(a, d) {
  const usable = a.keys.filter((k) => k.usable);
  const revoke = async (e, key) => {
    const ok = await confirmAction({
      title: key ? `Revoke one of ${a.app}'s keys?` : `Revoke every key of ${a.app}?`, okLabel: "Revoke",
      body: key ? `Key ${key.key_id}, made ${new Date(key.created_at * 1000).toLocaleString()}, is refused from the router's next look at the table — within seconds.`
        : `Its ${usable.length} key${usable.length === 1 ? "" : "s"} are refused within seconds. Its stats are kept.`,
    });
    if (!ok) return;
    e.target.disabled = true;
    try { await (key ? api.revokeAppKey(a.app, key.key_id) : api.revokeApp(a.app)); } catch (error) { d.error = error.message; }
    drawAppKeys();
  };
  return el("tr", {},
    el("th", { scope: "row" }, el("strong", {}, a.app), usable.length ? null : el("div", { class: "muted" }, "revoked")),
    el("td", {}, usable.length ? usable.map((k) => el("div", { class: "row tight-row" },
      el("span", { class: "mono" }, k.key_id), el("span", { class: "muted" }, `made ${new Date(k.created_at * 1000).toLocaleDateString()}`),
      usable.length > 1 ? el("button", { class: "small danger", "aria-label": `Revoke key ${k.key_id}`, onclick: (e) => revoke(e, k) }, "Revoke") : null))
      : el("span", { class: "muted" }, "none")),
    el("td", {}, el("div", { class: "row tight-row" },
      el("button", { class: "small", onclick: (e) => makeAppKey(e.target, a.app) }, usable.length ? "New key" : "New key (reinstate)"),
      el("a", { href: "#dashboards/apps" }, "Stats"),
      usable.length ? el("button", { class: "small danger", onclick: (e) => revoke(e, null) }, "Revoke…") : null)));
}

async function drawAppKeys() {
  const d = appKeysDraft;
  const holder = d.holder;
  if (!holder || !holder.isConnected) return;
  let answer;
  try { answer = await api.apps(); } catch (error) { refill(holder, el("p", { class: "error" }, error.message)); return; }
  const name = el("input", { type: "text", maxlength: "40", placeholder: "e.g. support-bot", value: d.name, "aria-describedby": "app-name-hint",
    oninput: (e) => { d.name = e.target.value; sync(); } });
  const create = el("button", { class: "primary" }, "Make key");
  const sync = () => {
    const taken = answer.apps.some((a) => a.app === d.name.trim());
    create.disabled = !APP_NAME.test(d.name.trim());
    create.textContent = taken ? "Add a key" : "Make key";
  };
  create.onclick = (e) => makeAppKey(e.target, d.name.trim());
  sync();
  refill(holder, ...[
    el("h2", {}, `Apps on the shared pool (${answer.apps.filter((a) => a.usable).length})`),
    el("p", { class: "muted" }, "Each app given its own key is counted on its own on the Dashboards. A named key does exactly what the app key does — requests on the shared pool — and never reaches this console. The configured app key still works, as the unnamed app."),
    d.error ? el("p", { class: "error", role: "status" }, d.error) : null,
    d.shown ? appKeyPanel(d) : null,
    answer.apps.length ? el("div", { class: "table-scroll" }, el("table", { class: "programs-table" },
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "App"), el("th", { scope: "col" }, "Keys"), el("th", { scope: "col" }, ""))),
      el("tbody", {}, answer.apps.map((a) => appRow(a, d)))))
      : el("p", { class: "muted" }, "None yet: every shared-pool request comes with the configured app key."),
    el("div", { class: "row" }, el("label", { class: "field" }, el("span", {}, "New app"), name,
      el("small", { id: "app-name-hint", class: "muted" }, "lower-case letters, digits, '-' and '_'")), create),
  ].filter(Boolean));
}

// What hosted APIs and rented bursts have cost (D165, D166): today and this month, in UTC days
// and months — the periods every budget is counted in — per workload and provider, against each
// budget. Read from the request log and the spend ledger: what was charged, not an estimate.
const spendingName = (workload) => workload === null || workload === undefined ? "shared (app keys)" : workload;

function budgetCell(spent, limit) {
  if (limit === null || limit === undefined) return el("td", { class: "num" }, money(spent));
  const share = limit > 0 ? Math.min(1, spent / limit) : 1;
  return el("td", { class: "num" }, `${money(spent)} of ${money(limit)}`,
    el("div", { class: `burn ${share >= 1 ? "bad" : share >= 0.8 ? "warn" : ""}` },
      el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
}

screens.spending = async () => {
  const s = await api.spending();
  const out = s.providers.filter((p) => p.out_of_funds);
  const budgetRows = [
    ...s.hosted.budgets.map((b) => ({ ...b, kind: "hosted APIs" })),
    ...s.rented_bursts.map((b) => ({ ...b, kind: `rented burst · ${b.hosts} of ${b.max_hosts} host(s)` })),
  ];
  return [
    el("h1", {}, "Spending"),
    el("p", { class: "muted" }, "What hosted APIs and rented bursts have cost, today and this month (UTC days and months, as every budget is counted). Hosted answers are charged from each answer's own token counts at the catalog's prices; rented bursts from the spend ledger. Rented hosts' leases are on the Leases screen."),
    out.length ? el("div", { class: "panel" }, el("h2", {}, "Out of money"),
      el("p", { class: "muted" }, "Their providers refused for money, so the router stopped sending to them. Top up the account at the provider, then say so here."),
      out.map((p) => el("div", { class: "row" }, el("span", { class: "mono" }, p.host_id), pill("out of money", "bad"),
        el("span", { class: "muted" }, `since ${clock(p.out_of_funds_at)}: ${p.out_of_funds}`), fundsRestoredButton(p.host_id)))) : null,
    el("div", { class: "row" },
      el("div", { class: "panel" }, el("div", { class: "muted" }, "Hosted APIs today"), el("h2", {}, money(s.hosted.today))),
      el("div", { class: "panel" }, el("div", { class: "muted" }, "Hosted APIs this month"), el("h2", {}, money(s.hosted.this_month)))),
    el("h2", {}, "Budgets"),
    budgetRows.length ? el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Workload"), el("th", {}, "Burst"), el("th", { class: "num" }, "Today"),
        el("th", { class: "num" }, "This month"), el("th", { class: "num" }, "Per answer"))),
      el("tbody", {}, budgetRows.map((b) => el("tr", {},
        el("td", { class: "mono" }, spendingName(b.workload)), el("td", {}, b.kind),
        budgetCell(b.today, b.per_day), budgetCell(b.this_month, b.per_month),
        el("td", { class: "num" }, b.per_request ? money(b.per_request) : "—")))))
      : el("p", { class: "muted" }, "No workload has a hosted or rented burst, and the shared workload has no pool.bursts.hosted."),
    el("h2", {}, "Hosted answers by workload and provider"),
    s.hosted.by.length ? el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Workload"), el("th", {}, "Provider"), el("th", { class: "num" }, "Answers today"),
        el("th", { class: "num" }, "Today"), el("th", { class: "num" }, "Answers this month"), el("th", { class: "num" }, "This month"))),
      el("tbody", {}, s.hosted.by.map((r) => el("tr", {},
        el("td", { class: "mono" }, spendingName(r.workload)), el("td", { class: "mono" }, r.provider || "—"),
        el("td", { class: "num" }, r.answers_today), el("td", { class: "num" }, money(r.today)),
        el("td", { class: "num" }, r.answers_this_month), el("td", { class: "num" }, money(r.this_month))))))
      : el("p", { class: "muted" }, "No hosted API has answered this month."),
  ];
};

// --- dashboards: the stats kept (D194, D196, D197) ---
//
// Read from `GET /pool/stats`, which the supervisor folds from the request log and the spend
// ledger into hourly rows. Charts are drawn here as plain SVG — no library, no other origin —
// each with a title, a legend, a tooltip per time slot and the same numbers as a table beside it.

const DASH_TABS = [
  { id: "apps", label: "Apps", by: "app",
    about: "Each workload, each named app key on the shared pool, and the shared pool's configured key: what it asked for, how it was answered, and what its hosted answers cost." },
  { id: "hosts", label: "Hosts & cost", by: "host",
    about: "Each machine and hosted API that served: requests, worker time, and what it cost — rented machines from the spend ledger, hosted APIs from each answer's own token counts." },
  { id: "providers", label: "Providers", by: "provider",
    about: "Your own machines, each rented provider account and each hosted API: spend over time, requests, errors, and refusals for money." },
  { id: "models", label: "Models", by: "model",
    about: "Each model apps asked for: requests, latency and tokens. Rented machines' cost is per machine, not per model, so it is in the totals only." },
  { id: "tags", label: "Tags", by: "tag",
    about: "What each app attributed its requests to, in the X-GPM-Tag it sent — one of its own customers, say: requests, tokens and hosted cost per tag. A tag is its app's own, so each is shown with its app; requests sent with none are its app's \"(no tag)\"." },
  { id: "cache", label: "Answer cache", by: "model",
    about: "Answers the pool gave again from what it kept for a session (D245) — no machine ran and nothing was paid — against those it could have kept and did not have yet. What a hit saved is an estimate: an answer of the same model, in the same range, on a machine." },
];
const DASH_RANGES = [["24h", "24 h"], ["7d", "7 d"], ["30d", "30 d"]];
const dash = { range: "24h" };
const SERIES_SHOWN = 6;

const count = (n) => (n === null || n === undefined ? "—" : Number(n).toLocaleString());
const millis = (n) => (n === null || n === undefined ? "—" : n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)} s` : `${Math.round(n)} ms`);
const share = (part, whole) => (whole ? `${((100 * part) / whole).toFixed(part && part < whole / 100 ? 2 : 1)}%` : "—");
const usd = (n) => (n === null || n === undefined ? "—"
  : Math.abs(n) >= 100 ? `$${Number(n).toFixed(0)}` : `$${Number(n).toFixed(n && Math.abs(n) < 0.1 ? 4 : 2)}`);

function slotLabel(t, bucket, long = false) {
  const d = new Date(t * 1000);
  if (bucket === "day") return d.toLocaleDateString([], { month: "short", day: "numeric", ...(long ? { weekday: "short" } : {}) });
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return long || dash.range !== "24h" ? `${d.toLocaleDateString([], { weekday: "short", day: "numeric" })} ${time}` : time;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    node.setAttribute(key, value);
  }
  return fill(node, ...children);
}

// A round number at or above the largest value, for the top of the axis.
function niceTop(max) {
  if (!(max > 0)) return 1;
  const step = 10 ** Math.floor(Math.log10(max));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * step >= max) return m * step;
  return 10 * step;
}

// The few series with the most of `metric` keep a colour each; the rest fold into one "others".
// A series' colour follows its name, not its rank, so a narrower view does not repaint it.
function topSeries(stats, metric) {
  const ranked = [...stats.series].filter((s) => (s.totals[metric] || 0) > 0)
    .sort((a, b) => (b.totals[metric] || 0) - (a.totals[metric] || 0));
  const shown = ranked.slice(0, ranked.length > SERIES_SHOWN ? SERIES_SHOWN - 1 : SERIES_SHOWN);
  const rest = ranked.slice(shown.length);
  const names = stats.series.map((s) => s.label).sort();
  const lines = shown.map((s) => ({ label: s.label, slot: (names.indexOf(s.label) % 8) + 1,
    values: s.points.map((p) => p[metric] || 0) }));
  if (rest.length) {
    lines.push({ label: `${rest.length} other${rest.length === 1 ? "" : "s"}`, slot: 0,
      values: stats.buckets.map((_, i) => rest.reduce((n, s) => n + (s.points[i][metric] || 0), 0)) });
  }
  return lines;
}

let chartCount = 0;
// A line chart over the time slots: one axis, from zero; a legend; a tooltip per slot naming every
// series' value there; and a table of the same numbers, folded away beneath it.
function lineChart({ title, stats, lines, format }) {
  const id = `chart-${++chartCount}`;
  const width = Math.max(280, Math.min(window.innerWidth, 1400) - 72);
  const height = width < 520 ? 180 : 220;
  const pad = { left: 56, right: 12, top: 12, bottom: 26 };
  const plotW = width - pad.left - pad.right, plotH = height - pad.top - pad.bottom;
  const n = stats.buckets.length;
  const top = niceTop(Math.max(0, ...lines.flatMap((l) => l.values)));
  const x = (i) => pad.left + (n <= 1 ? plotW / 2 : (i * plotW) / (n - 1));
  const y = (v) => pad.top + plotH - (v / top) * plotH;
  const grid = [0, 0.5, 1].map((f) => svg("g", { class: "grid" },
    svg("line", { x1: pad.left, x2: width - pad.right, y1: y(top * f), y2: y(top * f) }),
    svg("text", { x: pad.left - 6, y: y(top * f) + 4, "text-anchor": "end" }, format(top * f))));
  const ticks = [...new Set([0, Math.floor((n - 1) / 2), n - 1])].filter((i) => i >= 0).map((i) =>
    svg("text", { class: "tick", x: x(i), y: height - 8, "text-anchor": i === 0 ? "start" : i === n - 1 ? "end" : "middle" },
      slotLabel(stats.buckets[i], stats.bucket)));
  const paths = lines.map((line) => svg("path", {
    class: `series s${line.slot}`,
    d: line.values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" "),
  }));
  const dots = n <= 48 ? lines.flatMap((line) => line.values.map((v, i) => (v > 0
    ? svg("circle", { class: `dot s${line.slot}`, cx: x(i).toFixed(1), cy: y(v).toFixed(1), r: 3 }) : null))) : [];
  const half = n <= 1 ? plotW / 2 : plotW / (n - 1) / 2;
  const hover = stats.buckets.map((t, i) => {
    const left = Math.max(pad.left, x(i) - half), right = Math.min(width - pad.right, x(i) + half);
    return svg("rect", { class: "slot", x: left.toFixed(1), y: pad.top, width: Math.max(1, right - left).toFixed(1), height: plotH },
      svg("title", {}, [slotLabel(t, stats.bucket, true), ...lines.map((l) => `${l.label}: ${format(l.values[i])}`)].join("\n")));
  });
  const total = lines.reduce((sum, l) => sum + l.values.reduce((a, b) => a + b, 0), 0);
  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img",
    "aria-labelledby": `${id}-title ${id}-desc` },
  svg("title", { id: `${id}-title` }, title),
  svg("desc", { id: `${id}-desc` }, `${lines.length} series over ${n} ${stats.bucket === "day" ? "days" : "hours"}: `
    + `${lines.map((l) => l.label).join(", ")}. The same numbers are in the table beneath.`),
  ...grid, ...paths, ...dots, ...hover, ...ticks);
  const legend = el("ul", { class: "legend" }, lines.map((l) =>
    el("li", {}, el("span", { class: `swatch s${l.slot}`, "aria-hidden": "true" }), l.label)));
  const table = el("details", { class: "chart-table" }, el("summary", {}, "As a table"),
    el("div", { class: "table-scroll" }, el("table", {},
      el("caption", { class: "muted" }, title),
      el("thead", {}, el("tr", {}, el("th", { scope: "col" }, stats.bucket === "day" ? "Day" : "Hour"),
        lines.map((l) => el("th", { class: "num", scope: "col" }, l.label)))),
      el("tbody", {}, stats.buckets.map((t, i) => el("tr", {},
        el("th", { scope: "row", class: "mono" }, slotLabel(t, stats.bucket, true)),
        lines.map((l) => el("td", { class: "num" }, format(l.values[i])))))))));
  return el("figure", { class: "panel chart-panel" },
    el("figcaption", {}, el("h2", {}, title)),
    total > 0 ? [chart, legend, table] : el("p", { class: "muted" }, "Nothing in this range."));
}

function tile(label, value, note) {
  return el("div", { class: "panel tile" }, el("div", { class: "muted" }, label), el("div", { class: "stat" }, value),
    note ? el("div", { class: "muted small-text" }, note) : null);
}

function dashTiles(stats, tab) {
  const t = stats.totals;
  if (tab === "cache") {
    return el("div", { class: "tiles" },
      tile("Hits", count(t.cache_hits), "given from what was kept"),
      tile("Misses", count(t.cache_misses), "answered by a machine, not yet kept"),
      tile("Hit rate", t.cache_hit_rate === null || t.cache_hit_rate === undefined ? "—" : `${(100 * t.cache_hit_rate).toFixed(1)}%`,
        "of the requests that could be kept"),
      tile("Machine time saved", t.cache_saved_s === null ? "—" : millis(1000 * t.cache_saved_s), "estimated"),
      tile("Cost saved", usd(t.cache_saved_usd), "estimated · hosted APIs"));
  }
  return el("div", { class: "tiles" },
    tile("Requests", count(t.requests), `${count(t.ok)} answered`),
    tile("Errors", count(t.errors), `${share(t.errors, t.requests)} · ${count(t.status_5xx)} 5xx, ${count(t.status_4xx)} 4xx`),
    tile("Latency p95", millis(t.p95_ms), `p50 ${millis(t.p50_ms)}`),
    tile("Tokens out", count(t.tokens_out), `${count(t.tokens_in)} in`),
    tile("Cost", usd(t.cost_usd), `${usd(t.hosted_usd)} hosted · ${usd(t.rented_usd)} rented`));
}

const dashHours = () => ({ "24h": 24, "7d": 168, "30d": 720 }[dash.range] || 24);
const perThousand = (cost, tokens) => (tokens > 0 && cost > 0 ? usd((1000 * cost) / tokens) : "—");
const errorsCell = (s) => `${count(s.totals.errors)} (${share(s.totals.errors, s.totals.requests)})`;
const DASH_COLUMNS = {
  apps: [
    ["App", (s) => el("span", {}, el("strong", {}, s.label), " ", el("span", { class: "muted" }, s.type || ""))],
    ["Requests", (s) => count(s.totals.requests)], ["Errors", errorsCell],
    ["p50", (s) => millis(s.totals.p50_ms)], ["p95", (s) => millis(s.totals.p95_ms)],
    ["Tokens in", (s) => count(s.totals.tokens_in)], ["Tokens out", (s) => count(s.totals.tokens_out)],
    ["Hosted cost", (s) => usd(s.totals.hosted_usd)], ["Rented cost", (s) => usd(s.totals.rented_usd)]],
  hosts: [
    ["Host", (s) => el("span", {}, s.key.host ? hostLink(s.key.host) : s.label, " ",
      el("span", { class: "muted" }, [s.type, s.key.provider].filter(Boolean).join(" · ")))],
    ["Requests", (s) => count(s.totals.requests)], ["Errors", errorsCell], ["p95", (s) => millis(s.totals.p95_ms)],
    ["Busy worker-hours", (s) => (s.totals.busy_s / 3600).toFixed(2)], ["Tokens out", (s) => count(s.totals.tokens_out)],
    ["Cost", (s) => usd(s.totals.cost_usd)], ["Per hour", (s) => usd(s.totals.cost_usd / dashHours())],
    ["Per 1k tokens out", (s) => perThousand(s.totals.cost_usd, s.totals.tokens_out)],
    ["Per request", (s) => (s.totals.requests && s.totals.cost_usd ? usd(s.totals.cost_usd / s.totals.requests) : "—")]],
  providers: [
    ["Provider", (s) => s.label], ["Requests", (s) => count(s.totals.requests)], ["Errors", errorsCell],
    ["Refused for money", (s) => (s.totals.out_of_funds ? el("span", { class: "warn-text" }, count(s.totals.out_of_funds)) : "0")],
    ["p95", (s) => millis(s.totals.p95_ms)], ["Hosted", (s) => usd(s.totals.hosted_usd)], ["Rented", (s) => usd(s.totals.rented_usd)],
    ["Per 1k tokens out", (s) => perThousand(s.totals.cost_usd, s.totals.tokens_out)]],
  cache: [
    ["Model", (s) => el("span", { class: "mono" }, s.label)],
    ["Hits", (s) => count(s.totals.cache_hits)], ["Misses", (s) => count(s.totals.cache_misses)],
    ["Hit rate", (s) => (s.totals.cache_hit_rate === null || s.totals.cache_hit_rate === undefined ? "—"
      : `${(100 * s.totals.cache_hit_rate).toFixed(1)}%`)],
    ["Machine time saved (est.)", (s) => (s.totals.cache_saved_s === null ? "—" : millis(1000 * s.totals.cache_saved_s))],
    ["Cost saved (est.)", (s) => usd(s.totals.cache_saved_usd)],
    ["Requests in all", (s) => count(s.totals.requests)]],
  tags: [
    ["Tag", (s) => el("span", {}, el("strong", { class: "mono" }, s.key.tag ?? "(no tag)"), " ",
      el("span", { class: "muted" }, s.key.workload || s.key.app || "shared pool (configured app key)"))],
    ["Requests", (s) => count(s.totals.requests)], ["Errors", errorsCell],
    ["Tokens in", (s) => count(s.totals.tokens_in)], ["Tokens out", (s) => count(s.totals.tokens_out)],
    ["Hosted cost", (s) => usd(s.totals.hosted_usd)]],
  models: [
    ["Model", (s) => el("span", { class: "mono" }, s.label)], ["Requests", (s) => count(s.totals.requests)], ["Errors", errorsCell],
    ["p50", (s) => millis(s.totals.p50_ms)], ["p95", (s) => millis(s.totals.p95_ms)],
    ["Tokens in", (s) => count(s.totals.tokens_in)], ["Tokens out", (s) => count(s.totals.tokens_out)],
    ["Hosted cost", (s) => usd(s.totals.hosted_usd)]],
};

function dashTable(tab, stats) {
  const columns = DASH_COLUMNS[tab];
  if (!stats.series.length) return el("p", { class: "muted" }, "Nothing was asked of the pool in this range.");
  return el("div", { class: "table-scroll" }, el("table", { class: "dash-table" },
    el("thead", {}, el("tr", {}, columns.map(([h], i) => el("th", { scope: "col", ...(i ? { class: "num" } : {}) }, h)))),
    el("tbody", {}, stats.series.map((s) => el("tr", {}, columns.map(([, cell], i) =>
      el(i ? "td" : "th", i ? { class: "num" } : { scope: "row" }, cell(s))))))));
}

function dashCharts(tab, stats) {
  const per = stats.bucket === "day" ? "day" : "hour";
  const chart = (title, metric, format) => lineChart({ title, stats, lines: topSeries(stats, metric), format });
  if (tab === "apps") {
    return [chart(`Requests per ${per}, by app`, "requests", count), chart(`Errors per ${per}, by app`, "errors", count),
      chart(`Cost per ${per}, by app`, "cost_usd", usd)];
  }
  if (tab === "hosts") return [chart(`Cost per ${per}, by host`, "cost_usd", usd), chart(`Requests per ${per}, by host`, "requests", count)];
  if (tab === "providers") {
    return [chart(`Spend per ${per}, by provider`, "cost_usd", usd), chart(`Requests per ${per}, by provider`, "requests", count),
      chart(`Refused for money, per ${per}`, "out_of_funds", count)];
  }
  if (tab === "tags") {
    return [chart(`Requests per ${per}, by tag`, "requests", count), chart(`Hosted cost per ${per}, by tag`, "hosted_usd", usd)];
  }
  if (tab === "cache") {
    return [chart(`Hits per ${per}, by model`, "cache_hits", count), chart(`Misses per ${per}, by model`, "cache_misses", count)];
  }
  return [chart(`Requests per ${per}, by model`, "requests", count), chart(`p95 latency per ${per}, by model`, "p95_ms", millis)];
}

screens.dashboards = async () => {
  const tab = DASH_TABS.find((t) => t.id === (state.sub || "apps")) || DASH_TABS[0];
  const range = dash.range;
  const stats = await api.stats({ range, bucket: range === "30d" ? "day" : "hour", by: tab.by });
  const each = { apps: "Each app", hosts: "Each host", providers: "Each provider", models: "Each model", tags: "Each tag",
    cache: "Each model" }[tab.id];
  // On the cache's tab, the table has only the models whose requests it could keep; the charts keep
  // every series, so a model has the colour it has on every other tab.
  const cacheEmpty = tab.id === "cache" && !(stats.totals.cache_hits || stats.totals.cache_misses);
  const tableOf = tab.id === "cache"
    ? { ...stats, series: stats.series.filter((s) => s.totals.cache_hits || s.totals.cache_misses) } : stats;
  return [
    el("h1", {}, "Dashboards"),
    el("nav", { class: "tabs", "aria-label": "Dashboards" }, DASH_TABS.map((t) => el("a", {
      href: `#dashboards/${t.id}`, ...(t.id === tab.id ? { class: "active", "aria-current": "page" } : {}) }, t.label))),
    el("p", { class: "muted tab-about" }, tab.about),
    el("div", { class: "row chips", role: "group", "aria-label": "Range" },
      DASH_RANGES.map(([value, label]) => el("button", {
        class: `chip ${value === range ? "on" : ""}`, "aria-pressed": value === range ? "true" : "false",
        onclick: () => { dash.range = value; render(); } }, label)),
      el("button", { class: "small", onclick: () => render() }, "Refresh"),
      el("span", { class: "muted small-text" }, stats.folded_to ? `counted up to ${clock(stats.folded_to)}` : "nothing counted yet")),
    dashTiles(stats, tab.id),
    cacheEmpty
      ? el("p", { class: "muted" }, "No request in this range was one the pool could keep: the answer cache is off "
        + "(pool.answer_cache in the configuration), or no app named a session (X-GPM-Session) on a kind it keeps.") : null,
    el("div", { class: "charts" }, dashCharts(tab.id, stats)),
    el("h2", {}, each),
    cacheEmpty ? null : dashTable(tab.id, tableOf),
    stats.notes.length ? el("ul", { class: "muted small-text" }, stats.notes.map((n) => el("li", {}, n))) : null,
    el("p", { class: "muted small-text" },
      `Kept: each request ${stats.retention.keep_requests_days ?? "for ever"} days, the hourly stats `
      + `${stats.retention.keep_rollups_days ?? "for ever"} days (stats in the configuration). Latency percentiles are read from `
      + "fixed buckets, so each is within its bucket's width of the true value. Rented cost is the higher of the pool's estimate "
      + "and the provider's figure, as caps count it. Named app keys are made on the Workloads screen."
      + (tab.id === "cache" ? " Answers an app's own SDK gave from its machine's files (cache_dir) never reach the pool and are not counted here." : "")),
  ];
};

screens.decisions = async () => {
  const { events } = await api.events(200);
  return [
    el("h1", {}, "Decisions"),
    el("p", { class: "muted" }, "Every decision the pool made, with the numbers that produced it. Click a row to expand."),
    el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "When"), el("th", {}, "Kind"), el("th", {}, "Host"), el("th", {}, "Summary"))),
      el("tbody", {}, events.flatMap((event) => {
        const detail = el("tr", { class: "detail", hidden: true },
          el("td", { colspan: "4" }, el("pre", {}, JSON.stringify(event.numbers, null, 2))));
        const row = el("tr", { class: "expandable", onclick: () => { detail.hidden = !detail.hidden; } },
          el("td", { class: "muted mono" }, clock(event.ts)),
          el("td", {}, pill(event.kind)),
          el("td", { class: "mono muted" }, event.host_id || "—"),
          el("td", {}, event.summary));
        return [row, detail];
      }))),
  ];
};

screens.config = async () => {
  const current = await api.getConfig();
  state.config = current;
  const editor = el("textarea", { class: "mono", spellcheck: "false" }, current.text);
  const output = el("div", {});
  const applyButton = el("button", { class: "primary", disabled: true }, "Apply");
  let plannedText = null;

  const showPlan = async (button) => {
    const label = button.textContent; button.disabled = true; button.textContent = "planning…";
    try {
      const plan = await api.planConfig(editor.value);
      plannedText = editor.value;
      applyButton.disabled = plan.errors.length > 0;
      // What the file will not do as meant, whether or not this change made it so (D317) — said
      // once: a warning this change causes is already among its lines.
      const warnings = (plan.warnings || []).filter((w) => !plan.changes.some((c) => c.detail === w));
      refill(output,
        plan.errors.length
          ? el("div", { class: "panel" }, el("h2", { class: "error" }, "Will not load"), el("pre", { class: "error" }, plan.errors.join("\n")))
          : el("div", { class: "panel" },
              el("h2", {}, plan.changes.length ? "What this change would cause, now" : "No change"),
              plan.changes.length
                ? el("ul", {}, plan.changes.map((change) => el("li", {},
                    change.detail,
                    change.requires_retype ? el("span", { class: "pill warn" }, " must be retyped ") : null,
                    change.needs_restart ? el("span", { class: "pill warn" }, ` needs a ${change.restarts || "router"} restart `) : null,
                    change.refused ? el("div", { class: "error" }, `Refused: ${change.refused}`) : null)))
                : el("p", { class: "muted" }, "The file parses to the same configuration."),
              ...warnings.map((warning) => el("p", { class: "warn-text" }, warning)))
      );
    } catch (error) {
      refill(output, el("p", { class: "error" }, error.message));
    } finally { button.disabled = false; button.textContent = label; }
  };

  applyButton.onclick = async (e) => {
    const plan = await api.planConfig(editor.value);
    const loosening = plan.changes.filter((c) => c.requires_retype);
    // Turning containers on is asked first: what is typed for it is the pool's name (D180).
    const asked = loosening.find((c) => c.kind === "containers_enabled") || loosening[0];
    if (loosening.length) {
      const ok = await confirmAction({
        title: "This loosens a limit",
        body: el("div", {}, loosening.map((c) => el("p", {}, c.detail))),
        retype: asked.value,
      });
      if (!ok) return;
    }
    run(e.target, async () => {
      await api.applyConfig(editor.value, current.version, asked ? asked.value : undefined);
      await render();
    });
  };

  const history = await api.configHistory().catch(() => ({ versions: [] }));
  return [
    el("h1", {}, "Configuration"),
    el("p", { class: "muted" }, "The file is the one source of truth. Nothing is applied blind: validate, then plan, then apply. Changing configuration never spends money."),
    el("div", { class: "row" }, el("span", { class: "muted mono" }, `version ${current.version.slice(0, 12)} · ${current.path}`)),
    editor,
    el("div", { class: "row" },
      el("button", { onclick: async (e) => {
        const button = e.target; const label = button.textContent; button.disabled = true;
        try {
          const result = await api.validateConfig(editor.value);
          // Valid, and what will not work as meant said beside it (D317): a warning, never a refusal.
          refill(output, result.ok
            ? el("div", {}, el("p", { class: "ok" }, "Valid."),
              ...(result.warnings || []).map((warning) => el("p", { class: "warn-text" }, warning)))
            : el("pre", { class: "error" }, result.errors.join("\n")));
        } finally { button.disabled = false; button.textContent = label; }
      } }, "Validate"),
      el("button", { onclick: (e) => showPlan(e.target) }, "Plan"),
      applyButton),
    output,
    el("h2", {}, "History"),
    (history.versions || []).length
      ? el("table", {},
          el("thead", {}, el("tr", {}, el("th", {}, "Applied"), el("th", {}, "Version"), el("th", {}, ""))),
          el("tbody", {}, history.versions.map((version) => el("tr", {},
            el("td", { class: "muted" }, new Date(version.applied_at * 1000).toLocaleString()),
            el("td", { class: "mono" }, version.version.slice(0, 12)),
            el("td", {}, el("button", { class: "small", onclick: (e) => run(e.target, async () => {
              try {
                await api.rollbackConfig(version.version);
              } catch (error) {
                // A version that turns containers on asks for the pool's name, as any other way does (D180).
                const asked = error.code === "not_confirmed" && (error.changes || []).find((c) => c.requires_retype);
                if (!asked) throw error;
                const ok = await confirmAction({ title: "This turns containers on", body: asked.detail, retype: asked.value });
                if (!ok) return;
                await api.rollbackConfig(version.version, asked.value);
              }
              await render();
            }) }, "Roll back"))))))
      : el("p", { class: "muted" }, "No applied versions yet."),
  ];
};

// --- voices apps registered (S24, D253 to D255) ---
//
// What the operator may know of a voice: whose it is, how long and how large, when it came, and
// that its app attested the speaker's consent — never its name or its sample, which are sealed
// under the key that registered it. The operator may remove any; its row stays, saying who
// attested what and when.

const voicesView = { removed: false };

// Whose a voice is, in words: a named app key's app, the configured app key, or a workload's keys.
function voiceOwner(voice) {
  if (voice.app) return voice.app;
  return voice.workload ? "the workload's keys" : "the configured app key";
}
const voiceSize = (bytes) => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round((bytes || 0) / 1e3))} KB`);
const VOICE_GONE = { app: "by its app", operator: "by the operator", key_revoked: "with its key", not_kept: "never kept" };

function voicesSettings(settings, usage) {
  const who = [settings.shared ? "the shared pool's app keys" : null, ...(settings.workloads || []).map((w) => `workload ${w}`)].filter(Boolean);
  return el("div", { class: "panel" },
    el("p", {}, !settings.enabled ? "Registering is off on this pool (pool.voices.enabled): apps can still list and delete what they registered."
      : who.length ? `Registering is on for ${who.join(", ")}.` : "Registering is on, but for no key yet: name the shared pool or a workload (pool.voices)."),
    el("p", { class: "muted small-text" },
      `${usage.voices} voice(s) kept, ${voiceSize(usage.bytes)} of ${settings.max_mb} MB. Each app keeps at most ${settings.max_per_app} `
      + `voices and ${settings.max_mb_per_app} MB, and registers at most ${settings.max_registrations_per_day} a day; `
      + `a sample is at most ${settings.max_sample_mb} MB. Settings are in the configuration (pool.voices).`),
    el("p", { class: "muted small-text" }, voicesSentWithSpeech(settings, usage)));
}

// Samples apps send with each speech request instead (D319): a switch of their own, apart from
// registering's, for the same keys; kept nowhere — only how many each app sent today is counted.
function voicesSentWithSpeech(settings, usage) {
  if (!settings.inline_samples) return "Samples sent with speech requests are off (pool.voices.inline_samples).";
  const who = [settings.shared ? "the shared pool's app keys" : null, ...(settings.workloads || []).map((w) => `workload ${w}`)].filter(Boolean);
  if (!who.length) return "Samples sent with speech requests are on, but for no key yet: name the shared pool or a workload (pool.voices).";
  const today = (usage.inline_today || []).map((row) => `${row.app || (row.workload ? `workload ${row.workload}` : "the configured app key")} ${row.requests}`);
  return `Samples sent with speech requests are on for ${who.join(", ")}, and kept nowhere; each app sends at most ${settings.max_inline_per_day} a day (UTC). `
    + (today.length ? `Today: ${today.join(", ")}.` : "None sent today.");
}

screens.voices = async () => {
  const listed = await api.voices(voicesView.removed);
  const voices = listed.voices || [];
  const showGone = voicesView.removed;
  const remove = (voice) => async (event) => {
    const ok = await confirmAction({
      title: `Remove voice ${voice.id}?`,
      body: `Its sample is deleted now, for ${voiceOwner(voice)} too: its app can no longer speak in it, nor see it in its list. `
        + "Its row stays, saying who attested consent and when.",
      okLabel: "Remove",
    });
    if (ok) run(event.target, () => api.removeVoice(voice.id));
  };
  return [
    el("h1", {}, "Voices"),
    el("p", { class: "muted" },
      "Voices apps registered to be spoken in, each with its app's statement that the speaker agreed. A voice is sealed under the key "
      + "that registered it, so neither its name nor its sample can be read here — only whose it is, its size and when it came. "
      + "Revoking a key, a workload's key passing its time or its workload ending removes its voices."),
    voicesSettings(listed.settings || {}, listed.usage || { voices: 0, bytes: 0 }),
    el("label", { class: "remember" },
      el("input", { type: "checkbox", checked: showGone || undefined,
        onchange: (event) => { voicesView.removed = event.target.checked; render(); } }),
      el("span", {}, "Show voices removed too")),
    voices.length ? el("table", { "data-voices": "" },
      el("thead", {}, el("tr", {}, ["Voice", "App", "Workload", "Length", "Size", "Format", "Consent", "Registered",
        ...(showGone ? ["Removed"] : []), ""].map((h) => el("th", {}, h)))),
      el("tbody", {}, voices.map((voice) => el("tr", { "data-voice": voice.id },
        el("td", { class: "mono" }, voice.id),
        el("td", {}, voiceOwner(voice)),
        el("td", {}, voice.workload || el("span", { class: "muted" }, "shared")),
        el("td", { class: "numbers" }, `${Number(voice.seconds || 0).toFixed(1)} s`),
        el("td", { class: "numbers" }, voiceSize(voice.bytes)),
        el("td", {}, voice.format),
        el("td", {}, pill(voice.consent, voice.consent === "attested" ? "ok" : "warn")),
        el("td", { class: "muted" }, shortWhen(voice.created_at)),
        showGone ? el("td", { class: "muted" }, voice.deleted_at ? `${shortWhen(voice.deleted_at)} ${VOICE_GONE[voice.deleted_why] || voice.deleted_why || ""}` : "—") : null,
        el("td", {}, voice.deleted_at ? null : el("button", { class: "small danger", onclick: remove(voice) }, "Remove"))))))
      : el("p", { class: "muted" }, showGone ? "No voice was ever registered on this pool." : "No voice is kept on this pool."),
  ];
};

// --- video jobs and the clips kept for them (S25, D259, D325) ---
//
// What the operator may know of a job: whose it is, the length and size it asked for, where it ran
// and how far it got, how often it was tried, why it failed, and what its clip takes in the store
// and until when — never its prompt, its pictures or its clip, which is sealed to the key that
// started it, nor an engine's own words on a failure (they may repeat the prompt). The operator may
// remove any: one running is stopped at its runner's next look.

const VIDEO_STATES = { queued: ["queued", "warn"], in_progress: ["in progress", "warn"], completed: ["completed", "ok"], failed: ["failed", "bad"] };

// Whose a job is, in words: a named app key's app, or the configured app key — jobs are started
// with app keys alone in this release.
const videoOwner = (job) => job.app || "the configured app key";

// Bytes in words, nothing as nothing.
const videoBytes = (bytes) => (!bytes ? "0 MB" : bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB`
  : bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`);

// A span of seconds in words: "40 s", "12 min", "3.5 h".
function videoSpan(seconds) {
  if (!(seconds >= 0)) return "—";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${Number((seconds / 3600).toFixed(1))} h`;
}

function videoStore(store, settings, jobs) {
  const used = store.max_bytes ? Math.min(1, store.bytes / store.max_bytes) : 0;
  const counts = {};
  for (const job of jobs) counts[job.status] = (counts[job.status] || 0) + 1;
  const said = Object.keys(VIDEO_STATES).filter((state) => counts[state]).map((state) => `${counts[state]} ${VIDEO_STATES[state][0]}`);
  return el("div", { class: "panel", "data-video-store": "" },
    el("p", {}, `The store holds ${videoBytes(store.bytes)} of clips, of ${videoBytes(store.max_bytes)} (${(used * 100).toFixed(1)}%). `
      + (said.length ? `Jobs: ${said.join(", ")}.` : "No job is kept.")),
    el("div", { class: `burn${used >= 0.9 ? " bad" : used >= 0.7 ? " warn" : ""}` }, el("div", { style: `width:${(used * 100).toFixed(1)}%` })),
    el("p", { class: "muted small-text" },
      `A finished job and its clip are kept ${videoSpan(settings.keep_s)} from when it finished, fetched or not; a job lost with its machine `
      + `is run again, up to ${settings.max_attempts} times in all, and waits at most ${videoSpan(settings.max_queued_s)} for a machine — a workload's job, as long as its workload runs. `
      + `Each key has at most ${settings.max_jobs_per_key} jobs queued or running and ${settings.max_clips_per_key} clips kept, each workload ${settings.max_jobs_per_workload} and ${settings.max_clips_per_workload}; a clip is at most `
      + `${settings.max_clip_mb} MB, and a router runs at most ${settings.max_running} jobs at once. Once the store is full, new jobs are refused: `
      + "nothing kept is removed to make room. Settings are in the configuration (pool.videos)."));
}

// Where a job is, in words, by its state: how long it has waited, run, or took.
function videoWhere(job, now) {
  if (job.status === "queued") return job.claimed ? `waiting for a worker, ${videoSpan(now - job.created_at)}` : `in the queue, ${videoSpan(now - job.created_at)}`;
  if (job.status === "in_progress") return `running ${videoSpan(now - (job.started_at || job.created_at))}`;
  return job.started_at && job.finished_at ? `ran ${videoSpan(job.finished_at - job.started_at)}` : "never ran";
}

screens.videos = async () => {
  const listed = await api.videos();
  const jobs = listed.jobs || [];
  const settings = listed.settings || {};
  const now = Date.now() / 1000;
  const remove = (job) => async (event) => {
    const active = job.status === "queued" || job.status === "in_progress";
    const ok = await confirmAction({
      title: `Remove video job ${job.id}?`,
      body: active ? `It is ${VIDEO_STATES[job.status][0]}: it is stopped — its machine stops between steps — and never run again. `
          + `For ${videoOwner(job)} it is gone, as if it never was.`
        : job.status === "completed" ? `Its clip is deleted now, for ${videoOwner(job)} too: it can no longer be fetched.`
        : `Its record goes now: ${videoOwner(job)} can no longer read why it failed.`,
      okLabel: "Remove",
    });
    if (ok) run(event.target, () => api.removeVideo(job.id));
  };
  return [
    el("h1", {}, "Videos"),
    el("p", { class: "muted" },
      "Video jobs apps started on /v1/videos, and the clips kept for them. A clip is sealed to the key that started its job, so "
      + "neither it nor what was asked can be read here — only whose job it is, the length and size it asked for, where it ran, "
      + "how far it got and what it takes in the store."),
    videoStore(listed.store || { bytes: 0, max_bytes: 0 }, settings, jobs),
    jobs.length ? el("table", { "data-videos": "" },
      el("thead", {}, el("tr", {}, ["Job", "App", "Model", "State", "Asked", "Host", "When", "Attempts", "Clip", "Kept until", ""]
        .map((h) => el("th", {}, h)))),
      el("tbody", {}, jobs.map((job) => {
        const [words, kind] = VIDEO_STATES[job.status] || [job.status, "warn"];
        const error = job.error_code ? `${job.error_code}${job.error_message ? `: ${job.error_message}` : ""}` : null;
        return el("tr", { "data-video": job.id },
          el("td", { class: "mono" }, job.id),
          el("td", {}, videoOwner(job)),
          el("td", {}, job.model, job.served_model && job.served_model !== job.model ? el("div", { class: "muted small-text mono" }, job.served_model) : null),
          el("td", {}, pill(words, kind),
            job.status === "in_progress" ? el("div", { class: "numbers" }, `${job.progress || 0}%`,
              el("div", { class: "burn" }, el("div", { style: `width:${Math.min(100, job.progress || 0)}%` }))) : null,
            error ? el("div", { class: "error small-text" }, error) : null),
          el("td", { class: "numbers" }, `${job.seconds} s · ${job.size}`),
          el("td", {}, job.host_id ? hostLink(job.host_id) : el("span", { class: "muted" }, "—")),
          el("td", { class: "muted" }, `asked ${shortWhen(job.created_at)}`, el("div", { class: "small-text" }, videoWhere(job, now))),
          el("td", { class: "numbers" }, `${job.attempts} of ${settings.max_attempts ?? "—"}`),
          el("td", { class: "numbers" }, job.clip_bytes ? videoBytes(job.clip_bytes) : "—"),
          el("td", { class: "muted" }, job.expires_at ? shortWhen(job.expires_at) : "—"),
          el("td", {}, el("button", { class: "small danger", onclick: remove(job) }, "Remove")));
      })))
      : el("p", { class: "muted" }, "No video job is kept on this pool."),
  ];
};

// --- try a model (D241) ---
//
// An app's request, sent from this page straight to the router with an app key typed here: what
// an app would get, shown as what it is — a picture, a sound or text — by what the answer says of
// itself (its content type, and what its JSON carries). The app key is held in this page's memory
// only: never stored, never sent to the control API, gone on a reload or Sign out. The admin key
// never goes to the router.

const tryDraft = { key: "", node: null, drawnFor: null, model: null, kind: null, asking: null, urls: [] };

// What each kind of request is asked with, and on which path.
const TRY_KINDS = {
  chat: { label: "Chat", path: "/v1/chat/completions" },
  image: { label: "Make a picture", path: "/v1/images/generations" },
  video: { label: "Make a video", path: "/v1/videos" },
  transcribe: { label: "Transcribe a recording", path: "/v1/audio/transcriptions" },
  speech: { label: "Speak text", path: "/v1/audio/speech" },
  sound: { label: "Make a sound", path: "/v1/audio/generations" },
  enhance: { label: "Clean a recording", path: "/v1/audio/enhancements" },
  predict: { label: "Predict (a trained model's own inputs)", path: "/v1/predict" },
  embed: { label: "Embeddings", path: "/v1/embeddings" },
  rerank: { label: "Rank documents", path: "/v1/rerank" },
};

// What a model can be asked, from its builds in the catalog; one the catalog does not list is
// chat and embeddings, as the router reads it.
function tryKindsOf(status, model) {
  const builds = (status.catalog || {})[model];
  const kinds = builds ? [...new Set(builds.flatMap((build) => build.kinds || []))] : ["chat", "embed"];
  return Object.keys(TRY_KINDS).filter((kind) => kinds.includes(kind));
}

// A base64 string's kind, by the first bytes it encodes — what a picture or a sound file starts with.
const TRY_MAGIC = [
  ["iVBORw0KGgo", "image/png"], ["/9j/", "image/jpeg"], ["R0lGOD", "image/gif"], ["UklGR", null],
  ["SUQz", "audio/mpeg"], ["//uQ", "audio/mpeg"], ["//sw", "audio/mpeg"], ["T2dnUw", "audio/ogg"], ["ZkxhQw", "audio/flac"],
];
function tryMediaType(text) {
  if (typeof text !== "string" || text.length < 64) return null;
  for (const [starts, type] of TRY_MAGIC) {
    if (!text.startsWith(starts)) continue;
    if (type) return type;
    // RIFF holds either: bytes 8–11 say which ("WEBP" or "WAVE"), characters 10–15 of the base64.
    try { return atob(text.slice(0, 16)).slice(8, 12) === "WEBP" ? "image/webp" : "audio/wav"; } catch { return null; }
  }
  return null;
}
function tryBlobUrl(base64, type) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  tryDraft.urls.push(url);
  return url;
}

// A wait between two looks at a video job, cut short — as an `AbortError` — when its watching is
// stopped.
function tryPause(ms, signal) {
  return new Promise((done, failed) => {
    const stopped = () => failed(new DOMException("Stopped", "AbortError"));
    if (signal.aborted) { stopped(); return; }
    const timer = setTimeout(() => { signal.removeEventListener("abort", onAbort); done(); }, ms);
    const onAbort = () => { clearTimeout(timer); stopped(); };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

// Every picture and sound a JSON answer carries, wherever it carries it: base64 that starts as a
// media file does, or a `data:` address of one. Returns [{type, url}], in the answer's order.
function tryMediaIn(value, found = []) {
  if (typeof value === "string") {
    const inline = /^data:((?:image|audio)\/[a-z0-9.+-]+);base64,(.+)$/i.exec(value);
    const type = inline ? inline[1].toLowerCase() : tryMediaType(value);
    if (type) {
      try { found.push({ type, url: tryBlobUrl(inline ? inline[2] : value, type) }); } catch { /* not base64 after all */ }
    }
  } else if (Array.isArray(value)) {
    for (const item of value) tryMediaIn(item, found);
  } else if (value && typeof value === "object") {
    for (const item of Object.values(value)) tryMediaIn(item, found);
  }
  return found;
}

// The words a JSON answer carries, in the shapes the pool's formats give them.
function tryTextIn(payload) {
  if (!payload || typeof payload !== "object") return null;
  const partsText = (content) => typeof content === "string" ? content
    : Array.isArray(content) ? content.map((part) => (part && typeof part.text === "string") ? part.text : "").join("") : "";
  const texts = [];
  for (const choice of Array.isArray(payload.choices) ? payload.choices : []) texts.push(partsText(choice?.message?.content) || (typeof choice?.text === "string" ? choice.text : ""));
  if (Array.isArray(payload.content)) texts.push(partsText(payload.content));  // Anthropic's format
  if (typeof payload.text === "string") texts.push(payload.text);            // a transcription
  if (typeof payload.output_text === "string") texts.push(payload.output_text);
  const said = texts.filter(Boolean).join("\n\n");
  return said || null;
}

// The answer as written, with long encoded media cut short so it can be read.
function tryShortened(value) {
  if (typeof value === "string") return value.length > 400 ? `${value.slice(0, 120)}… (${value.length} characters)` : value;
  if (Array.isArray(value)) return value.length > 40 ? [...value.slice(0, 40).map(tryShortened), `… (${value.length} items)`] : value.map(tryShortened);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, tryShortened(v)]));
  return value;
}

// A refusal in the words it came in: the pool's own is {error, reason, detail} (the reason the
// narrower name, where it gives one); a format's own is {error: {type, code, message}}.
function tryRefusal(status, payload) {
  const refusal = payload?.error && typeof payload.error === "object" ? payload.error : null;
  const name = refusal ? (refusal.code || refusal.type || status) : (payload?.reason || payload?.error || status);
  const words = refusal ? refusal.message : payload?.detail;
  return `${name}${words ? `: ${words}` : ""}`;
}

// What a file answered is saved as: the name the request chose (speech in its format), or one
// from its type.
const TRY_SUFFIXES = { "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/wav": "wav", "audio/flac": "flac", "audio/pcm": "pcm",
  "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "video/mp4": "mp4", "video/webm": "webm" };
function tryFileName(type, chosen) {
  return chosen || `answer.${TRY_SUFFIXES[type] || (type.split("/")[1] || "bin").replace(/[^a-z0-9]/g, "")}`;
}

function tryMediaNode({ type, url }) {
  return type.startsWith("image/") ? el("img", { src: url, alt: "The picture answered", class: "try-picture" })
    : type.startsWith("video/") ? el("video", { src: url, controls: true, class: "try-picture" })
    : el("audio", { src: url, controls: true });
}

// What to draw for an answer, by what the answer says it is.
async function tryShow(response, seconds, download) {
  const type = (response.headers.get("content-type") || "").split(";")[0].trim().toLowerCase();
  const headers = [...response.headers.entries()].filter(([name]) => name.startsWith("x-gpm-"));
  const facts = el("div", { class: "kv numbers" },
    el("span", { class: "k" }, "status"), el("span", {}, `${response.status} in ${seconds.toFixed(1)} s`),
    el("span", { class: "k" }, "content-type"), el("span", {}, type || "—"),
    headers.flatMap(([name, value]) => [el("span", { class: "k" }, name), el("span", {}, value)]));
  const parts = [];
  if (type.startsWith("image/") || type.startsWith("audio/") || type.startsWith("video/")) {
    const url = URL.createObjectURL(await response.blob());
    tryDraft.urls.push(url);
    parts.push(tryMediaNode({ type, url }),
      el("p", {}, el("a", { href: url, download: tryFileName(type, download), class: "try-download" }, "Download")));
  } else if (type === "application/json" || type.endsWith("+json")) {
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      parts.push(el("p", { class: "error" }, tryRefusal(response.status, payload)));
    } else {
      const media = tryMediaIn(payload);
      // A picture given as a link (a hosted API's own): shown from where it is.
      for (const item of Array.isArray(payload?.data) ? payload.data : []) {
        if (typeof item?.url === "string" && item.url.startsWith("https://")) media.push({ type: "image/link", url: item.url });
      }
      const said = tryTextIn(payload);
      parts.push(media.map(tryMediaNode), said ? el("pre", { class: "try-text" }, said) : null);
    }
    parts.push(el("details", {}, el("summary", {}, "The whole answer"),
      el("pre", {}, JSON.stringify(tryShortened(payload), null, 2))));
  } else {
    const text = await response.text();
    parts.push(el(response.ok ? "pre" : "p", { class: response.ok ? "try-text" : "error" }, text || "(an empty answer)"));
  }
  return [el("h2", {}, response.ok ? "Answered" : "Refused"), ...parts.flat(Infinity), facts];
}

function tryForm(status) {
  const where = status.try_models.router_url;
  const models = status.model_set || [];
  if (!models.includes(tryDraft.model)) tryDraft.model = models[0] || null;
  const answer = el("div", { class: "panel try-answer" }, el("p", { class: "muted" }, "Nothing asked yet."));
  const inputs = el("div", {});
  const send = el("button", { class: "primary" }, "Send");
  const stop = el("button", { hidden: true }, "Stop");
  const fields = {};
  // Where a speech request's voice comes from: one of the build's own by name, or one the typed
  // key registered, by its id (S24).
  let voiceFrom = "built-in";

  const text = (name, label, attrs = {}) => {
    fields[name] = el(attrs.rows ? "textarea" : "input", { ...attrs });
    return el("label", { class: "field" }, el("span", {}, label), fields[name]);
  };
  const choice = (name, label, options, chosen) => {
    fields[name] = el("select", {}, options.map(([value, words]) => el("option", { value, selected: value === chosen }, words)));
    return el("label", { class: "field" }, el("span", {}, label), fields[name]);
  };

  // The one way this screen reaches the router: with the typed app key alone. The admin key is
  // never sent there, not even by a slip of the hand.
  const typedKey = () => {
    if (!tryDraft.key.trim()) throw new Error("Type an app key first: the request is sent as that app's.");
    if (tryDraft.key.trim() === ADMIN_KEY) throw new Error("That is the admin key. Type an app key: the router takes no other, and the admin key is never sent to it.");
    return tryDraft.key.trim();
  };
  // `as`: the key typed when a video job was started, so that every look at it is made with the
  // key it is sealed to, whatever is typed meanwhile — a key checked here when it was typed.
  const toRouter = (path, { method = "POST", json, form, signal, as = typedKey() } = {}) => {
    return fetch(where + path, {
      method,
      headers: { Authorization: `Bearer ${as}`, ...(json ? { "Content-Type": "application/json" } : {}) },
      body: json ? JSON.stringify(json) : form,
      signal,
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
  };

  // A speech build's inputs: the text, a voice, a format and a speed. The voices offered by name
  // are the build's own where the pool knows them (any other may be typed); a registered voice is
  // offered where the model has a build on the pool's own machines — the only kind that speaks
  // one — and registering is on, and the key's own are listed from the router with that key.
  const speechInputs = () => {
    const builds = (status.catalog || {})[tryDraft.model] || [];
    const named = [...new Set(builds.flatMap((build) => build.voices || []))];
    const local = builds.some((build) => build.engine === "pytorch" && (build.kinds || []).includes("speech"));
    // Filled in only where every speech build of the model speaks it first: a model served both
    // here and by a hosted API would otherwise be sent a name one of them refuses.
    const firsts = new Set(builds.filter((build) => (build.kinds || []).includes("speech")).map((build) => (build.voices || [])[0]));
    const first = firsts.size === 1 ? [...firsts][0] || "" : "";
    voiceFrom = "built-in";
    const builtIn = el("div", {},
      text("voice", "Voice", { list: "try-voice-names", value: first, placeholder: "the build's own default",
        autocomplete: "off", spellcheck: "false" }),
      el("datalist", { id: "try-voice-names" }, named.map((name) => el("option", { value: name }))));
    const said = el("p", { class: "muted small-text" });
    const mine = el("select", { hidden: true, onchange: () => { if (mine.value) fields.voiceId.value = mine.value; } });
    const find = el("button", { class: "small" }, "Find this key's voices");
    find.onclick = async () => {
      find.disabled = true;
      refill(said, "Asking the router…");
      try {
        const response = await toRouter("/v1/audio/voices", { method: "GET" });
        const payload = await response.json().catch(() => null);
        if (!response.ok) { refill(said, el("span", { class: "error" }, tryRefusal(response.status, payload))); return; }
        const found = Array.isArray(payload?.data) ? payload.data : [];
        refill(mine, el("option", { value: "" }, found.length ? "Choose one…" : "None"),
          found.map((voice) => el("option", { value: voice.id },
            `${voice.name ?? "(no name)"} · ${Number(voice.seconds || 0).toFixed(1)} s · ${voice.id}`)));
        mine.hidden = !found.length;
        refill(said, found.length ? `${found.length} voice(s) this key registered.` : "This key has registered no voice.");
      } catch (error) {
        refill(said, el("span", { class: "error" }, error.message));
      } finally {
        find.disabled = false;
      }
    };
    const registered = el("div", { hidden: true },
      text("voiceId", "Registered voice id", { placeholder: "voice_…", autocomplete: "off", spellcheck: "false", class: "mono" }),
      el("div", { class: "row" }, find, mine), said);
    const from = local && status.voices?.enabled
      ? el("label", { class: "field" }, el("span", {}, "Voice from"), el("select", {
          onchange: (event) => {
            voiceFrom = event.target.value;
            builtIn.hidden = voiceFrom !== "built-in";
            registered.hidden = voiceFrom !== "registered";
          } },
        el("option", { value: "built-in" }, "The build's own voices"),
        el("option", { value: "registered" }, "A voice this key registered")))
      : null;
    return [text("prompt", "What to say", { rows: 4 }),
      el("div", { class: "form-grid" }, from, builtIn, registered,
        choice("format", "Format", [["mp3", "mp3"], ["opus", "opus (Ogg)"], ["wav", "wav"], ["flac", "flac"]], "mp3"),
        text("speed", "Speed", { type: "number", min: "0.25", max: "4", step: "0.05", value: "1" }))];
  };

  // A clip's inputs (S25): what to show, its length and size — the pool's own defaults filled in —
  // its steps (the build's own where left empty) and a picture to start from, which only a build
  // that takes one is given (D282: `input_not_accepted` where none does).
  const videoInputs = () => {
    const pool = status.videos || {};
    return [text("prompt", "What to show", { rows: 4 }),
      el("div", { class: "form-grid" },
        text("seconds", "Seconds", { type: "number", min: "1", max: pool.max_seconds, step: "1", value: pool.default_seconds }),
        text("size", "Size", { value: pool.default_size, placeholder: "WIDTHxHEIGHT", spellcheck: "false" }),
        text("steps", "Steps (optional)", { type: "number", min: "1", max: "100", step: "1", placeholder: "the build's own" }),
        text("picture", "A picture to start from (optional)", { type: "file", accept: "image/png,image/jpeg,image/webp" })),
      el("p", { class: "muted small-text" },
        "A clip takes minutes on a rented card and can take hours on a Mac: it is started as a job, followed here, and played once made. "
        + "A picture to start from is resized to the clip's size, so ask a size of its shape."),
      // What a job started here is, said before it is started: the typed key's own, as any app's.
      el("p", { class: "muted small-text", "data-video-terms": "" },
        "A job started here is the typed key's, as one its app started: it counts against that key's limits on jobs at once and clips kept, "
        + `and it and its clip are kept ${pool.keep_s ? videoSpan(pool.keep_s) : "a while"} from when it finished. Stop only stops watching it — `
        + "the job goes on; remove it on the Videos screen.")];
  };

  const drawInputs = () => {
    for (const name of Object.keys(fields)) delete fields[name];
    const kind = tryDraft.kind;
    refill(inputs,
      kind === "chat" ? text("prompt", "What to ask", { rows: 4 })
      : kind === "image" ? [text("prompt", "What to draw", { rows: 4 }),
          el("div", { class: "form-grid" }, text("size", "Size", { value: "1024x1024" }),
            text("pictures", "Pictures to draw from (optional)", { type: "file", accept: "image/png,image/jpeg,image/webp", multiple: true }))]
      : kind === "video" ? videoInputs()
      : kind === "transcribe" ? el("div", { class: "form-grid" },
          text("file", "A recording", { type: "file", accept: "audio/*,video/*" }),
          text("language", "Its language (optional)", { placeholder: "en" }))
      : kind === "speech" ? speechInputs()
      // A sound from words (S29): what to hear, its length (the pool's default where left empty) and a format.
      : kind === "sound" ? [text("prompt", "What to hear", { rows: 4 }),
          el("div", { class: "form-grid" },
            text("seconds", "Seconds (optional)", { type: "number", min: "0.5", step: "0.5", placeholder: "the pool's default" }),
            choice("format", "Format", [["wav", "wav"], ["flac", "flac"], ["mp3", "mp3"], ["opus", "opus (Ogg)"]], "wav"))]
      // A recording made better (S29): a WAV, FLAC or MP3 file, answered in one channel in the format chosen.
      : kind === "enhance" ? el("div", { class: "form-grid" },
          text("file", "A recording (WAV, FLAC or MP3)", { type: "file", accept: "audio/wav,audio/x-wav,audio/flac,audio/mpeg" }),
          choice("format", "Format", [["wav", "wav"], ["flac", "flac"], ["mp3", "mp3"], ["opus", "opus (Ogg)"]], "wav"))
      : kind === "embed" ? text("prompt", "Text", { rows: 3 })
      : kind === "rerank" ? [text("query", "The question", {}), text("documents", "Documents, one a line", { rows: 5 })]
      : kind === "predict" ? text("inputs", "inputs, as JSON", { rows: 6, class: "mono", spellcheck: "false" })
      : el("p", { class: "muted" }, "This model serves nothing this screen can ask: a live voice session is opened by an app, not from here."));
    if (fields.inputs) fields.inputs.value = '{\n  "prompt": ""\n}';
    send.disabled = !TRY_KINDS[kind];
  };
  const kindSelect = el("select", { onchange: () => { tryDraft.kind = kindSelect.value; drawInputs(); } });
  const drawKinds = () => {
    const kinds = tryKindsOf(status, tryDraft.model);
    if (!kinds.includes(tryDraft.kind)) tryDraft.kind = kinds[0] || null;
    refill(kindSelect, kinds.map((kind) => el("option", { value: kind, selected: kind === tryDraft.kind }, TRY_KINDS[kind].label)));
    kindSelect.disabled = kinds.length < 2;
    drawInputs();
  };
  const modelSelect = el("select", { onchange: () => { tryDraft.model = modelSelect.value; drawKinds(); } },
    models.map((model) => el("option", { value: model, selected: model === tryDraft.model }, model)));
  const key = el("input", { type: "password", autocomplete: "new-password", placeholder: "an app key — not the admin key",
    value: tryDraft.key, oninput: () => { tryDraft.key = key.value; } });
  drawKinds();

  // A chosen file as the `data:` address an app sends a picture in.
  const asDataUrl = (file) => new Promise((done, failed) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result);
    reader.onerror = () => failed(new Error(`${file.name} could not be read.`));
    reader.readAsDataURL(file);
  });

  // The request an app would send for this kind: its body, the body's type, and its path where
  // what was chosen changes it — a picture drawn from pictures is asked on the edit path (D242).
  const request = async () => {
    const model = tryDraft.model;
    const value = (name) => (fields[name]?.value || "").trim();
    switch (tryDraft.kind) {
      case "chat": return { json: { model, messages: [{ role: "user", content: value("prompt") }], stream: false } };
      case "image": {
        const json = { model, prompt: value("prompt"), ...(value("size") ? { size: value("size") } : {}) };
        const chosen = [...(fields.pictures?.files || [])];
        if (!chosen.length) return { json };
        const images = [];
        for (const file of chosen) images.push({ image_url: await asDataUrl(file) });
        return { json: { ...json, images }, path: "/v1/images/edits" };
      }
      case "video": {
        const json = { model, prompt: value("prompt") };
        for (const [name, words] of [["seconds", "Seconds"], ["steps", "Steps"]]) {
          if (!value(name)) continue;
          const number = Number(value(name));
          if (!Number.isInteger(number) || number < 1) throw new Error(`${words} is a whole number, 1 or more.`);
          json[name] = number;
        }
        if (value("size")) json.size = value("size");
        const picture = fields.picture?.files?.[0];
        if (picture) json.input_reference = await asDataUrl(picture);
        return { json, job: true };
      }
      case "speech": {
        const format = value("format") || "mp3";
        const json = { model, input: value("prompt"), response_format: format };
        if (voiceFrom === "registered") {
          if (!value("voiceId")) throw new Error("Name the registered voice by its id, or find this key's voices.");
          json.voice = { id: value("voiceId") };  // as OpenAI names a custom voice (D269)
        } else if (value("voice")) {
          json.voice = value("voice");
        }
        const speed = Number(value("speed") || "1");
        if (!Number.isFinite(speed)) throw new Error("Speed is a number, from 0.25 to 4.");
        if (speed !== 1) json.speed = speed;
        return { json, download: `speech.${format}` };
      }
      case "sound": {
        const format = value("format") || "wav";
        const json = { model, prompt: value("prompt"), response_format: format };
        if (value("seconds")) {
          const seconds = Number(value("seconds"));
          if (!Number.isFinite(seconds) || seconds < 0.5) throw new Error("Seconds is a number, 0.5 or more.");
          json.seconds = seconds;
        }
        return { json, download: `sound.${format}` };
      }
      case "embed": return { json: { model, input: value("prompt") } };
      case "rerank": return { json: { model, query: value("query"), documents: value("documents").split("\n").map((d) => d.trim()).filter(Boolean) } };
      case "predict": return { json: { model, inputs: JSON.parse(value("inputs") || "{}") } };
      case "transcribe": {
        const file = fields.file.files[0];
        if (!file) throw new Error("Choose a recording first.");
        const form = new FormData();
        form.append("model", model);
        form.append("file", file, file.name);
        if (value("language")) form.append("language", value("language"));
        return { form };
      }
      case "enhance": {
        const file = fields.file.files[0];
        if (!file) throw new Error("Choose a recording first.");
        const format = value("format") || "wav";
        const form = new FormData();
        form.append("model", model);
        form.append("file", file, file.name);
        form.append("response_format", format);
        return { form, download: `cleaned.${format}` };
      }
      default: throw new Error("Nothing to ask of this model from here.");
    }
  };

  // A clip is a job (S25): the router answers its start at once, `202`; the job is then looked at
  // until it ends — its state and progress drawn as they go — and its clip fetched and played once
  // made. Each look is the app's request, with the key that started the job: the only key its clip
  // opens with (D258). Looked at 2 s after a change, half as long again after each look that finds
  // none, up to 15 s. What to draw once it has ended is returned.
  const followJob = async (job, as, signal, waited) => {
    const line = el("p", { class: "numbers" });
    const bar = el("div", {});
    const draw = () => {
      const words = job.status === "queued" ? "queued: waiting for a machine"
        : job.status === "in_progress" ? `in progress: ${job.progress || 0}%` : job.status;
      refill(line, `${job.id} · ${words} · ${waited().toFixed(0)} s`);
      bar.style.width = `${Math.min(100, Math.max(0, job.progress || 0))}%`;
    };
    draw();
    refill(answer, el("h2", {}, "Making the clip"), line, el("div", { class: "burn" }, bar),
      el("p", { class: "muted small-text" }, "The job runs on the pool's machines; this page looks at it now and then with the key that "
        + "started it. Stop watching leaves it running."));
    const ticking = setInterval(draw, 1000);
    try {
      let wait = 2000;
      let seen = `${job.status}/${job.progress}`;
      while (job.status === "queued" || job.status === "in_progress") {
        await tryPause(wait, signal);
        const looked = await toRouter(`/v1/videos/${encodeURIComponent(job.id)}`, { method: "GET", signal, as });
        const payload = await looked.json().catch(() => null);
        if (!looked.ok || typeof payload?.status !== "string") {
          return [el("h2", {}, "Refused"), el("p", { class: "error" }, tryRefusal(looked.status, payload))];
        }
        const now = `${payload.status}/${payload.progress}`;
        wait = now === seen ? Math.min(wait * 1.5, 15000) : 2000;
        seen = now;
        job = payload;
        draw();
      }
    } finally {
      clearInterval(ticking);
    }
    if (job.status !== "completed") {
      const error = job.error || {};
      return [el("h2", {}, "Failed"), el("p", { class: "error" }, `${error.code || job.status}${error.message ? `: ${error.message}` : ""}`),
        el("p", { class: "numbers" }, `${job.id} · ${waited().toFixed(0)} s`)];
    }
    const made = `${job.id} · ${job.seconds} s at ${job.size} · made in ${waited().toFixed(0)} s`;
    const clip = await toRouter(`/v1/videos/${encodeURIComponent(job.id)}/content`, { method: "GET", signal, as });
    const type = (clip.headers.get("content-type") || "").split(";")[0].trim().toLowerCase();
    const [heading, ...shown] = await tryShow(clip, waited(), `video.${TRY_SUFFIXES[type] || "mp4"}`);
    return [heading, el("p", { class: "numbers" }, made), ...shown];
  };

  send.onclick = async () => {
    for (const url of tryDraft.urls.splice(0)) URL.revokeObjectURL(url);  // the answer before this one
    let asked;
    let as;
    send.disabled = true;  // before anything is awaited: a chosen picture is read first
    try {
      as = typedKey();
      asked = await request();
    } catch (error) {
      refill(answer, el("p", { class: "error" }, error.message));
      send.disabled = false;
      return;
    }
    const path = asked.path || TRY_KINDS[tryDraft.kind].path;
    const leaving = new AbortController();
    tryDraft.asking = leaving;
    send.disabled = true;
    stop.hidden = false;
    stop.onclick = () => leaving.abort();
    const started = performance.now();
    const waited = () => (performance.now() - started) / 1000;
    const ticking = setInterval(() => refill(answer, el("p", { class: "muted" }, `Asked ${tryDraft.model} on ${path} — ${waited().toFixed(0)} s…`)), 1000);
    refill(answer, el("p", { class: "muted" }, `Asking ${tryDraft.model} on ${path}…`));
    // A video job being followed: it goes on whatever happens to this page's watching of it, and is
    // removed on the Videos screen — this page asks the router nothing but GET and POST (D241).
    let following = null;
    const goesOn = () => (following ? [" Job ", el("span", { class: "mono" }, following), " goes on: remove it on ",
      el("a", { href: "#videos" }, "the Videos screen"), ", or let it end by itself."] : []);
    try {
      // To the router, with the app key alone: the admin key is never sent there.
      const response = await toRouter(path, { json: asked.json, form: asked.form, signal: leaving.signal, as });
      const took = waited();
      clearInterval(ticking);
      if (asked.job && response.status === 202) {
        const job = await response.json();
        following = job.id;
        stop.textContent = "Stop watching";
        refill(answer, ...await followJob(job, as, leaving.signal, waited));
        following = null;
        return;
      }
      try {
        refill(answer, ...await tryShow(response, took, asked.download));
      } catch (error) {
        // Answered, but not in a shape this screen draws: said as that, not as a router out of reach.
        if (error.name === "AbortError") throw error;
        refill(answer, el("p", { class: "error" }, `The router answered ${response.status} in ${took.toFixed(1)} s, but this screen could not draw the answer (${error.message}).`));
      }
    } catch (error) {
      clearInterval(ticking);
      refill(answer, el("p", { class: "error" }, error.name === "AbortError"
        ? [following ? `Stopped watching after ${waited().toFixed(0)} s.` : `Stopped after ${waited().toFixed(0)} s.`, ...goesOn()]
        : [`The browser could not get an answer from the router at ${where} (${error.message}). Is it running there, and is this page's address among console.try_models.console_origins?`, ...goesOn()]));
    } finally {
      clearInterval(ticking);
      tryDraft.asking = null;
      send.disabled = false;
      stop.hidden = true;
      stop.textContent = "Stop";
    }
  };

  return el("div", {},
    el("div", { class: "panel" },
      el("div", { class: "form-grid" },
        el("label", { class: "field" }, el("span", {}, "App key"), key),
        el("label", { class: "field" }, el("span", {}, "Model"), modelSelect),
        el("label", { class: "field" }, el("span", {}, "What to ask of it"), kindSelect)),
      inputs,
      el("div", { class: "row" }, send, stop)),
    answer);
}

screens.try = (status) => {
  const about = [
    el("h1", {}, "Try a model"),
    el("p", { class: "muted" },
      "One request, sent from this page to the router as an app would send it, and its answer shown as what it is: a picture, a sound or text. ",
      "It is a real request: checked, counted and charged as the app whose key you type — make one for this on the Workloads screen. ",
      "The key stays in this page's memory until you reload or sign out; it is never stored and never sent to the control API."),
  ];
  if (!status.try_models) {
    tryDraft.node = null;
    return [...about, el("div", { class: "panel" },
      el("p", {}, "Off on this pool. The router or this console listens beyond this machine, so the two addresses a browser uses must be stated in the configuration:"),
      el("pre", {}, 'console:\n  try_models:\n    router_url: "https://pool.example:8443"       # the router, as your browser reaches it\n    console_origins: ["https://console.example:8444"] # this page\'s address'))];
  }
  if (!(status.model_set || []).length) {
    return [...about, el("p", { class: "muted" }, "This pool's model set is empty: there is nothing to ask yet.")];
  }
  // Drawn once and kept: the screen is drawn again whenever the console refreshes or the operator
  // comes back to it, and a typed prompt, a chosen file and an answer being listened to must stay
  // as they are. Made again — the answer before it let go — only when what it offers changes.
  const drawnFor = JSON.stringify([status.try_models, status.model_set, status.catalog, status.voices, status.videos]);
  if (!tryDraft.node || tryDraft.drawnFor !== drawnFor) {
    if (tryDraft.asking) return [...about, tryDraft.node];  // never under a request in flight
    for (const url of tryDraft.urls.splice(0)) URL.revokeObjectURL(url);
    tryDraft.node = tryForm(status);
    tryDraft.drawnFor = drawnFor;
  }
  return [...about, tryDraft.node];
};

// --- shell ---

async function render() {
  // `#rented/engine`: the screen, then which of its tabs.
  const [name, ...rest] = (location.hash.replace("#", "") || "overview").split("/");
  if (name === "models" && state.screen !== "models") { hubView.saved = null; hubView.problem = null; }  // asked again on arrival
  state.screen = name;
  state.sub = rest.join("/") || null;
  for (const link of document.querySelectorAll("#nav a")) {
    link.classList.toggle("active", link.getAttribute("href") === `#${name}`);
  }
  const main = document.getElementById("screen");
  // The same screen drawn again — a status update every few seconds, or after an action — keeps
  // the operator's place: no "Loading…" in between and the scroll where it was. Found by the
  // owner: the page jumped back to the top every few seconds while scrolled down.
  const where = `${name}/${state.sub || ""}`;
  const again = state.drawn === where;
  state.drawn = where;
  // Boxes that scroll on their own — the live feed, a wide table's panel — keep theirs too: the
  // overview redraws on every decision, and the feed went back to its top each time (the owner).
  const SCROLLERS = ".feed, .panel, pre, textarea";
  // Drawing is asked for, then waits for what it shows to be fetched. A field the operator began
  // to use while it waited is not drawn over when it arrives: found by a test that failed one run
  // in two — the check made when a status update asks for a redraw was already past. A redraw the
  // operator's own action asked for, while in a field, still draws.
  const typingWhenAsked = typingOnScreen();
  const draw = (...children) => {
    if (again && name === "models" && !typingWhenAsked && typingOnScreen()) return;
    const y = window.scrollY;
    const inner = again ? [...main.querySelectorAll(SCROLLERS)].map((box) => [box.scrollTop, box.scrollLeft]) : [];
    refill(main, ...children);
    if (!again) return;
    [...main.querySelectorAll(SCROLLERS)].forEach((box, i) => {
      if (inner[i] && (inner[i][0] || inner[i][1])) { box.scrollTop = inner[i][0]; box.scrollLeft = inner[i][1]; }
    });
    window.scrollTo(0, y);
  };
  try {
    const pending = (screens[name] || screens.overview)(state.status);
    if (pending instanceof Promise && !again) {
      // A screen that has to ask the provider takes seconds. Say so, rather than leaving the
      // previous screen on the page where it reads as this one's answer.
      refill(main, el("p", { class: "muted" }, "Loading…"));
    }
    const parts = await pending;
    if (state.screen !== name || state.drawn !== where) return;  // the operator moved on while we were waiting
    draw(...[parts].flat().filter(Boolean));
  } catch (error) {
    if (state.screen !== name) return;
    draw(el("p", { class: "error" }, error.message));
  }
}

// The release this page's code came from. A page keeps its code until it is reloaded, so after a
// deploy a forgotten tab would go on running the old one — found live: a tab from before the
// fix spent the provider's daily search quota every day (D122). On a newer release it reloads
// itself, unless the operator is in the middle of something; then it says so instead.
function operatorIsBusy() {
  const active = document.activeElement;
  return Boolean(
    workloadDraft.shown || programDraft.shown || appKeysDraft.shown || document.querySelector("dialog[open]")
    || (active && ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName))
    || workloadDraft.plan || (workloadDraft.name || "").trim() || programDraft.open);
}

// A field the operator is still using: typed text, an open list of choices, a picked file (which a
// redraw would show as empty). A ticked box keeps the focus after the click, and the screen must
// go on updating under it.
const UNTYPED_INPUTS = new Set(["checkbox", "radio", "button", "submit", "reset", "color", "range"]);
function typingOnScreen() {
  const active = document.activeElement;
  if (!active || !document.getElementById("screen").contains(active)) return false;
  if (active.tagName === "TEXTAREA" || active.tagName === "SELECT") return true;
  return active.tagName === "INPUT" && !UNTYPED_INPUTS.has((active.type || "text").toLowerCase());
}

function checkRelease(status) {
  const running = status && status.server_version;
  if (!running) return;
  if (state.loadedRelease == null) { state.loadedRelease = running; return; }
  if (running === state.loadedRelease) return;
  if (!operatorIsBusy()) { location.reload(); return; }
  if (document.getElementById("release-banner")) return;
  const banner = el("div", { id: "release-banner", class: "panel warn-text", role: "status" },
    `The pool now runs ${running}; this page is from ${state.loadedRelease}. Reload it when you are done here. `,
    el("button", { class: "small", onclick: () => location.reload() }, "Reload now"));
  document.getElementById("screen").before(banner);
}

async function refresh() {
  state.status = await api.status();
  checkRelease(state.status);
  document.getElementById("pool-name").textContent = state.status.pool;
  await render();
}

async function stream() {
  // fetch, not EventSource: the admin key travels as a header, never in the URL.
  while (true) {
    try {
      const response = await fetch(`/pool/events/stream?after=${state.lastEventId}`, {
        headers: { Authorization: `Bearer ${ADMIN_KEY}` },
      });
      if (!response.ok) throw new Error(`stream: ${response.status}`);
      document.getElementById("link-state").replaceWith(pillState("live", "ok"));
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop();
        for (const chunk of chunks) handleFrame(chunk);
      }
    } catch {
      document.getElementById("link-state").replaceWith(pillState("reconnecting", "warn"));
      await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  }
}

function pillState(text, kind) {
  const node = pill(text, kind);
  node.id = "link-state";
  return node;
}

function handleFrame(chunk) {
  const lines = chunk.split("\n");
  const type = lines.find((l) => l.startsWith("event: "))?.slice(7);
  const data = lines.filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("");
  if (!data) return;
  const payload = JSON.parse(data);
  if (type === "decision") {
    state.lastEventId = Math.max(state.lastEventId, payload.id);
    state.events.unshift(payload);
    state.events = state.events.slice(0, 200);
    if (state.screen === "overview") render();
  } else if (type === "status") {
    state.status = payload;
    checkRelease(payload);
    document.getElementById("pool-name").textContent = payload.pool;
    // The Videos screen too: a job's state and progress move while it is watched.
    if (["overview", "hosts", "videos"].includes(state.screen)) render();
    // A form being typed into is not drawn again under the operator: the field would lose its focus.
    else if (state.screen === "models" && !typingOnScreen()) render();
    else if (state.screen === "providers" && !operatorIsBusy()) render();
  }
}

async function start() {
  document.getElementById("sign-out").hidden = false;
  const { events } = await api.events(50);
  state.events = events;
  state.lastEventId = events.length ? Math.max(...events.map((e) => e.id)) : 0;
  await refresh();
  stream();
}

window.addEventListener("hashchange", render);
document.getElementById("panic").onclick = async (e) => {
  const ok = await confirmAction({
    title: "Release all rented hosts?",
    body: "Every rented host is destroyed now, verified, and every open lease is closed. Local and fixed hosts keep serving.",
  });
  if (ok) run(e.target, () => api.down());
};

// Where the admin key is kept between reloads (D137): this tab, or this browser until Sign out.
const KEY_SLOT = "gpm.admin-key";
const keptKey = {
  read() {
    try { return localStorage.getItem(KEY_SLOT) || sessionStorage.getItem(KEY_SLOT); } catch { return null; }
  },
  write(key, browser) {
    try {
      this.forget();
      (browser ? localStorage : sessionStorage).setItem(KEY_SLOT, key);
    } catch { /* storage refused: the key lives in this page only */ }
  },
  forget() {
    try { localStorage.removeItem(KEY_SLOT); sessionStorage.removeItem(KEY_SLOT); } catch { /* nothing kept */ }
  },
};

const keyDialog = document.getElementById("key-dialog");
document.getElementById("key-form").onsubmit = async (event) => {
  event.preventDefault();
  ADMIN_KEY = document.getElementById("key-input").value.trim();
  const error = document.getElementById("key-error");
  try {
    await api.status();
    keptKey.write(ADMIN_KEY, document.getElementById("key-remember").checked);
    document.getElementById("key-input").value = "";
    keyDialog.close();
    await start();
  } catch (problem) {
    ADMIN_KEY = null;
    error.textContent = problem.message;
    error.hidden = false;
  }
};
document.getElementById("sign-out").onclick = () => {
  keptKey.forget();
  ADMIN_KEY = null;
  location.reload();
};

// A key kept from before opens the console straight away; one the pool no longer takes is
// forgotten, and the key is asked for again.
(async () => {
  const kept = keptKey.read();
  if (kept) {
    ADMIN_KEY = kept;
    try {
      await api.status();
      await start();
      return;
    } catch {
      ADMIN_KEY = null;
      keptKey.forget();
    }
  }
  keyDialog.showModal();
})();
