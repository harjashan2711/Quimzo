"use strict";

/* Quimzo studio (the local web app of clipforge). Plain JS, no build step; talks only to this computer.
   Views: Home (#/ - new project + recent), Projects (#/projects), Working and Review (#/job/<id>[/clip/<n>]).
   Everything shown about a job comes from the server; nothing here is sample data. */

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));

const S = {
  status: null,
  statusError: false,
  jobs: [],
  byId: new Map(),
  loaded: false,
  route: { view: "home" },
  mode: "auto",
  clips: 5,
  file: null,
  work: null,      // { id, kind }
  review: null,    // { id, listSig, stageKey, detKey, stripSig }
  barSig: null,
  video: null,
  contacts: new Map(),
  prevStatus: new Map(),
  pollTimer: null,
};
const mobile = matchMedia("(max-width: 899px)");

const COPY = {
  auto: "Only the transcript text goes to Gemini. The video stays on this computer.",
  manual: "Runs on this computer. Nothing is uploaded or posted.",
};
const SVG = {
  play: '<svg width="16" height="18" viewBox="0 0 16 18" fill="currentColor" aria-hidden="true"><path d="M0 0l16 9-16 9z"/></svg>',
  pause: '<svg width="16" height="18" viewBox="0 0 16 18" fill="currentColor" aria-hidden="true"><path d="M1 0h5v18H1zM10 0h5v18h-5z"/></svg>',
  vol: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M11 5 6 9H2v6h4l5 4z" fill="currentColor"/><path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14"/></svg>',
  mute: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M11 5 6 9H2v6h4l5 4z" fill="currentColor"/><path d="m16 9 6 6M22 9l-6 6"/></svg>',
  full: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" aria-hidden="true"><path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/></svg>',
  left: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg>',
  right: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>',
};

const KEYS_BTN = '<button type="button" class="iconq" data-act="keys" aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)">?</button>';

/* ------------------------------------------------------------------ helpers */

function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function fmtTime(sec) {
  if (sec == null || !isFinite(sec)) return "0:00";
  const s = Math.max(0, Math.floor(Number(sec)));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
}
function fmtClock(epoch) {
  return new Date(epoch * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}
function dayLabel(epoch) {
  const d = new Date(epoch * 1000), now = new Date();
  const days = Math.round((new Date(now.toDateString()) - new Date(d.toDateString())) / 86400000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return d.toLocaleDateString([], { weekday: days < 7 ? "long" : undefined, month: "short", day: "numeric" });
}
/** "90", "1:30", "0:01:30.5" -> seconds; null when empty, NaN when invalid (same rules as the CLI). */
function parseTime(text) {
  const t = String(text || "").trim();
  if (!t) return null;
  const parts = t.split(":");
  if (parts.length > 3) return NaN;
  let s = 0;
  for (let i = 0; i < parts.length; i++) {
    if (!/^\d+(\.\d+)?$/.test(parts[i])) return NaN;
    const n = parseFloat(parts[i]);
    if (i > 0 && n >= 60) return NaN;
    s = s * 60 + n;
  }
  return s;
}
async function api(method, url, body) {
  const opts = { method, headers: { "X-Clipforge": "1" } };
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  let res;
  try { res = await fetch(url, opts); } catch { const e = new Error("Can't reach Quimzo. Is it still running in your terminal?"); e.offline = true; throw e; }
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const d = data && data.detail;
    const err = new Error((d && d.message) || (typeof d === "string" ? d : `Request failed (HTTP ${res.status})`));
    err.hint = d && d.hint;
    throw err;
  }
  return data;
}
let toastTimer = 0;
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}
function errorHTML(message, hint) {
  return `<p class="err-title">${esc(message)}</p>${hint ? `<p class="err-hint">${esc(hint)}</p>` : ""}`;
}
const isUrl = (s) => /^https?:\/\//i.test(s || "");
/** A readable name for a job: the video's title when we know it, otherwise something nicer than a raw link. */
const shortDate = (epoch) => (epoch ? new Date(epoch * 1000).toLocaleDateString([], { month: "short", day: "numeric" }) : "");
function jobTitle(job) {
  if (job.source_title) return job.source_title;
  const label = job.source_label || "";
  if (isUrl(label)) {
    try {
      const host = new URL(label).hostname.replace(/^www\./, "");
      return `Video from ${host} · ${shortDate(job.created)}`;
    } catch { return `Online video · ${shortDate(job.created)}`; }
  }
  return label.replace(/\.[a-z0-9]{2,4}$/i, "") || "Untitled video";
}
function shortSource(label) {
  if (!isUrl(label)) return label;
  try { const u = new URL(label); const id = u.searchParams.get("v"); return u.hostname.replace(/^www\./, "") + (id ? `/${id}` : u.pathname); }
  catch { return label; }
}
const clipLen = (c) => (c.start != null && c.end != null ? c.end - c.start : null);
const active = (job) => job.status === "queued" || job.status === "running";
const stageName = (job) => (job.stage ? (job.plan && job.plan[job.stage.index - 1]) || job.stage.label : null);
const clipTitle = (job, c) => (job.mode === "auto" ? c.title || `Clip ${c.n}` : jobTitle(job));
const statusWord = (s) => (s === "approved" ? "Approved" : s === "rejected" ? "Rejected" : "To review");

/* ------------------------------------------------------------------ setup status */

async function loadStatus() {
  try {
    const st = await api("GET", "/api/status");
    S.status = st;
    S.statusError = false;
    const item = (ok, label, help) => `<li class="${ok ? "ok" : "no"}"><span class="mark" aria-hidden="true">${ok ? "✓" : "–"}</span><span><strong>${esc(label)}</strong> ${esc(help)}</span></li>`;
    $("#setup-list").innerHTML = [
      item(st.tools.ffmpeg, "FFmpeg", st.tools.ffmpeg ? "ready" : "missing. Install it with: winget install --id Gyan.FFmpeg -e"),
      item(st.tools.ytdlp, "yt-dlp", st.tools.ytdlp ? "ready, so links work" : "missing, so only local files work"),
      item(st.captions, "Captions", st.captions ? "ready (faster-whisper, on this computer)" : "unavailable: faster-whisper isn't installed"),
      item(st.gemini_key, "Gemini key", st.gemini_key ? "found. It stays on this computer." : "not found, so Find clips is off"),
    ].join("");
    $("#out-dir").textContent = st.output_dir;
    $("#key-folder").textContent = st.output_dir.replace(/[\\/]outputs$/i, "");
    if (!st.captions) { $("#captions").checked = false; $("#captions").disabled = true; }
    renderComposerMode();
    S.barSig = null;
    renderBar();
    return st;
  } catch {
    S.statusError = true;
    S.barSig = null;
    renderBar();
    return null;
  }
}

/* ------------------------------------------------------------------ routing */

function parseHash() {
  const p = location.hash.replace(/^#\/?/, "").split("/");
  if (p[0] === "new") return { view: "home", focus: true };
  if (p[0] === "projects") return { view: "projects" };
  if (p[0] === "job" && p[1]) return { view: "job", jobId: p[1], clipN: p[2] === "clip" ? Number(p[3]) || null : null };
  return { view: "home" };
}
function go(hash, replace = false) {
  if (replace) { history.replaceState(null, "", hash); onRoute(); }
  else if (location.hash !== hash) location.hash = hash;
  else onRoute();
}
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
let inTransition = false;
function onRoute() {
  const before = S.route;
  S.route = parseHash();
  const changed = S.route.view !== before.view || S.route.jobId !== before.jobId;
  const apply = () => {
    render();
    if (changed) window.scrollTo(0, 0);
    if (S.route.focus) setTimeout(() => $("#source").focus(), 0);
  };
  // A short native cross-fade when the screen changes (instant when the browser can't, or when motion is reduced).
  if (changed && !inTransition && document.startViewTransition && !reduceMotion.matches && S.loaded) {
    inTransition = true;
    const vt = document.startViewTransition(apply);
    vt.finished.catch(() => {}).finally(() => { inTransition = false; });
  } else apply();
}
function currentJob() { return S.route.view === "job" ? S.byId.get(S.route.jobId) || null : null; }

function viewFor(job) {
  const r = S.route;
  if (r.view !== "job") return r.view;
  if (!S.loaded || !job) return "loading";
  return job.status === "done" && job.clips.length ? "review" : "work";
}

function render() {
  const r = S.route;
  if (S.loaded && r.view === "job") {
    const job = currentJob();
    if (!job) { toast("That project isn't in the list any more."); return go("#/", true); }
    if (job.status === "done" && job.clips.length && !r.clipN) return go(`#/job/${job.id}/clip/1`, true);
    if (r.clipN && !job.clips.find((c) => c.n === r.clipN)) return go(`#/job/${job.id}`, true);
  }
  const job = currentJob();
  const view = viewFor(job);
  document.body.dataset.view = view;
  document.title = job ? `${jobTitle(job)} · Quimzo` : view === "projects" ? "Projects · Quimzo" : "Quimzo studio";
  for (const v of ["loading", "home", "projects", "work", "review"]) $(`#v-${v}`).hidden = v !== view;
  if (view !== "review") { stopVideo(); S.review = null; $("#v-review").innerHTML = ""; }
  if (view !== "work") { S.work = null; $("#v-work").innerHTML = ""; }

  renderBar();
  if (view === "home") renderHome();
  else if (view === "projects") renderProjects();
  else if (view === "work") renderWork(job);
  else if (view === "review") renderReview(job);
}

/* ------------------------------------------------------------------ top bar */

function renderBar() {
  const job = currentJob();
  const view = viewFor(job);
  let mid = "", right = "", sig;
  if (view === "review") {
    const approved = job.clips.filter((c) => c.status === "approved" && c.exists);
    sig = `review|${job.id}|${jobTitle(job)}|${approved.map((c) => c.n).join()}`;
    mid = `<strong class="bar-title" title="${esc(jobTitle(job))}">${esc(jobTitle(job))}</strong>`;
    let exp = `<button type="button" class="btn small" disabled title="Approve a clip first">Export 0 approved</button>`;
    if (approved.length === 1) exp = `<a class="btn small" href="/api/jobs/${job.id}/clips/${approved[0].n}/download" download>Export 1 approved</a>`;
    else if (approved.length > 1) exp = `<a class="btn small" href="/api/jobs/${job.id}/approved.zip" download title="Download a .zip of the approved clips">Export ${approved.length} approved</a>`;
    right = `<a class="navlink" href="#/projects">Projects</a><button type="button" class="navlink" data-act="open" title="Open the output folder (O)">Open folder</button>${exp}${KEYS_BTN}`;
  } else if (view === "work") {
    sig = `work|${job.id}|${job.status}`;
    right = `<a class="navlink" href="#/">New</a><a class="navlink" href="#/projects">Projects</a>${KEYS_BTN}`;
  } else {
    const st = S.status;
    const label = S.statusError ? "Not connected" : !st ? "Checking…" : st.tools.ffmpeg ? "FFmpeg ready" : "FFmpeg missing";
    sig = `nav|${view}|${label}`;
    right = `<nav aria-label="Studio" class="studio-nav">
      <a class="navlink" href="#/"${view === "home" ? ' aria-current="page"' : ""}>New</a>
      <a class="navlink" href="#/projects"${view === "projects" ? ' aria-current="page"' : ""}>Projects</a>
      <button type="button" class="status${st && !st.tools.ffmpeg ? " bad" : ""}" data-act="setup" title="Setup status">${esc(label)}</button>${KEYS_BTN}</nav>`;
  }
  if (S.barSig === sig) return;
  S.barSig = sig;
  $("#bar-mid").innerHTML = mid;
  $("#bar-right").innerHTML = right;
}

/* ------------------------------------------------------------------ project rows */

function rowParts(job) {
  const p = job.params || {};
  const when = `${dayLabel(job.created)} ${fmtClock(job.created)}`;
  if (job.status === "running") return [`${stageName(job) || "Starting"} · ${Math.floor(job.percent || 0)}%`, "Working", "working"];
  if (job.status === "queued") return ["Waiting in line", "Waiting", ""];
  if (job.status === "error") return [`Failed${stageName(job) ? ` at ${stageName(job).toLowerCase()}` : ""} · ${when}`, "Failed", "failed"];
  if (job.status === "cancelled") return [`Cancelled · ${when}`, "Cancelled", ""];
  const n = job.clips.length, ok = job.clips.filter((c) => c.status === "approved").length;
  const pending = job.clips.some((c) => c.status === "pending");
  const what = job.mode === "manual" ? `Cut ${p.start}–${p.end}` : `${n} clip${n === 1 ? "" : "s"}`;
  if (!n) return [`No clips · ${when}`, "No clips", ""];
  return [`${what} · ${ok} approved`, pending ? "Ready to review" : "Reviewed", pending ? "ready" : ""];
}
function rowHTML(job) {
  const [sub, badge, cls] = rowParts(job);
  const bar = job.status === "running" ? `<span class="row-bar" aria-hidden="true"><i style="transform:scaleX(${(Math.floor(job.percent || 0) / 100).toFixed(2)})"></i></span>` : "";
  return `<a class="row" href="#/job/${job.id}" data-status="${job.status}">
    <strong>${esc(jobTitle(job))}</strong><span class="mono">${esc(sub)}</span><span class="badge ${cls}">${badge}</span>${bar}</a>`;
}
function setHTML(el, html) { if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; } }
function skeletonRows(n) { return '<div class="row sk" aria-hidden="true"><span></span><span></span></div>'.repeat(n); }

/** Home's list: useful projects (working, or with clips) before failed ones, newest first; cancelled ones stay on the Projects page. */
function recentJobs() {
  const useful = (j) => active(j) || (j.status === "done" && j.clips.length > 0);
  return S.jobs.filter((j) => j.status !== "cancelled")
    .map((j, i) => ({ j, i }))
    .sort((a, b) => (useful(b.j) - useful(a.j)) || (a.i - b.i))
    .slice(0, 5).map((x) => x.j);
}
function renderHome() {
  renderComposerMode();
  const box = $("#recent");
  const recent = recentJobs();
  $("#view-all").hidden = S.jobs.length <= recent.length;
  if (!S.loaded) return setHTML(box, skeletonRows(2));
  if (!S.jobs.length) return setHTML(box, `<p class="empty">No projects yet. Paste a link or choose a file above, and your first one shows up here.</p>`);
  if (!recent.length) return setHTML(box, `<p class="empty">Nothing recent. Cancelled projects are under View all.</p>`);
  setHTML(box, recent.map(rowHTML).join(""));
}
function renderProjects() {
  const box = $("#all-projects");
  if (!S.loaded) return setHTML(box, `<div class="rows">${skeletonRows(4)}</div>`);
  if (!S.jobs.length) return setHTML(box, `<p class="empty">No projects yet. <a href="#/">Start one</a>.</p>`);
  let html = "", day = null;
  for (const job of S.jobs) {
    const d = dayLabel(job.created);
    if (d !== day) { html += `${day ? "</div>" : ""}<h2 class="day">${esc(d)}</h2><div class="rows">`; day = d; }
    html += rowHTML(job);
  }
  setHTML(box, html + "</div>");
}

/* ------------------------------------------------------------------ composer */

function renderComposerMode() {
  const auto = S.mode === "auto";
  $$("#mode [role=radio]").forEach((b) => {
    const on = b.dataset.mode === S.mode;
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
  });
  $("#opts-manual").hidden = auto;
  $("#opts-auto").hidden = !auto;
  $("#auto-facts").hidden = !auto;
  $("#privacy").textContent = COPY[S.mode];
  const missingKey = auto && S.status && !S.status.gemini_key;
  $("#key-notice").hidden = !missingKey;
  const submit = $("#submit");
  if (!submit.dataset.busy) { submit.textContent = "Start"; submit.disabled = Boolean(missingKey); }
  $("#clips").textContent = String(S.clips);
  $$("[data-step]").forEach((b) => { b.disabled = (b.dataset.step < 0 && S.clips <= 1) || (b.dataset.step > 0 && S.clips >= 10); });
}
function setMode(mode, focus) {
  S.mode = mode;
  hideFormError();
  renderComposerMode();
  if (focus) $(`#mode [data-mode=${mode}]`).focus();
  try { localStorage.setItem("clipforge.mode", mode); } catch { /* ignore */ }
}
function updateLength() {
  const el = $("#length");
  const s = parseTime($("#start").value), e = parseTime($("#end").value);
  $("#start").setAttribute("aria-invalid", String(Number.isNaN(s)));
  $("#end").setAttribute("aria-invalid", String(Number.isNaN(e)));
  el.classList.remove("bad");
  if (Number.isNaN(s) || Number.isNaN(e)) { el.classList.add("bad"); el.textContent = "That time isn't in a format Quimzo reads"; }
  else if (s == null || e == null) el.textContent = "";
  else if (e <= s) { el.classList.add("bad"); el.textContent = "End must be after start"; $("#end").setAttribute("aria-invalid", "true"); }
  else el.textContent = `Clip length ${fmtTime(e - s)}`;
}
function setFile(file) {
  S.file = file;
  const has = Boolean(file);
  $("#file-chip").hidden = !has;
  $("#source").hidden = has;
  $("#pick").hidden = has;
  if (has) { $("#file-name").textContent = file.name; $("#file-size").textContent = `${(file.size / 1048576).toFixed(1)} MB`; }
  else $("#file").value = "";
  $("#source-field").classList.remove("invalid");
}
function showFormError(message, hint) { const box = $("#form-error"); box.innerHTML = errorHTML(message, hint); box.hidden = false; }
function hideFormError() { $("#form-error").hidden = true; $("#source-field").classList.remove("invalid"); }
function uploadFile(file, onProgress) {
  // Copies the file from the browser into this computer's outputs folder. Nothing leaves the machine.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", "/api/upload");
    xhr.setRequestHeader("X-Clipforge", "1");
    xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error((data && data.detail && data.detail.message) || `Copying the file failed (HTTP ${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Copying the file failed. Is Quimzo still running?"));
    xhr.send(file);
  });
}
async function onSubmit(e) {
  e.preventDefault();
  hideFormError();
  const source = $("#source").value.trim();
  if (!S.file && !source) {
    $("#source-field").classList.add("invalid");
    $("#source").focus();
    return showFormError("Add a video link or choose a video file.");
  }
  const body = { mode: S.mode, source };
  if (S.mode === "manual") {
    const s = parseTime($("#start").value), en = parseTime($("#end").value);
    if (s == null || en == null || Number.isNaN(s) || Number.isNaN(en) || en <= s) {
      updateLength();
      ($("#start").value.trim() && !Number.isNaN(s) ? $("#end") : $("#start")).focus();
      return showFormError(s == null || en == null ? "Enter a start time and an end time." : "Check the start and end times.",
        "Use seconds (90), minutes:seconds (1:30) or h:mm:ss. The end must be after the start.");
    }
    Object.assign(body, { start: $("#start").value.trim(), end: $("#end").value.trim(), captions: $("#captions").checked });
  } else {
    body.clips = S.clips;
    const st = await loadStatus(); // check the key before copying or downloading anything
    if (st && !st.gemini_key) return;
  }
  const submit = $("#submit");
  submit.dataset.busy = "1";
  submit.disabled = true;
  try {
    if (S.file) {
      submit.textContent = "Copying 0%";
      const up = await uploadFile(S.file, (f) => { submit.textContent = `Copying ${Math.round(f * 100)}%`; });
      body.upload_id = up.upload_id;
    }
    submit.textContent = "Starting…";
    const job = await api("POST", "/api/jobs", body);
    if (S.file) setFile(null);
    $("#source").value = "";
    S.prevStatus.set(job.id, job.status);
    await refresh();
    go(`#/job/${job.id}`);
  } catch (err) {
    showFormError(err.message, err.hint);
  } finally {
    delete submit.dataset.busy;
    renderComposerMode();
  }
}
/** Fill the form from a job that failed or was cancelled. */
function retry(job) {
  const p = job.params || {};
  setMode(job.mode);
  setFile(null);
  $("#source").value = job.retry_source || "";
  if (job.mode === "manual") {
    $("#start").value = p.start || "";
    $("#end").value = p.end || "";
    if (!$("#captions").disabled) $("#captions").checked = Boolean(p.captions);
    updateLength();
  } else {
    S.clips = p.clips || 5;
    renderComposerMode();
  }
  go("#/");
  if (!job.retry_source) toast("Choose the video file again, then press Start.");
  setTimeout(() => (job.retry_source ? $("#submit") : $("#pick")).focus(), 50);
}
function initComposer() {
  const radios = $$("#mode [role=radio]");
  radios.forEach((b, i) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
    b.addEventListener("keydown", (e) => {
      if (!["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"].includes(e.key)) return;
      e.preventDefault();
      const next = radios[(i + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : radios.length - 1)) % radios.length];
      setMode(next.dataset.mode, true);
    });
  });
  $("#pick").addEventListener("click", () => $("#file").click());
  $("#file").addEventListener("change", () => { const f = $("#file").files[0]; if (f) setFile(f); });
  $("#file-clear").addEventListener("click", () => { setFile(null); $("#source").focus(); });
  $("#source").addEventListener("input", () => $("#source-field").classList.remove("invalid"));
  $("#start").addEventListener("input", updateLength);
  $("#end").addEventListener("input", updateLength);
  $$("[data-step]").forEach((b) => b.addEventListener("click", () => { S.clips = Math.min(10, Math.max(1, S.clips + Number(b.dataset.step))); renderComposerMode(); }));
  $("#key-recheck").addEventListener("click", async () => {
    const btn = $("#key-recheck");
    btn.disabled = true;
    const st = await loadStatus();
    btn.disabled = false;
    toast(st && st.gemini_key ? "Gemini key found." : "Still no Gemini key. Check the file is named exactly .env");
  });
  $("#job-form").addEventListener("submit", onSubmit);
  try { const m = localStorage.getItem("clipforge.mode"); if (m === "auto" || m === "manual") S.mode = m; } catch { /* ignore */ }
  // Coming from the landing page's link box: /studio?source=...&mode=auto
  const q = new URLSearchParams(location.search);
  if (q.has("source") || q.has("mode")) {
    if (q.get("mode") === "auto" || q.get("mode") === "manual") S.mode = q.get("mode");
    $("#source").value = (q.get("source") || "").trim();
    history.replaceState(null, "", "/studio#/");
    setTimeout(() => ($("#source").value ? $("#submit") : $("#source")).focus(), 0);
  }
  renderComposerMode();
}

/* ------------------------------------------------------------------ Working: progress, waiting, failed, cancelled */

function stepsHTML(job) {
  const plan = job.plan || [];
  const cur = job.stage ? job.stage.index : 0;
  return plan.map((label, i) => {
    const n = i + 1;
    let st = "Next", cls = "";
    if (job.status === "done" || n < cur) { st = "Done"; cls = "done"; }
    else if (n === cur && job.status === "running") { st = "Now"; cls = "now"; }
    else if (n === cur && job.status === "error") { st = "Failed"; cls = "now"; }
    else if (n === cur && job.status === "cancelled") { st = "Stopped"; cls = "now"; }
    return `<li class="${cls}"${cls === "now" && job.status === "running" ? ' aria-current="step"' : ""}><span>${esc(label)}</span><span>${st}</span></li>`;
  }).join("");
}
function workKind(job) { return active(job) ? "active" : job.status; }
function buildWork(job) {
  const kind = workKind(job);
  const p = job.params || {};
  const what = job.mode === "manual" ? `Cut ${esc(p.start)}–${esc(p.end)} · ${p.captions ? "captions on" : "no captions"}` : `Find ${p.clips} clip${p.clips === 1 ? "" : "s"}`;
  const head = `<p class="work-title" data-title></p><p class="work-what">${what}${!job.source_title && isUrl(job.source_label) ? ` · ${esc(shortSource(job.source_label))}` : ""}</p>`;
  const log = `<div class="logbox" data-logbox hidden><pre data-log></pre></div>`;
  let html;
  if (kind === "active") {
    html = `<div class="work">
      <div>
        ${head}<h1 class="pct" data-pct role="status">0%</h1>
        <div class="meter" role="progressbar" aria-label="Job progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" data-meter>
          <div class="fill" data-fill></div>
        </div>
        <ol class="steps" data-steps aria-label="Steps"></ol>
        <div class="work-foot"><span data-activity aria-live="polite"></span>
          <span class="foot-links"><button type="button" class="linkish" data-act="log" aria-expanded="false">Show log</button><a href="#/">Start another</a>
            <button type="button" class="btn ghost small" data-act="cancel">Cancel job</button></span></div>
        ${log}
      </div>
      <div class="print" data-print aria-hidden="true"><div class="ph"><div class="shot"><div class="desk"></div><div class="fig"></div></div></div></div>
    </div>`;
  } else {
    const err = job.error || {};
    const msg = kind === "cancelled" ? ["You cancelled this job.", "Half-finished files were cleaned up. Nothing else was changed."]
      : kind === "done" ? ["The job finished but didn't produce any clips.", "Try a different video or a different part of it."]
      : err.friendly ? [err.friendly, null]  // plain-language version; the raw text is in Show log
      : [err.message || "Something went wrong.", err.hint];
    const word = kind === "cancelled" ? "Cancelled." : kind === "done" ? "No clips." : "Failed.";
    html = `<div class="work ended">
      ${head}<h1 class="ended-title">${word}</h1>
      <div class="errbox" role="${kind === "error" ? "alert" : "status"}">${errorHTML(msg[0], msg[1])}</div>
      <div class="work-actions">
        <button type="button" class="btn" data-act="retry">Edit and retry</button>
        <button type="button" class="btn ghost" data-act="log" aria-expanded="false">Show log</button>
        <button type="button" class="btn ghost" data-act="remove">Remove project</button>
      </div>
      <ol class="steps" data-steps aria-label="Steps"></ol>
      ${log}</div>`;
  }
  $("#v-work").innerHTML = html;
  S.work = { id: job.id, kind };
}
function renderWork(job) {
  if (!S.work || S.work.id !== job.id || S.work.kind !== workKind(job)) buildWork(job);
  const root = $("#v-work");
  $("[data-title]", root).textContent = jobTitle(job);
  setHTML($("[data-steps]", root), stepsHTML(job));
  if (active(job)) {
    const pct = job.status === "running" ? Math.floor(job.percent || 0) : 0;
    $("[data-pct]", root).textContent = `${pct}%`;
    $("[data-fill]", root).style.setProperty("--p", String(pct / 100));
    $("[data-print]", root).style.setProperty("--p", String(pct / 100));
    $("[data-meter]", root).setAttribute("aria-valuenow", String(pct));
    const stage = stageName(job);
    $("[data-meter]", root).setAttribute("aria-valuetext", `${pct}%${stage ? `, ${stage}` : ""}`);
    $("[data-activity]", root).textContent = job.status === "queued"
      ? "Waiting in line. It starts when the project before it finishes."
      : job.activity ? `${stage ? stage + ": " : ""}${job.activity}` : `${stage || "Starting"}…`;
  }
  updateLog(root, job);
}
function updateLog(root, job) {
  const pre = $("[data-log]", root);
  if (!pre) return;
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
  const text = (job.log || []).join("\n") || "Nothing logged yet.";
  if (pre.textContent !== text) { pre.textContent = text; if (atBottom) pre.scrollTop = pre.scrollHeight; }
}

/* ------------------------------------------------------------------ Review */

function buildReview(job) {
  const scored = job.clips.some((c) => c.score != null);
  const heading = job.mode === "manual" ? "Your cut" : scored ? "Ranked by score" : "Clips";
  $("#v-review").innerHTML = `<div class="review">
    <nav class="pane clips" aria-label="Clips"><h2 class="lbl">${heading}</h2><div data-strip></div><div class="clip-list" data-list></div></nav>
    <section class="stage" aria-label="Preview" data-stage></section>
    <aside class="pane det" aria-label="Clip details" data-det></aside>
  </div>`;
  S.review = { id: job.id };
}
function renderReview(job) {
  if (!S.review || S.review.id !== job.id) buildReview(job);
  const R = S.review, root = $("#v-review");
  const c = job.clips.find((x) => x.n === S.route.clipN) || job.clips[0];

  const listSig = `${c.n}|${job.clips.map((x) => x.status).join()}`;
  if (R.listSig !== listSig) {
    R.listSig = listSig;
    $("[data-list]", root).innerHTML = job.clips.map((x) => {
      const len = clipLen(x);
      return `<button type="button" class="cl" data-clip="${x.n}"${x.n === c.n ? ' aria-current="true"' : ""} data-s="${x.status}">
        <span><strong>${esc(clipTitle(job, x))}</strong><span class="mono">${len != null ? fmtTime(len) : ""}${len != null ? " · " : ""}${statusWord(x.status)}</span></span>
        ${x.score != null ? `<span class="score" title="Gemini's score out of 100">${x.score}</span>` : ""}</button>`;
    }).join("");
    if (job.mode === "auto" && job.source_duration) {
      const d = job.source_duration;
      $("[data-strip]", root).innerHTML = `<div class="srcstrip" aria-hidden="true">
        <div class="scale mono"><span>0:00</span><span>Source</span><span>${fmtTime(d)}</span></div>
        <div class="strip">${job.clips.map((x) => `<span class="seg${x.n === c.n ? " on" : ""}" data-clip="${x.n}" title="Clip ${x.n}: ${fmtTime(x.start)}–${fmtTime(x.end)}" style="left:${(x.start / d * 100).toFixed(2)}%;width:${((x.end - x.start) / d * 100).toFixed(2)}%"></span>`).join("")}</div></div>`;
    }
  }
  const stageKey = `${c.n}|${c.exists}`;
  if (R.stageKey !== stageKey) {
    R.stageKey = stageKey;
    stopVideo();
    $("[data-stage]", root).innerHTML = stageHTML(job, c);
    initPlayer(job, c);
  }
  const frame = $("[data-frame]", root);
  frame.dataset.s = c.status;
  const flag = $("[data-flag]", root);
  flag.hidden = c.status === "pending";
  flag.textContent = c.status === "approved" ? "Approved" : c.status === "rejected" ? "Rejected" : "";

  const detKey = `${c.n}`;
  if (R.detKey !== detKey) {
    R.detKey = detKey;
    $("[data-det]", root).innerHTML = detHTML(job, c);
    const sheet = $("[data-sheet]", root);
    if (sheet) {
      if (sheet.open) loadContact(job);
      sheet.addEventListener("toggle", () => { if (sheet.open) loadContact(S.byId.get(job.id) || job); });
    }
  }
  updateDecide(job, c);
  updateLog(root, job);
}
function stageHTML(job, c) {
  const base = `/api/jobs/${job.id}/clips/${c.n}`;
  const len = clipLen(c);
  return `<div class="frame-wrap"><div class="frame" data-frame>
      ${c.exists
        ? `<video src="${base}/video" poster="${base}/poster" preload="metadata" playsinline aria-label="Clip ${c.n} preview"></video>`
        : `<p class="missing">This clip's file was moved or deleted:<br><span class="mono">${esc(c.name)}</span></p>`}
      <span class="flag" data-flag hidden></span>
    </div></div>
    <div class="controls">
      <button type="button" class="iconb play" data-play aria-label="Play">${SVG.play}</button>
      <div class="scrub" role="slider" tabindex="0" aria-label="Timeline" aria-valuemin="0" aria-valuemax="${Math.round(len || 0)}" aria-valuenow="0" aria-valuetext="0:00">
        <div class="wave" aria-hidden="true"></div><div class="wave lit" aria-hidden="true"></div><span class="head" aria-hidden="true"></span>
      </div>
      <span class="time mono"><span data-now>0:00</span> / ${len != null ? fmtTime(len) : "0:00"}</span>
      <button type="button" class="iconb" data-mute aria-label="Mute">${SVG.vol}</button>
      <button type="button" class="iconb" data-full aria-label="Full screen">${SVG.full}</button>
    </div>`;
}
function detHTML(job, c) {
  const len = clipLen(c);
  const facts = [`${fmtTime(c.start)}–${fmtTime(c.end)} of the video`];
  if (len != null) facts.push(`${Math.round(len)}s`);
  facts.push("1080×1920");
  const lines = c.caption_lines;
  const transcript = lines && lines.length
    ? `<div class="sec"><h3>Transcript</h3><div class="transcript" data-caps>${lines.map(([s, e, t], i) =>
        `<button type="button" data-cap="${i}" data-s="${s}" data-e="${e}"><span class="mono">${fmtTime(s)}</span><span class="t">${esc(t)}</span></button>`).join("")}</div></div>`
    : `<div class="sec"><h3>Transcript</h3><p class="muted">${c.captions === false ? ((job.params || {}).captions || job.mode === "auto" ? "No speech was found in this clip, so there's no transcript." : "Captions were off for this clip, so there's no transcript.") : "No transcript was saved for this clip (it was made by an older version). Its captions are still in the video."}</p></div>`;
  const multi = job.clips.length > 1;
  const sheet = job.has_contact
    ? `<details class="fold" data-sheet><summary>${multi ? "Where these clips come from" : "Frames from this clip"}</summary>
         <div data-sheet-body><p class="muted">Loading frames…</p></div></details>`
    : "";
  return `<div class="det-body">
      <div class="det-pos mono"><span>Clip ${c.n} of ${job.clips.length}</span>
        <span class="navs"><button type="button" class="iconb sm" data-nav="-1" aria-label="Previous clip (J)"${c.n <= 1 ? " disabled" : ""}>${SVG.left}</button><button type="button" class="iconb sm" data-nav="1" aria-label="Next clip (K)"${c.n >= job.clips.length ? " disabled" : ""}>${SVG.right}</button></span></div>
      <div class="sec first"><h2 class="clip-title">${esc(clipTitle(job, c))}</h2>
        <p class="facts mono">${facts.map(esc).join(" · ")}${c.score != null ? ` · <strong>Score ${c.score}</strong>` : ""}</p></div>
      ${c.hook ? `<div class="sec"><h3>Hook</h3><p class="hook">“${esc(c.hook)}”</p></div>` : ""}
      ${c.reason ? `<div class="sec"><h3>Why this moment</h3><p>${esc(c.reason)}</p></div>` : ""}
      ${c.note ? `<p class="note mono">Adjusted: ${esc(c.note)}</p>` : ""}
      ${transcript}
      ${sheet}
      <details class="fold" data-logfold><summary>Log</summary><div class="logbox"><pre data-log></pre></div></details>
      <div class="sec"><h3>File</h3><p class="mono file" data-file>${esc(c.name)}</p>
        <div class="quiet-actions"><button type="button" class="linkish" data-act="open">Open output folder</button><button type="button" class="linkish" data-act="remove">Remove project from list</button></div></div>
    </div>
    <div class="det-foot">
      <div class="decide">
        <button type="button" class="btn ghost" data-decide="rejected" aria-pressed="false"><span>Reject</span><kbd>X</kbd></button>
        <button type="button" class="btn" data-decide="approved" aria-pressed="false"><span>Approve</span><kbd>A</kbd></button>
      </div>
      <a class="btn ghost full" data-dl href="/api/jobs/${job.id}/clips/${c.n}/download" download><span>Download clip</span><kbd>D</kbd></a>
    </div>`;
}
function updateDecide(job, c) {
  const det = $("[data-det]");
  if (!det) return;
  const a = $("[data-decide=approved]", det), r = $("[data-decide=rejected]", det), dl = $("[data-dl]", det);
  a.setAttribute("aria-pressed", String(c.status === "approved"));
  $("span", a).textContent = c.status === "approved" ? "Approved" : "Approve";
  r.setAttribute("aria-pressed", String(c.status === "rejected"));
  $("span", r).textContent = c.status === "rejected" ? "Rejected" : "Reject";
  const ok = c.status === "approved" && c.exists;
  dl.setAttribute("aria-disabled", String(!ok));
  dl.title = ok ? `Download ${c.name}` : "Approve this clip to download it";
}

/* frames (contact sheet) */
async function loadContact(job) {
  let info = S.contacts.get(job.id);
  if (info === undefined) {
    S.contacts.set(job.id, "loading");
    try { info = await api("GET", `/api/jobs/${job.id}/contact`); } catch { info = null; }
    S.contacts.set(job.id, info);
  } else if (info === "loading") return;
  if (S.review && S.review.id === job.id) drawContact(S.byId.get(job.id) || job, info);
}
function drawContact(job, info) {
  const body = $("[data-sheet-body]");
  if (!body) return;
  if (!info || !info.times || !info.times.length) { body.innerHTML = '<p class="muted">No frames available for this project.</p>'; return; }
  const { cols, rows, tile } = info;
  const source = info.kind === "source";
  const owner = (t) => (source ? job.clips.find((c) => t >= c.start && t <= c.end) : null);
  let html = "";
  info.times.forEach((t, i) => {
    const col = i % cols, row = Math.floor(i / cols);
    const x = cols > 1 ? (col / (cols - 1)) * 100 : 0, y = rows > 1 ? (row / (rows - 1)) * 100 : 0;
    const c = owner(t);
    const img = `<span class="cell-img" style="aspect-ratio:${tile[0]}/${tile[1]};background-image:url('${info.url}');background-size:${cols * 100}% ${rows * 100}%;background-position:${x}% ${y}%"></span><span class="cell-t mono">${fmtTime(t)}${c ? ` · ${c.n}` : ""}</span>`;
    html += c ? `<button type="button" class="cell in" data-clip="${c.n}" aria-label="Clip ${c.n} at ${fmtTime(t)}">${img}</button>` : `<span class="cell">${img}</span>`;
  });
  body.innerHTML = `${source ? `<p class="muted">${info.times.length} frames across the whole video. Outlined frames are inside a picked clip.</p>` : ""}<div class="sheet ${source ? "wide" : "tall"}">${html}</div>`;
}

/* ------------------------------------------------------------------ player */

function stopVideo() {
  if (S.video) { S.video.pause(); S.video = null; }
  document.body.classList.remove("is-playing");
}
function initPlayer(job, clip) {
  const root = $("[data-stage]");
  const video = $("video", root);
  const scrub = $(".scrub", root);
  // Real waveform drawn as the design's tick marks: one 2px bar every ~7px, loudest peak per bucket.
  const drawBars = () => {
    if (!scrub.isConnected) return;
    const peaks = clip.peaks && clip.peaks.length ? clip.peaks : null;
    const n = Math.max(12, Math.floor(scrub.clientWidth / 7));
    const out = [];
    for (let i = 0; i < n; i++) {
      if (!peaks) { out.push(1); continue; }
      const a = Math.floor((i * peaks.length) / n), b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
      out.push(Math.max(...peaks.slice(a, b)));
    }
    const bars = out.map((v) => `<i style="--h:${Math.max(0.12, v).toFixed(3)}"></i>`).join("");
    $$(".wave", root).forEach((w) => { w.innerHTML = bars; });
    scrub.classList.toggle("flat", !peaks);
  };
  drawBars();
  if ("ResizeObserver" in window) {
    let lastW = scrub.clientWidth;
    new ResizeObserver(() => { if (Math.abs(scrub.clientWidth - lastW) > 6) { lastW = scrub.clientWidth; drawBars(); } }).observe(scrub);
  }
  if (clip.exists && (!clip.peaks || !clip.peaks.length)) {
    api("GET", `/api/jobs/${job.id}/clips/${clip.n}/peaks`).then((d) => {
      if (!d.peaks || !d.peaks.length || !scrub.isConnected) return;
      clip.peaks = d.peaks;
      drawBars();
    }).catch(() => {});
  }
  if (!video) {
    $$("[data-play], [data-full], [data-mute]", root).forEach((b) => { b.disabled = true; });
    scrub.removeAttribute("tabindex");
    return;
  }
  S.video = video;
  try { video.muted = localStorage.getItem("clipforge.muted") === "1"; } catch { /* ignore */ }
  const lit = $(".wave.lit", root), head = $(".head", root), now = $("[data-now]", root), btn = $("[data-play]", root), mute = $("[data-mute]", root);
  let raf = 0, lastCap = -1;
  const duration = () => (isFinite(video.duration) && video.duration > 0 ? video.duration : clipLen(clip) || 0);
  const paintMute = () => { mute.innerHTML = video.muted ? SVG.mute : SVG.vol; mute.setAttribute("aria-label", video.muted ? "Unmute" : "Mute"); };
  const paint = () => {
    const d = duration(), t = video.currentTime;
    const p = d ? Math.min(1, t / d) : 0;
    lit.style.clipPath = `inset(0 ${(100 - p * 100).toFixed(3)}% 0 0)`;
    head.style.left = `${(p * 100).toFixed(3)}%`;
    now.textContent = fmtTime(t);
    scrub.setAttribute("aria-valuenow", String(Math.round(t)));
    scrub.setAttribute("aria-valuetext", `${fmtTime(t)} of ${fmtTime(d)}`);
    // Highlight the transcript line being spoken.
    const caps = $$("[data-cap]");
    let idx = -1;
    caps.forEach((el, i) => { if (t >= Number(el.dataset.s) && t < Number(el.dataset.e) + 0.05) idx = i; });
    if (idx !== lastCap) {
      caps.forEach((el, i) => el.classList.toggle("active", i === idx));
      const box = $("[data-caps]");
      if (idx >= 0 && box) {
        const el = caps[idx];
        if (el.offsetTop < box.scrollTop || el.offsetTop + el.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = el.offsetTop - box.clientHeight / 3;
      }
      lastCap = idx;
    }
  };
  const loop = () => { paint(); raf = requestAnimationFrame(loop); };
  const setPlaying = (on) => {
    document.body.classList.toggle("is-playing", on);
    btn.innerHTML = on ? SVG.pause : SVG.play;
    btn.setAttribute("aria-label", on ? "Pause" : "Play");
    cancelAnimationFrame(raf);
    if (on) loop(); else paint();
  };
  paintMute();
  video.addEventListener("play", () => setPlaying(true));
  video.addEventListener("pause", () => setPlaying(false));
  video.addEventListener("ended", () => setPlaying(false));
  video.addEventListener("loadedmetadata", paint);
  video.addEventListener("seeked", paint);
  video.addEventListener("click", togglePlay);
  video.addEventListener("dblclick", () => video.requestFullscreen && video.requestFullscreen());
  btn.addEventListener("click", togglePlay);
  $("[data-full]", root).addEventListener("click", () => video.requestFullscreen && video.requestFullscreen());
  mute.addEventListener("click", () => {
    video.muted = !video.muted;
    paintMute();
    try { localStorage.setItem("clipforge.muted", video.muted ? "1" : "0"); } catch { /* ignore */ }
  });
  const seekTo = (x) => { const r = scrub.getBoundingClientRect(); video.currentTime = Math.min(1, Math.max(0, (x - r.left) / r.width)) * duration(); paint(); };
  scrub.addEventListener("pointerdown", (e) => {
    scrub.setPointerCapture(e.pointerId);
    seekTo(e.clientX);
    const move = (ev) => seekTo(ev.clientX);
    const up = () => { scrub.removeEventListener("pointermove", move); scrub.removeEventListener("pointerup", up); };
    scrub.addEventListener("pointermove", move);
    scrub.addEventListener("pointerup", up);
  });
  scrub.addEventListener("keydown", (e) => {
    const d = duration(), step = e.shiftKey ? 5 : 1;
    let t = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") t = video.currentTime + step;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") t = video.currentTime - step;
    else if (e.key === "Home") t = 0;
    else if (e.key === "End") t = d;
    else if (e.key === " ") { e.preventDefault(); togglePlay(); return; }
    if (t == null) return;
    e.preventDefault();
    video.currentTime = Math.min(d, Math.max(0, t));
    paint();
  });
}
function togglePlay() { const v = S.video; if (!v) return; if (v.paused) v.play().catch(() => {}); else v.pause(); }

/* ------------------------------------------------------------------ actions */

async function setClipStatus(job, n, target) {
  const clip = job.clips.find((c) => c.n === n);
  if (!clip || job.status !== "done") return;
  const next = clip.status === target ? "pending" : target; // press again to undo
  const before = clip.status;
  clip.status = next;
  if (next === "rejected" && S.video) S.video.pause();
  render();
  try { await api("POST", `/api/jobs/${job.id}/clips/${n}/status`, { status: next }); }
  catch (err) { clip.status = before; render(); toast(err.message); }
}
function stepClip(delta) {
  const job = currentJob();
  if (!job || !job.clips.length) return;
  const cur = S.route.clipN || 0;
  const n = Math.min(job.clips.length, Math.max(1, cur + delta));
  if (n !== cur) go(`#/job/${job.id}/clip/${n}`, true);
}
function stepJob(delta) {
  if (!S.jobs.length) return;
  const i = S.jobs.findIndex((j) => j.id === S.route.jobId);
  const next = S.jobs[Math.min(S.jobs.length - 1, Math.max(0, (i < 0 ? -1 : i) + delta))] || S.jobs[0];
  if (next) go(`#/job/${next.id}`);
}
async function openFolder(job) {
  try { await api("POST", `/api/jobs/${job.id}/open-folder`); toast("Opened the output folder."); }
  catch (err) { toast(err.message); }
}
function downloadSelected() {
  const job = currentJob();
  const clip = job && job.clips.find((c) => c.n === S.route.clipN);
  if (!clip) return;
  if (clip.status !== "approved" || !clip.exists) return toast("Approve this clip first (A), then download it.");
  const a = document.createElement("a");
  a.href = `/api/jobs/${job.id}/clips/${clip.n}/download`;
  a.download = clip.name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}
async function handleAct(act, btn) {
  if (act === "setup") return $("#setup").showModal();
  if (act === "keys") return $("#keys").showModal();
  const job = currentJob();
  if (!job) return;
  if (act === "open") return openFolder(job);
  if (act === "retry") return retry(job);
  if (act === "log") {
    const fold = $("[data-logfold]");
    if (fold) { fold.open = true; fold.scrollIntoView({ block: "nearest" }); return; }
    const box = $("[data-logbox]");
    if (!box) return;
    box.hidden = !box.hidden;
    btn.textContent = box.hidden ? "Show log" : "Hide log";
    btn.setAttribute("aria-expanded", String(!box.hidden));
    if (!box.hidden) { const pre = $("pre", box); pre.scrollTop = pre.scrollHeight; box.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
    return;
  }
  if (act === "cancel") {
    btn.disabled = true;
    try { await api("POST", `/api/jobs/${job.id}/cancel`); toast("Cancelling…"); } catch (err) { toast(err.message); btn.disabled = false; }
    return refresh();
  }
  if (act === "remove") {
    try { await api("DELETE", `/api/jobs/${job.id}`); }
    catch (err) { return toast(err.message); }
    S.contacts.delete(job.id);
    go("#/");
    await refresh();
    toast("Removed from the list. The files are still on disk.");
  }
}
function initActions() {
  document.addEventListener("click", (e) => {
    const dl = e.target.closest("[data-dl][aria-disabled=true]");
    if (dl) { e.preventDefault(); return toast("Approve this clip first (A), then download it."); }
    const job = currentJob();
    const pick = e.target.closest("[data-clip]");
    if (pick && job) return go(`#/job/${job.id}/clip/${pick.dataset.clip}`, true);
    const d = e.target.closest("[data-decide]");
    if (d && job) return setClipStatus(job, S.route.clipN, d.dataset.decide);
    const nav = e.target.closest("[data-nav]");
    if (nav) return stepClip(Number(nav.dataset.nav));
    const cap = e.target.closest("[data-cap]");
    if (cap && S.video) { S.video.currentTime = Number(cap.dataset.s) + 0.01; S.video.play().catch(() => {}); return; }
    const btn = e.target.closest("[data-act]");
    if (btn) handleAct(btn.dataset.act, btn);
  });
  for (const dlg of $$("dialog")) {
    dlg.addEventListener("click", (e) => { if (e.target === dlg || e.target.closest("[data-close]")) dlg.close(); });
  }
  const keys = $("#keys");
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || $$("dialog").some((d) => d.open)) return;
    const t = e.target;
    if (t.closest && t.closest("input, textarea, select, [contenteditable=true], [role=slider], [role=radiogroup]")) return;
    const job = currentJob();
    const k = e.key;
    if (k === "?") { e.preventDefault(); keys.showModal(); return; }
    if (k === "n" || k === "N") { e.preventDefault(); go("#/"); setTimeout(() => $("#source").focus(), 0); return; }
    if (k === "[") return stepJob(-1);
    if (k === "]") return stepJob(1);
    if (!job) return;
    if (k === "o" || k === "O") { if (job.status === "done") openFolder(job); return; }
    if (job.status !== "done" || !job.clips.length) return;
    if (k === "ArrowRight" || k === "k" || k === "K") { e.preventDefault(); return stepClip(1); }
    if (k === "ArrowLeft" || k === "j" || k === "J") { e.preventDefault(); return stepClip(-1); }
    if (!S.route.clipN) return;
    if (k === " ") {
      if (t.closest && t.closest("button:not(.cl):not([data-cap]), a, summary")) return; // Space still presses focused controls
      e.preventDefault();
      return togglePlay();
    }
    if (k === "a" || k === "A") return setClipStatus(job, S.route.clipN, "approved");
    if (k === "x" || k === "X") return setClipStatus(job, S.route.clipN, "rejected");
    if (k === "d" || k === "D") return downloadSelected();
  });
}

/* ------------------------------------------------------------------ data */

async function refresh() {
  let jobs;
  try { jobs = await api("GET", "/api/jobs"); }
  catch { $("#offline").hidden = false; S.statusError = true; S.barSig = null; renderBar(); schedule(4000); return; }
  if (!$("#offline").hidden || S.statusError) { $("#offline").hidden = true; if (S.statusError) loadStatus(); }
  for (const j of jobs) {
    const before = S.prevStatus.get(j.id);
    if (before && before !== j.status) {
      if (j.status === "done") toast(`${jobTitle(j)} is ready: ${j.clips.length} clip${j.clips.length === 1 ? "" : "s"} to review.`);
      else if (j.status === "error") toast(`${jobTitle(j)} didn't finish. Open it to see why.`);
    }
    S.prevStatus.set(j.id, j.status);
  }
  S.jobs = jobs;
  S.byId = new Map(jobs.map((j) => [j.id, j]));
  S.loaded = true;
  render();
  schedule(jobs.some(active) ? 1000 : 0);
}
function schedule(ms) { clearTimeout(S.pollTimer); S.pollTimer = ms ? setTimeout(refresh, ms) : null; }

document.addEventListener("DOMContentLoaded", () => {
  initComposer();
  initActions();
  S.route = parseHash();
  window.addEventListener("hashchange", onRoute);
  const placeholder = () => { $("#source").placeholder = mobile.matches ? "Paste a video link or file path" : "Paste a video link or C:\\Videos\\talk.mp4"; };
  placeholder();
  mobile.addEventListener("change", () => { placeholder(); render(); });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { loadStatus(); refresh(); } });
  render();
  loadStatus();
  refresh();
});
