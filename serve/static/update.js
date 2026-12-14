/* Version checks and release notes use the local Python backend. */
"use strict";

(function () {
  // 组件键、更新日志路径和本地版本接口。
  const COMPONENT = "datamark";
  const VERSION_API = "api/health";
  const VERSION_KEY = "version";

  const REPO = "ZJU-TrustAID/DataMark";
  let localVersion = "";
  let startedAt = null;
  let latest = null;
  let pill = null;

  const labels = {
    "app.title": ["DataMark · 数据集水印工作台", "DataMark · Dataset Watermarking Workbench"],
    "update.updating": ["正在更新…", "Updating…"],
    "update.done_restart": ["更新完成，正在重启工具包…", "Update complete; restarting the toolkit…"],
    "update.latest": ["已是最新版本", "Already up to date"],
    "update.failed": ["更新失败：{message}", "Update failed: {message}"],
    "update.not_reloaded": ["更新完成，请手动刷新页面。", "Update complete. Please refresh the page."],
    "update.pill.new": ["新版本 v{latest} · 查看", "New version v{latest} · View"],
    "update.pill.title_new": ["点击查看更新日志", "View changelog"],
    "update.pill.title_check": ["点击检查更新", "Check for updates"],
    "update.checking": ["正在检查更新…", "Checking for updates…"],
    "update.check_failed": ["检查更新失败（网络不可达）", "Update check failed (offline)"],
    "update.modal.title": ["{label} · 更新", "{label} · Updates"],
    "update.modal.line": ["当前版本 <strong>v{local}</strong> → 最新版本 <strong class=\"tupd-warn\">v{latest}</strong>", "Current version <strong>v{local}</strong> → Latest version <strong class=\"tupd-warn\">v{latest}</strong>"],
    "update.modal.hint": ["更新方式：点击「一键更新」，本机拉取源码并重启。依赖有变化时按 README 重装。以下为更新日志：", "Click Update Now to pull the source and restart. Reinstall changed dependencies per the README. Changelog:"],
    "update.modal.loading": ["更新日志加载中…", "Loading changelog…"],
    "update.modal.load_failed": ["更新日志加载失败。", "Failed to load changelog."],
    "update.btn.one_click": ["一键更新", "Update Now"],
    "update.btn.ignore": ["忽略此版本", "Ignore This Version"],
    "update.ignored": ["已忽略该版本", "Version ignored"],
    "update.btn.close": ["关闭", "Close"],
  };

  function tr(key, params) {
    const pair = labels[key];
    let value = pair ? pair[document.documentElement.lang === "en" ? 1 : 0] : key;
    for (const [name, replacement] of Object.entries(params || {})) {
      value = value.replaceAll(`{${name}}`, String(replacement));
    }
    return value;
  }
  const request = (url, options) => (typeof apiFetch === "function" ? apiFetch(url, options) : fetch(url, options));


  // 匿名安装 ID：cookie 在同一主机的不同端口间共享，localStorage 仅作回退；
  // 只用于官网去重计数，不包含设备信息。清除 cookie 会生成新 ID。
  function installId() {
    const name = "trustllm_install_id";
    const saved = document.cookie.split("; ").find((row) => row.startsWith(`${name}=`));
    let value = saved ? decodeURIComponent(saved.slice(name.length + 1)) : localStorage.getItem("trustllm.install_id");
    if (!value || !/^[A-Za-z0-9][A-Za-z0-9_.:-]{7,127}$/.test(value)) {
      value = (crypto.randomUUID && crypto.randomUUID()) || `tk-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    }
    localStorage.setItem("trustllm.install_id", value);
    if (!saved) document.cookie = `${name}=${encodeURIComponent(value)}; path=/; max-age=31536000; SameSite=Lax`;
    return value;
  }

  const esc = (value) => String(value).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function compareVersions(a, b) {
    const parse = (v) => String(v).replace(/^v/i, "").split(".").map((n) => parseInt(n, 10) || 0);
    const left = parse(a);
    const right = parse(b);
    for (let i = 0; i < Math.max(left.length, right.length); i += 1) {
      const diff = (left[i] || 0) - (right[i] || 0);
      if (diff) return diff;
    }
    return 0;
  }

  function hasUpdate() {
    if (!latest || !localVersion) return false;
    if (compareVersions(latest, localVersion) <= 0) return false;
    const ignored = localStorage.getItem(`update.ignored.${COMPONENT}`);
    if (ignored && compareVersions(latest, ignored) <= 0) return false;
    return true;
  }

  const updateEnglish = () => document.documentElement.lang.startsWith("en");
  let checkError = "";

  async function updateMetadata(path, params) {
    const response = await fetch("api/" + path + "?" + new URLSearchParams(params), {
      cache: "no-store", signal: AbortSignal.timeout(20000),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "SITE_ERROR");
    return data;
  }

  async function fetchLatestVersion() {
    const forced = localStorage.getItem("update.test.remote");
    if (forced) return forced;
    try {
      const data = await updateMetadata("check-update", { i: installId(), v: localVersion });
      if (!data[COMPONENT]) throw new Error("MISSING_VERSION");
      return data[COMPONENT];
    } catch (err) {
      const messages = {
        SITE_TIMEOUT: ["连接官网超时，请检查服务器代理", "Website timed out. Check the server proxy."],
        SITE_UNREACHABLE: ["服务器无法连接官网", "The server cannot reach the website."],
        SITE_ERROR: ["官网版本服务暂时不可用", "Version service unavailable."],
        MISSING_VERSION: ["未获取到此组件的版本", "Component version unavailable."],
      };
      checkError = (messages[err.message] || ["无法连接工具包后端", "Cannot reach the toolkit server."])[updateEnglish() ? 1 : 0];
      return null;
    }
  }

  async function loadReleaseNotes(box, from, to) {
    const en = updateEnglish();
    box.textContent = en ? "Loading…" : "正在加载更新日志…";
    try {
      const data = await updateMetadata("changelog", { from, to, lang: en ? "en" : "zh" });
      box.classList.remove("tupd-muted");
      box.innerHTML = mdToHtmlLight(data.changelog);
    } catch {
      box.textContent = en ? "Release notes unavailable. " : "更新日志暂时无法加载。";
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "tupd-btn";
      retry.textContent = en ? "Retry" : "重新加载";
      retry.onclick = () => loadReleaseNotes(box, from, to);
      box.append(retry);
    }
  }

  async function oneClickUpdate(node) {
    const old = node.textContent;
    node.disabled = true;
    node.textContent = tr("update.updating");
    try {
      const response = await request("api/update", {
        method: "POST",
        cache: "no-store",
        headers: { "content-type": "application/json", "X-TrustLLM-Update": "1" },
        body: JSON.stringify({ install_id: installId() }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.ok) throw new Error(data.detail || data.message || data.error || `HTTP ${response.status}`);
      if (data.updated) {
        toast(tr("update.done_restart"));
        waitForRestart();
      } else {
        toast(tr("update.latest"));
        node.disabled = false;
        node.textContent = old;
      }
    } catch (err) {
      toast(tr("update.failed", { message: err.message }));
      node.disabled = false;
      node.textContent = old;
    }
  }

  async function waitForRestart() {
    await new Promise((resolve) => setTimeout(resolve, 2000));
    for (let attempt = 0; attempt < 45; attempt += 1) {
      try {
        const response = await fetch(VERSION_API, { cache: "no-store" });
        if (response.ok) {
          const data = await response.json();
          if (data.started_at && data.started_at !== startedAt) {
            location.reload();
            return;
          }
        }
      } catch (err) { /* 服务仍在重启 */ }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    toast(tr("update.not_reloaded"));
  }

  function toast(message) {
    document.querySelectorAll(".tupd-toast").forEach((node) => node.remove());
    const node = document.createElement("div");
    node.className = "tupd-toast";
    node.textContent = message;
    document.body.append(node);
    setTimeout(() => node.remove(), 2600);
  }

  function renderPill() {
    const outOfDate = hasUpdate();
    pill.className = "tupd-pill" + (outOfDate ? " tupd-pill-update" : "");
    pill.textContent = outOfDate ? tr("update.pill.new", { latest }) : `v${localVersion}`;
    pill.title = outOfDate ? tr("update.pill.title_new") : tr("update.pill.title_check");
  }

  async function checkUpdate() {
    latest = await fetchLatestVersion();
    renderPill();
    return latest;
  }

  async function onPillClick() {
    if (hasUpdate()) {
      openModal();
      return;
    }
    toast(tr("update.checking"));
    const found = await checkUpdate();
    if (found && hasUpdate()) openModal();
    else if (found) toast(tr("update.latest"));
    else toast(checkError);
  }

  /* 极简安全渲染：先整体转义，再仅识别标题 / 列表 / 加粗 / 行内代码 / 链接。 */
  function inlineMd(text) {
    return esc(text)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }

  function mdToHtmlLight(markdown) {
    const lines = String(markdown).replace(/\r\n/g, "\n").split("\n");
    const html = [];
    let inList = false;
    const closeList = () => { if (inList) { html.push("</ul>"); inList = false; } };
    for (const line of lines) {
      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        closeList();
        html.push(`<div class="tupd-h">${inlineMd(heading[2])}</div>`);
        continue;
      }
      const bullet = line.match(/^\s*[-*]\s+(.*)$/);
      if (bullet) {
        if (!inList) { html.push("<ul>"); inList = true; }
        html.push(`<li>${inlineMd(bullet[1])}</li>`);
        continue;
      }
      closeList();
      if (line.trim() === "") continue;
      html.push(`<p>${inlineMd(line.trim())}</p>`);
    }
    closeList();
    return html.join("\n");
  }

  function button(label, onClick) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "tupd-btn";
    node.textContent = label;
    node.addEventListener("click", onClick);
    return node;
  }

  function openModal() {
    document.querySelectorAll(".tupd-mask").forEach((node) => node.remove());
    const mask = document.createElement("div");
    mask.className = "tupd-mask";
    mask.addEventListener("click", (event) => { if (event.target === mask) mask.remove(); });

    const head = document.createElement("div");
    head.className = "tupd-head";
    const title = document.createElement("h3");
    title.textContent = tr("update.modal.title", { label: tr("app.title") });
    const closeX = document.createElement("button");
    closeX.type = "button";
    closeX.className = "tupd-close";
    closeX.textContent = "×";
    closeX.addEventListener("click", () => mask.remove());
    head.append(title, closeX);

    const body = document.createElement("div");
    body.className = "tupd-body";
    const line = document.createElement("p");
    line.innerHTML = tr("update.modal.line", { local: esc(localVersion), latest: esc(latest) });
    const hint = document.createElement("p");
    hint.className = "tupd-muted";
    hint.innerHTML = tr("update.modal.hint");
    const log = document.createElement("div");
    log.className = "tupd-log tupd-muted";
    log.textContent = tr("update.modal.loading");
    body.append(line, hint, log);

    const foot = document.createElement("div");
    foot.className = "tupd-foot";
    const github = document.createElement("a");
    github.className = "tupd-btn";
    github.href = `https://github.com/${REPO}/releases`;
    github.target = "_blank";
    github.rel = "noopener";
    github.textContent = "GitHub Releases ↗";
    foot.append(
      github,
      button(tr("update.btn.one_click"), (event) => oneClickUpdate(event.currentTarget)),
      button(tr("update.btn.ignore"), () => {
        localStorage.setItem(`update.ignored.${COMPONENT}`, latest);
        renderPill();
        mask.remove();
        toast(tr("update.ignored"));
      }),
      button(tr("update.btn.close"), () => mask.remove()),
    );

    const modal = document.createElement("div");
    modal.className = "tupd-modal";
    modal.addEventListener("click", (event) => event.stopPropagation());
    modal.append(head, body, foot);
    mask.append(modal);
    document.body.append(mask);

    loadReleaseNotes(log, localVersion, latest);
  }

  async function init() {
    try {
      const data = await (await request(VERSION_API, { cache: "no-store" })).json();
      localVersion = String((data && data[VERSION_KEY]) || "");
      startedAt = data && data.started_at;
    } catch (err) {
      localVersion = "";
    }
    // 测试钩子：强制本地版本号（须放在 API 取值之后才能生效于离线场景）。
    const forcedLocal = localStorage.getItem("update.test.local");
    if (forcedLocal) localVersion = forcedLocal;
    // 后端未上报版本（重启前的旧版后端进程）时不渲染角标，避免出现残缺的「v」。
    if (!localVersion) return;

    pill = document.createElement("button");
    pill.type = "button";
    pill.addEventListener("click", onPillClick);
    renderPill();
    document.body.append(pill);
    checkUpdate();
  }

  init();
})();
