// mini-rag front end. No framework: one form, one streamed answer, a list of sources.
"use strict";

const $ = (id) => document.getElementById(id);
const form = $("ask"), box = $("q"), areaSel = $("area");
const goBtn = $("go"), stopBtn = $("stop");
const REFUSAL = "The Python docs I searched don't cover this.";

let controller = null;
let nSources = 0;


function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function inline(s) {
  // s is already escaped. Code spans first so nothing inside them is touched.
  const parts = s.split(/(`[^`\n]+`)/);
  return parts.map((p, i) => {
    if (i % 2) return "<code>" + p.slice(1, -1) + "</code>";
    return p
      .replace(/\*\*(.+?)\*\*/g, "$1")   // the prompt asks for no bold; drop it if it shows up anyway
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (m, nums) =>
        nums.split(/\s*,\s*/).map((n) =>
          (+n >= 1 && +n <= nSources) ? `<a class="cite" href="#src-${n}">[${n}]</a>` : `[${n}]`
        ).join(""));
  }).join("");
}

function render(text) {
  // Split on code fences. An unclosed fence (still streaming) is shown as code too.
  const out = [];
  const re = /```[^\n]*\n?([\s\S]*?)(```|$)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index === re.lastIndex) { re.lastIndex++; continue; }
    out.push(prose(text.slice(last, m.index)));
    out.push("<pre><code>" + esc(m[1].replace(/\n$/, "")) + "</code></pre>");
    last = re.lastIndex;
  }
  out.push(prose(text.slice(last)));
  return out.join("");
}

function prose(t) {
  return t.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean)
    .map((p) => "<p>" + inline(esc(p)).replace(/\n/g, "<br>") + "</p>").join("");
}

function rankText(s) {
  const v = s.vector_rank, k = s.bm25_rank;
  if (v && k) return `vector #${v}, keyword #${k}`;
  if (v) return `vector #${v} only`;
  return `keyword #${k} only`;
}

function showSources(list) {
  nSources = list.length;
  const ol = $("sources");
  ol.innerHTML = list.map((s) => `
    <li id="src-${s.n}">
      <a href="${esc(s.url)}">${esc(s.title)}</a>
      <div class="where">${esc(s.path)} &middot; ${rankText(s)}</div>
      <details><summary>text the model saw</summary><pre>${esc(s.text || "")}</pre></details>
    </li>`).join("");
  $("sources-h").hidden = list.length === 0;
}

function status(text, isError = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function timing(d) {
  const bits = [`retrieval ${Math.round(d.retrieval_ms)} ms`];
  if (d.first_token_ms != null) bits.push(`first token ${Math.round(d.first_token_ms)} ms`);
  if (d.tokens_per_s != null) bits.push(`${Math.round(d.tokens_per_s)} tok/s`);
  bits.push(`${d.tokens} tokens`);
  if (d.finish_reason === "length") bits.push("cut off at the token limit");
  return bits.join(" · ");
}


async function ask(question, area) {
  if (controller) controller.abort();
  controller = new AbortController();
  const mine = controller;

  $("intro").hidden = true;
  $("result").hidden = false;
  $("asked").textContent = question;
  $("answer").innerHTML = "";
  $("answer").classList.remove("refusal");
  showSources([]);
  status("searching the docs…");
  goBtn.disabled = true;
  stopBtn.hidden = false;

  let answer = "";
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, area: area || null }),
      signal: mine.signal,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : `server answered ${res.status}`);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        let ev = "message", data = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (!data) continue;
        const d = JSON.parse(data);
        if (ev === "sources") {
          showSources(d);
          status("writing… (Esc to stop)");
        } else if (ev === "token") {
          answer += d;
          $("answer").innerHTML = render(answer);
        } else if (ev === "done") {
          const refused = answer.trim() === REFUSAL;
          $("answer").classList.toggle("refusal", refused);
          status(timing(d));
        } else if (ev === "error") {
          status(d, true);
        }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      if (mine === controller) status("stopped.");
    } else {
      status("Something went wrong: " + e.message, true);
    }
  } finally {
    if (mine === controller) {
      controller = null;
      goBtn.disabled = false;
      stopBtn.hidden = true;
    }
  }
}

function submit() {
  const q = box.value.trim();
  if (!q) return;
  const params = new URLSearchParams({ q });
  if (areaSel.value) params.set("area", areaSel.value);
  history.pushState(null, "", "?" + params);
  ask(q, areaSel.value);
}

form.addEventListener("submit", (e) => { e.preventDefault(); submit(); });
stopBtn.addEventListener("click", () => controller && controller.abort());

box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    submit();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && controller) {
    controller.abort();
  } else if (e.key === "/" && !e.ctrlKey && !e.metaKey) {
    const t = e.target;
    const typing = t instanceof HTMLTextAreaElement || t instanceof HTMLInputElement || t instanceof HTMLSelectElement;
    if (!typing) {
      e.preventDefault();
      box.focus();
    }
  }
});

window.addEventListener("popstate", () => location.reload());


fetch("/api/info").then((r) => r.json()).then((info) => {
  const bits = [];
  if (info.docs_version) bits.push(info.docs_version);
  bits.push(info.chunks.toLocaleString("en-US") + " chunks");
  bits.push(info.model);
  $("meta").textContent = bits.join(" · ");
}).catch(() => {});

const params = new URLSearchParams(location.search);
if (params.get("area")) areaSel.value = params.get("area");
if (params.get("q")) {
  box.value = params.get("q");
  ask(box.value.trim(), areaSel.value);
}
