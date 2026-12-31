(() => {
  const statusEl = document.getElementById("status");
  const promptEl = document.getElementById("prompt");
  const tokensEl = document.getElementById("tokens");
  const tokensValEl = document.getElementById("tokens-val");
  const tempEl = document.getElementById("temp");
  const tempValEl = document.getElementById("temp-val");
  const topkEl = document.getElementById("topk");
  const topkValEl = document.getElementById("topk-val");
  const seedEl = document.getElementById("seed");
  const runBtn = document.getElementById("run-btn");
  const stopBtn = document.getElementById("stop-btn");
  const clearBtn = document.getElementById("clear-btn");
  const outPromptEl = document.getElementById("out-prompt");
  const outGenEl = document.getElementById("out-gen");
  const cursorEl = document.getElementById("cursor");
  const runMetaEl = document.getElementById("run-meta");
  const mTpsEl = document.getElementById("m-tps");
  const mCountEl = document.getElementById("m-count");

  let Module = null;
  let running = false;
  let timerId = 0;

  function syncLabels() {
    tokensValEl.textContent = tokensEl.value;
    tempValEl.textContent = Number(tempEl.value).toFixed(2);
    topkValEl.textContent = topkEl.value;
  }
  syncLabels();
  tokensEl.addEventListener("input", syncLabels);
  tempEl.addEventListener("input", syncLabels);
  topkEl.addEventListener("input", syncLabels);

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      promptEl.value = btn.dataset.prompt || "";
      if (!running && Module) startGeneration();
    });
  });

  function stopGeneration() {
    running = false;
    if (timerId) {
      clearTimeout(timerId);
      timerId = 0;
    }
    cursorEl.classList.remove("active");
    runBtn.disabled = !Module;
    stopBtn.disabled = true;
    statusEl.textContent = "READY";
  }

  function startGeneration() {
    if (!Module) return;
    stopGeneration();

    const prompt = promptEl.value || " ";
    const target = Number(tokensEl.value) || 200;
    const temp = Number(tempEl.value);
    const topk = Number(topkEl.value) || 0;
    const seed = (Number(seedEl.value) >>> 0);

    Module._tgpt_reset(seed);

    const byteLen = Module.lengthBytesUTF8(prompt) + 1;
    const strPtr = Module._malloc(byteLen);
    Module.stringToUTF8(prompt, strPtr, byteLen);
    const prefilled = Module._tgpt_prefill(strPtr);
    Module._free(strPtr);

    if (prefilled < 0) {
      statusEl.textContent = "PREFILL ERROR";
      return;
    }

    outPromptEl.textContent = prompt;
    outGenEl.textContent = "";
    cursorEl.classList.add("active");
    running = true;
    runBtn.disabled = true;
    stopBtn.disabled = false;
    statusEl.textContent = "GENERATING...";

    let generated = 0;
    let computeMs = 0;
    let text = "";
    const batchSize = 20;
    const budgetMs = 12;

    function tick() {
      if (!running) return;
      const t0 = performance.now();
      for (let i = 0; i < batchSize && generated < target; i++) {
        if (i > 0 && performance.now() - t0 >= budgetMs) break;
        const ch = Module._tgpt_step(temp, topk);
        if (ch < 0) {
          stopGeneration();
          statusEl.textContent = "STEP ERROR";
          return;
        }
        text += String.fromCharCode(ch);
        generated++;
      }
      computeMs += Math.max(0, performance.now() - t0);

      outGenEl.textContent = text;
      mCountEl.textContent = String(generated);
      if (computeMs > 0.5) {
        const tps = generated / (computeMs / 1000);
        mTpsEl.textContent = tps.toFixed(0);
        runMetaEl.textContent = generated + " / " + target + " CHARS · " + computeMs.toFixed(0) + " MS";
      } else {
        runMetaEl.textContent = generated + " / " + target + " CHARS";
      }

      if (generated >= target) {
        stopGeneration();
        statusEl.textContent = "DONE";
        return;
      }
      timerId = setTimeout(tick, 0);
    }

    timerId = setTimeout(tick, 0);
  }

  runBtn.addEventListener("click", startGeneration);
  stopBtn.addEventListener("click", stopGeneration);
  clearBtn.addEventListener("click", () => {
    stopGeneration();
    outPromptEl.textContent = "";
    outGenEl.textContent = "";
    mCountEl.textContent = "0";
    mTpsEl.textContent = "-";
    runMetaEl.textContent = "READY";
  });

  async function init() {
    try {
      statusEl.textContent = "LOADING WASM...";
      const [mod, resp] = await Promise.all([
        createTinyGPT(),
        fetch("sherlock.tgpt"),
      ]);
      if (!resp.ok) throw new Error("Failed to fetch sherlock.tgpt (" + resp.status + ")");
      const buf = new Uint8Array(await resp.arrayBuffer());

      const ptr = mod._malloc(buf.byteLength);
      mod.HEAPU8.set(buf, ptr);
      const rc = mod._tgpt_init(ptr, buf.byteLength);
      mod._free(ptr);
      if (rc !== 0) throw new Error("tgpt_init failed (" + rc + ")");

      Module = mod;
      statusEl.textContent = "READY";
      runBtn.disabled = false;
      const mobile = window.matchMedia("(max-width: 720px), (pointer: coarse)").matches;
      if (!mobile) startGeneration();
    } catch (err) {
      statusEl.textContent = "LOAD ERROR";
      runMetaEl.textContent = String(err.message || err);
    }
  }

  init();
})();
