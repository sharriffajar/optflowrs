(async function () {
  const canvas = document.getElementById("studioCanvas");
  const ctx = canvas.getContext("2d");
  const statusBadge = document.getElementById("statusBadge");
  const phaseSlider = document.getElementById("phaseSlider");
  const phaseVal = document.getElementById("phaseVal");
  const phaseLabel = document.getElementById("phaseLabel");
  const modeLabel = document.getElementById("modeLabel");
  const mvToggle = document.getElementById("mvToggle");
  const playBtn = document.getElementById("playBtn");
  const modeButtons = Array.from(document.querySelectorAll(".seg button"));

  const mciPsnrEl = document.getElementById("mciPsnr");
  const blendPsnrEl = document.getElementById("blendPsnr");
  const gainPsnrEl = document.getElementById("gainPsnr");
  const computeMsEl = document.getElementById("computeMs");
  const sceneScoreEl = document.getElementById("sceneScore");
  const occRatioEl = document.getElementById("occRatio");

  let mode = 0;
  let playing = false;
  let rafId = null;
  let animPhase = 0.5;
  let animDir = 1;
  let wasm = null;

  function drawFrame() {
    if (!wasm) return;
    const t = Number(phaseSlider.value) / 100;
    const t0 = performance.now();
    wasm.wasm_render(t, mode);
    const dt = performance.now() - t0;

    const w = wasm.wasm_width();
    const h = wasm.wasm_height();
    const ptr = wasm.wasm_rgba_ptr();
    const pixels = new Uint8ClampedArray(wasm.memory.buffer, ptr, w * h * 4);
    ctx.putImageData(new ImageData(pixels, w, h), 0, 0);

    if (mvToggle.checked) {
      const cols = wasm.wasm_mv_cols();
      const rows = wasm.wasm_mv_rows();
      const bs = wasm.wasm_block_size();
      const mvPtr = wasm.wasm_mv_ptr();
      const mvs = new Int16Array(wasm.memory.buffer, mvPtr, cols * rows * 2);

      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.fillStyle = "rgba(56, 189, 248, 0.95)";
      ctx.lineWidth = 1;

      for (let by = 0; by < rows; by += 2) {
        for (let bx = 0; bx < cols; bx += 2) {
          const idx = (by * cols + bx) * 2;
          const dx = mvs[idx];
          const dy = mvs[idx + 1];
          const cx = bx * bs + bs * 0.5;
          const cy = by * bs + bs * 0.5;
          const ex = cx + dx * 1.25;
          const ey = cy + dy * 1.25;

          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(ex, ey, 1.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    const mciPsnr = wasm.wasm_mci_psnr();
    const blendPsnr = wasm.wasm_blend_psnr();
    const gain = mciPsnr - blendPsnr;
    const score = wasm.wasm_scene_score();
    const occ = wasm.wasm_occluded_ratio() * 100;

    phaseVal.textContent = t.toFixed(2);
    phaseLabel.textContent = "t = " + t.toFixed(2);
    modeLabel.textContent = mode === 0 ? "MCI (BIDIRECTIONAL)" : "LINEAR BLEND";
    mciPsnrEl.textContent = mciPsnr.toFixed(2) + " dB";
    blendPsnrEl.textContent = blendPsnr.toFixed(2) + " dB";
    gainPsnrEl.textContent = (gain >= 0 ? "+" : "") + gain.toFixed(2) + " dB";
    computeMsEl.textContent = dt.toFixed(1) + " ms";
    sceneScoreEl.textContent = score.toFixed(3);
    occRatioEl.textContent = occ.toFixed(1) + "%";
  }

  function stepAnim() {
    if (!playing) return;
    animPhase += 0.015 * animDir;
    if (animPhase >= 1.0) {
      animPhase = 1.0;
      animDir = -1;
    } else if (animPhase <= 0.0) {
      animPhase = 0.0;
      animDir = 1;
    }
    phaseSlider.value = String(Math.round(animPhase * 100));
    drawFrame();
    rafId = requestAnimationFrame(stepAnim);
  }

  phaseSlider.addEventListener("input", () => {
    animPhase = Number(phaseSlider.value) / 100;
    drawFrame();
  });

  mvToggle.addEventListener("change", drawFrame);

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = Number(btn.dataset.mode);
      modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      drawFrame();
    });
  });

  playBtn.addEventListener("click", () => {
    playing = !playing;
    playBtn.classList.toggle("active", playing);
    playBtn.textContent = playing ? "Pause" : "Play Slow-Mo";
    if (playing) {
      animPhase = Number(phaseSlider.value) / 100;
      rafId = requestAnimationFrame(stepAnim);
    } else if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  });

  try {
    const resp = await fetch("optflowrs_web.wasm");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;
    canvas.width = wasm.wasm_width();
    canvas.height = wasm.wasm_height();
    statusBadge.textContent = "WASM Ready (" + Math.round(bytes.byteLength / 1024) + " KB)";
    drawFrame();
  } catch (err) {
    statusBadge.textContent = "WASM Load Error";
    console.error(err);
  }
})();
