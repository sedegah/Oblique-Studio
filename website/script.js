(() => {
  // Hidden palette: three quick clicks on the top-left logo switch the whole
  // site between the original purple theme and Lime / Violet / Gold.
  const root = document.documentElement;
  const THEME_KEY = "oblique-theme";
  const faviconEl = document.getElementById("site-favicon");
  const themeColorEl = document.getElementById("site-theme-color");

  const readStoredTheme = () => {
    try {
      return localStorage.getItem(THEME_KEY) === "lime" ? "lime" : "default";
    } catch {
      return "default";
    }
  };

  const applyTheme = (theme, persist = true) => {
    if (theme === "lime") {
      root.dataset.theme = "lime";
    } else {
      delete root.dataset.theme;
    }
    if (faviconEl) {
      faviconEl.href = theme === "lime" ? "./assets/favicon-lime.svg" : "./assets/favicon.svg";
    }
    if (themeColorEl) {
      themeColorEl.content = theme === "lime" ? "#c8ff3d" : "#6c5bff";
    }
    if (persist) {
      try {
        localStorage.setItem(THEME_KEY, theme);
      } catch {
        /* Private browsing can block storage; the theme still works for this visit. */
      }
    }
  };

  let currentTheme = readStoredTheme();
  applyTheme(currentTheme, false);

  const brandLink = document.querySelector(".brand-lockup");
  let brandClicks = 0;
  let lastBrandClick = 0;
  brandLink?.addEventListener("click", () => {
    const now = performance.now();
    if (now - lastBrandClick > 1200) brandClicks = 0;
    lastBrandClick = now;
    brandClicks += 1;
    if (brandClicks === 3) {
      brandClicks = 0;
      currentTheme = currentTheme === "lime" ? "default" : "lime";
      applyTheme(currentTheme);
    }
  });

  // 1. Sticky Oblique Diagonal Before/After: scroll-driven + pointer scrub override
  const dev = document.querySelector(".dev");
  const stick = document.querySelector(".stick");
  let manualScrub = false;

  const updateFromScroll = () => {
    if (!dev || manualScrub) return;
    const r = dev.getBoundingClientRect();
    const scrollable = Math.max(1, r.height - window.innerHeight);
    const p = Math.min(1, Math.max(0, -r.top / scrollable));
    dev.style.setProperty("--x", (78 - p * 92).toFixed(2));
  };

  window.addEventListener("scroll", () => {
    manualScrub = false;
    updateFromScroll();
  }, { passive: true });
  updateFromScroll();

  if (stick && dev) {
    let dragging = false;
    const scrubAt = (clientX) => {
      const rect = stick.getBoundingClientRect();
      const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const clamped = Math.min(92, Math.max(8, pct));
      manualScrub = true;
      dev.style.setProperty("--x", clamped.toFixed(2));
    };

    stick.addEventListener("pointerdown", (e) => {
      dragging = true;
      stick.setPointerCapture(e.pointerId);
      scrubAt(e.clientX);
    });
    stick.addEventListener("pointermove", (e) => {
      if (dragging) scrubAt(e.clientX);
    });
    stick.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  // 2. Studio Workspace / Before & After screenshot switcher
  const viewTabs = document.querySelectorAll(".view-tab");
  const viewImgs = document.querySelectorAll(".showcase-frame img");
  const viewCaption = document.getElementById("showcase-caption");
  const captions = {
    editor: "Pick a ready-made look on the left, then fine-tune light, color, and sharpness on the right.",
    compare: "One-click polish sharpens eyes, hair, and natural face detail - compare side by side."
  };

  viewTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;
      viewTabs.forEach((b) => b.classList.toggle("is-active", b === btn));
      viewImgs.forEach((img) => img.classList.toggle("is-active", img.dataset.view === target));
      if (viewCaption && captions[target]) {
        viewCaption.textContent = captions[target];
      }
    });
  });

  // 3. Interactive 5-Look Polaroid Stack + Look Selector Pills
  const stack = document.querySelector(".stack");
  const lookPills = document.querySelectorAll(".look-pill");
  let busy = false;

  const getSortedCards = () =>
    [...stack.children].sort((a, b) => Number(b.style.zIndex) - Number(a.style.zIndex));

  const syncActiveLookPill = () => {
    const topCard = getSortedCards()[0];
    if (!topCard) return;
    const activeLook = topCard.dataset.look;
    lookPills.forEach((pill) => {
      pill.classList.toggle("is-active", pill.dataset.look === activeLook);
    });
  };

  if (stack) {
    stack.addEventListener("click", () => {
      if (busy) return;
      busy = true;
      const cards = getSortedCards();
      const top = cards[0];
      top.classList.add("fly");
      setTimeout(() => {
        cards.forEach((el, i) => {
          el.style.zIndex = String(i ? 10 - i : 5);
        });
        top.classList.remove("fly");
        syncActiveLookPill();
        busy = false;
      }, 260);
    });

    lookPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        if (busy) return;
        const wanted = pill.dataset.look;
        const cards = getSortedCards();
        const idx = cards.findIndex((c) => c.dataset.look === wanted);
        if (idx <= 0) return;
        const reordered = [...cards.slice(idx), ...cards.slice(0, idx)];
        reordered.forEach((el, i) => {
          el.style.zIndex = String(9 - i);
        });
        syncActiveLookPill();
      });
    });

    syncActiveLookPill();
  }
})();
