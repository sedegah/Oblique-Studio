(() => {
  "use strict";

  const root = document.documentElement;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // Hidden palette: three quick clicks on the top-left logo switch the whole
  // site between the original purple theme and Lime / Violet / Gold.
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

  const commitTheme = (theme, persist = true) => {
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

  const applyTheme = (theme, persist = true, origin = null) => {
    const commit = () => commitTheme(theme, persist);
    if (origin && typeof document.startViewTransition === "function" && !reduceMotion.matches) {
      root.style.setProperty("--theme-x", `${Math.round(origin.x)}px`);
      root.style.setProperty("--theme-y", `${Math.round(origin.y)}px`);
      try {
        document.startViewTransition(commit);
        return;
      } catch {
        /* Older implementations can throw; fall back to the colour transitions. */
      }
    }
    commit();
  };

  let currentTheme = readStoredTheme();
  applyTheme(currentTheme, false);

  const brandLink = document.querySelector(".brand-lockup");
  let brandClicks = 0;
  let lastBrandClick = 0;
  brandLink?.addEventListener("click", (event) => {
    const now = performance.now();
    if (now - lastBrandClick > 1200) brandClicks = 0;
    lastBrandClick = now;
    brandClicks += 1;
    if (brandClicks === 3) {
      brandClicks = 0;
      currentTheme = currentTheme === "lime" ? "default" : "lime";
      const rect = brandLink.getBoundingClientRect();
      const origin = event.clientX || event.clientY
        ? { x: event.clientX, y: event.clientY }
        : { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
      applyTheme(currentTheme, true, origin);
    }
  });

  // Hero photograph drifts gently inside the clipped wordmark. Values are
  // eased toward the pointer/scroll target and stop moving when settled.
  const hero = document.querySelector(".hero");
  const heroWord = hero?.querySelector("h1");
  if (hero && heroWord && !reduceMotion.matches) {
    let pointerX = 0;
    let pointerY = 0;
    let scrollYOffset = 0;
    let currentX = 0;
    let currentY = 0;
    let frame = 0;
    let lastTime = 0;

    const drift = (now) => {
      frame = 0;
      const dt = Math.min(40, Math.max(8, lastTime ? now - lastTime : 16));
      lastTime = now;
      const targetX = pointerX;
      const targetY = pointerY + scrollYOffset;
      const ease = 1 - Math.exp(-dt / 160);
      currentX += (targetX - currentX) * ease;
      currentY += (targetY - currentY) * ease;
      heroWord.style.setProperty("--hero-x", `${currentX.toFixed(2)}px`);
      heroWord.style.setProperty("--hero-y", `${currentY.toFixed(2)}px`);
      if (Math.abs(targetX - currentX) > 0.03 || Math.abs(targetY - currentY) > 0.03) {
        frame = requestAnimationFrame(drift);
      } else {
        lastTime = 0;
      }
    };

    const kickDrift = () => {
      if (!frame) frame = requestAnimationFrame(drift);
    };

    hero.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch") return;
      const rect = hero.getBoundingClientRect();
      pointerX = ((event.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * -18;
      pointerY = ((event.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * -12;
      kickDrift();
    });
    hero.addEventListener("pointerleave", () => {
      pointerX = 0;
      pointerY = 0;
      kickDrift();
    });

    const updateHeroScroll = () => {
      const rect = hero.getBoundingClientRect();
      const progress = Math.min(1, Math.max(0, -rect.top / Math.max(1, rect.height)));
      scrollYOffset = progress * 12;
      kickDrift();
    };
    window.addEventListener("scroll", updateHeroScroll, { passive: true });
    updateHeroScroll();
  }

  // Section reveals: only elements below the fold are hidden, and only after
  // JavaScript has confirmed IntersectionObserver support.
  const revealItems = [...document.querySelectorAll("[data-reveal]")];
  if (revealItems.length && !reduceMotion.matches && "IntersectionObserver" in window) {
    const groupCounts = new Map();
    revealItems.forEach((el) => {
      const group = el.closest("[data-reveal-group]");
      let order = 0;
      if (group) {
        order = groupCounts.get(group) || 0;
        groupCounts.set(group, order + 1);
      }
      const extra = Number(el.dataset.revealDelay) || 0;
      el.style.setProperty("--reveal-delay", `${extra + order * 75}ms`);
    });

    const revealObserver = new IntersectionObserver((entries, observer) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-revealed");
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.08, rootMargin: "0px" });

    revealItems.forEach((el) => {
      if (el.getBoundingClientRect().top > window.innerHeight * 0.92) {
        el.classList.add("will-reveal");
        revealObserver.observe(el);
      }
    });
  }

  // 1. Sticky Oblique diagonal before/after: eased scroll entrance, direct
  // drag scrubbing, and a short physical glide when the pointer is released.
  const dev = document.querySelector(".dev");
  const stick = document.querySelector(".stick");
  if (dev && stick && !reduceMotion.matches) {
    let pos = 92;
    let target = 92;
    let velocity = 0;
    let frame = 0;
    let lastFrameTime = 0;
    let dragging = false;
    let manual = false;
    let armed = false;
    let interacted = false;
    let lastMoveTime = 0;

    const clampX = (v) => Math.min(92, Math.max(8, v));
    const paint = () => dev.style.setProperty("--x", pos.toFixed(2));
    paint();

    const scrollTarget = () => {
      const rect = dev.getBoundingClientRect();
      const scrollable = Math.max(1, rect.height - window.innerHeight);
      const progress = Math.min(1, Math.max(0, -rect.top / scrollable));
      return clampX(78 - progress * 92);
    };

    const tick = (now) => {
      frame = 0;
      const dt = Math.min(36, Math.max(8, lastFrameTime ? now - lastFrameTime : 16));
      lastFrameTime = now;
      if (dragging) {
        pos += (target - pos) * (1 - Math.exp(-dt / 42));
      } else if (manual && Math.abs(velocity) > 0.00035) {
        pos = clampX(pos + velocity * dt);
        if (pos <= 8 || pos >= 92) velocity = 0;
        velocity *= Math.exp(-dt / 150);
        target = pos;
      } else {
        pos += (target - pos) * (1 - Math.exp(-dt / 105));
        if (Math.abs(target - pos) < 0.035) pos = target;
      }
      paint();
      const active = dragging || (manual && Math.abs(velocity) > 0.00035) || Math.abs(target - pos) > 0.035;
      if (active) {
        frame = requestAnimationFrame(tick);
      } else {
        lastFrameTime = 0;
      }
    };

    const schedule = () => {
      if (!frame) {
        if (!lastFrameTime) lastFrameTime = performance.now();
        frame = requestAnimationFrame(tick);
      }
    };

    const markUsed = () => {
      if (interacted) return;
      interacted = true;
      dev.classList.add("is-used");
    };

    const armIfNear = () => {
      if (armed) return true;
      const rect = dev.getBoundingClientRect();
      if (rect.top < window.innerHeight * 0.92 && rect.bottom > 0) {
        armed = true;
        return true;
      }
      return false;
    };

    const updateFromScroll = () => {
      if (dragging || manual || !armIfNear()) return;
      target = scrollTarget();
      schedule();
      const rect = dev.getBoundingClientRect();
      const scrollable = Math.max(1, rect.height - window.innerHeight);
      const progress = Math.min(1, Math.max(0, -rect.top / scrollable));
      if (progress > 0.35) markUsed();
    };

    window.addEventListener("scroll", () => {
      if (!dragging) manual = false;
      updateFromScroll();
    }, { passive: true });
    updateFromScroll();

    const pointerTarget = (clientX) => {
      const rect = stick.getBoundingClientRect();
      return clampX(((clientX - rect.left) / Math.max(1, rect.width)) * 100);
    };

    stick.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      dragging = true;
      manual = true;
      velocity = 0;
      armIfNear();
      target = pointerTarget(event.clientX);
      lastMoveTime = performance.now();
      markUsed();
      try {
        stick.setPointerCapture(event.pointerId);
      } catch {
        /* Pointer capture is a nice-to-have; dragging still works without it. */
      }
      schedule();
    });

    stick.addEventListener("pointermove", (event) => {
      if (!dragging) return;
      const now = performance.now();
      const next = pointerTarget(event.clientX);
      const dt = Math.max(8, now - lastMoveTime);
      const measured = (next - target) / dt;
      velocity = velocity * 0.45 + measured * 0.55;
      target = next;
      lastMoveTime = now;
      schedule();
    });

    const releaseScrub = () => {
      if (!dragging) return;
      dragging = false;
      target = pos;
      velocity = Math.max(-0.14, Math.min(0.14, velocity));
      schedule();
    };

    stick.addEventListener("pointerup", releaseScrub);
    stick.addEventListener("pointercancel", () => {
      if (!dragging) return;
      dragging = false;
      velocity = 0;
      target = pos;
      schedule();
    });
  }

  // 2. Studio workspace / before and after screenshot switcher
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

  // 3. Interactive 5-look Polaroid stack, pills, and mobile swipes
  const stack = document.querySelector(".stack");
  const lookPills = document.querySelectorAll(".look-pill");
  let busy = false;
  let suppressClickUntil = 0;
  let swipeStart = null;

  const getSortedCards = () =>
    stack ? [...stack.children].sort((a, b) => Number(b.style.zIndex) - Number(a.style.zIndex)) : [];

  const syncActiveLookPill = () => {
    const topCard = getSortedCards()[0];
    if (!topCard) return;
    const activeLook = topCard.dataset.look;
    lookPills.forEach((pill) => {
      pill.classList.toggle("is-active", pill.dataset.look === activeLook);
    });
  };

  const settleCard = (card) => {
    if (!card || reduceMotion.matches) return;
    card.classList.remove("settle");
    void card.offsetWidth;
    card.classList.add("settle");
    card.addEventListener("animationend", () => card.classList.remove("settle"), { once: true });
  };

  const landOnLook = (wanted) => {
    const cards = getSortedCards();
    const idx = cards.findIndex((c) => c.dataset.look === wanted);
    if (idx <= 0) return;
    const reordered = [...cards.slice(idx), ...cards.slice(0, idx)];
    reordered.forEach((el, i) => {
      el.style.zIndex = String(9 - i);
    });
    settleCard(reordered[0]);
    syncActiveLookPill();
  };

  const advanceStack = (exitClass = "fly") => {
    if (busy) return;
    busy = true;
    const cards = getSortedCards();
    const top = cards[0];
    const instant = reduceMotion.matches;
    if (!instant) top.classList.add(exitClass);
    window.setTimeout(() => {
      cards.forEach((el, i) => {
        el.style.zIndex = String(i ? 10 - i : 5);
      });
      top.classList.remove(exitClass);
      settleCard(cards[1]);
      syncActiveLookPill();
      busy = false;
    }, instant ? 0 : 280);
  };

  if (stack) {
    stack.addEventListener("click", () => {
      if (performance.now() < suppressClickUntil) return;
      advanceStack();
    });

    stack.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" || event.button !== 0) return;
      swipeStart = { x: event.clientX, y: event.clientY, id: event.pointerId };
    });
    stack.addEventListener("pointerup", (event) => {
      if (!swipeStart || event.pointerId !== swipeStart.id) return;
      const dx = event.clientX - swipeStart.x;
      const dy = event.clientY - swipeStart.y;
      swipeStart = null;
      if (Math.abs(dx) > 38 && Math.abs(dx) > Math.abs(dy) * 1.2) {
        suppressClickUntil = performance.now() + 420;
        if (dx < 0) {
          advanceStack("fly-left");
        } else {
          const cards = getSortedCards();
          const previous = cards[cards.length - 1];
          if (previous && !busy) landOnLook(previous.dataset.look);
        }
      }
    });
    stack.addEventListener("pointercancel", () => {
      swipeStart = null;
    });

    lookPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        if (busy) return;
        landOnLook(pill.dataset.look);
      });
    });

    syncActiveLookPill();
  }

  // 4. Download chooser: every Download for Windows trigger opens a native
  // dialog offering the EXE installer and the MSIX app package. The links
  // keep direct download hrefs so they still work without JavaScript.
  const downloadDialog = document.getElementById("download-dialog");
  const downloadTriggers = [...document.querySelectorAll("[data-download-choice]")];
  if (downloadDialog && downloadTriggers.length) {
    let lastTrigger = null;

    const closeDownloadDialog = () => {
      if (typeof downloadDialog.close === "function") {
        if (downloadDialog.open) downloadDialog.close();
      } else {
        downloadDialog.removeAttribute("open");
        root.classList.remove("has-download-dialog");
      }
    };

    downloadTriggers.forEach((trigger) => {
      trigger.setAttribute("aria-haspopup", "dialog");
      trigger.setAttribute("aria-controls", "download-dialog");
      trigger.addEventListener("click", (event) => {
        if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        lastTrigger = trigger;
        if (typeof downloadDialog.showModal === "function") {
          if (!downloadDialog.open) downloadDialog.showModal();
        } else {
          downloadDialog.setAttribute("open", "");
        }
        root.classList.add("has-download-dialog");
        downloadDialog.querySelector(".download-option")?.focus({ preventScroll: true });
      });
    });

    downloadDialog.querySelectorAll("[data-download-close]").forEach((closeButton) => {
      closeButton.addEventListener("click", closeDownloadDialog);
    });

    downloadDialog.addEventListener("click", (event) => {
      if (event.target === downloadDialog) closeDownloadDialog();
    });

    downloadDialog.addEventListener("close", () => {
      root.classList.remove("has-download-dialog");
      if (lastTrigger && document.contains(lastTrigger)) lastTrigger.focus({ preventScroll: true });
    });

    downloadDialog.querySelectorAll(".download-option").forEach((option) => {
      option.addEventListener("click", () => {
        // The response is an attachment, so the page stays put while the
        // browser starts downloading. Tuck the chooser away after it begins.
        window.setTimeout(() => {
          if (downloadDialog.open) closeDownloadDialog();
          else root.classList.remove("has-download-dialog");
        }, reduceMotion.matches ? 0 : 240);
      });
    });
  }

  const mobileDownload = document.getElementById("mobile-download");
  const mobileHero = document.querySelector(".hero");
  if (mobileDownload && mobileHero) {
    let footerInView = false;
    const syncMobileDownload = () => {
      const afterHero = mobileHero.getBoundingClientRect().bottom <= 4;
      mobileDownload.classList.toggle("is-visible", afterHero && !footerInView);
    };
    window.addEventListener("scroll", syncMobileDownload, { passive: true });
    window.addEventListener("resize", syncMobileDownload);
    const footer = document.querySelector("footer");
    if (footer && "IntersectionObserver" in window) {
      new IntersectionObserver((entries) => {
        footerInView = entries[0].isIntersecting;
        syncMobileDownload();
      }, { threshold: 0.08 }).observe(footer);
    }
    syncMobileDownload();
  }
})();
