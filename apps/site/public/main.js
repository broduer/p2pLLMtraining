/* AlphaAI site — progressive enhancement only.
   Nav toggle, copy buttons, tabs and reveal-on-scroll.
   Everything works without this file. */

(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ── mobile nav ─────────────────────────────────────────────── */

  const toggle = document.querySelector(".nav-toggle");
  const nav = document.getElementById("primary-nav");

  if (toggle && nav) {
    const setOpen = (open) => {
      toggle.setAttribute("aria-expanded", String(open));
      nav.dataset.open = String(open);
    };

    toggle.addEventListener("click", () => {
      setOpen(toggle.getAttribute("aria-expanded") !== "true");
    });

    nav.addEventListener("click", (event) => {
      if (event.target instanceof HTMLAnchorElement) setOpen(false);
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
        setOpen(false);
        toggle.focus();
      }
    });

    window.matchMedia("(min-width: 861px)").addEventListener("change", (event) => {
      if (event.matches) setOpen(false);
    });
  }

  /* ── copy to clipboard ──────────────────────────────────────── */

  const flash = (button, text) => {
    const original = button.textContent;
    button.textContent = text;
    button.dataset.copied = "true";
    /* announce the result where the page provides a live region */
    const status = document.getElementById("copy-status");
    if (status) status.textContent = text;
    window.setTimeout(() => {
      button.textContent = original;
      delete button.dataset.copied;
    }, 1600);
  };

  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* clipboard API needs a secure context; fall back to a selection copy */
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      let ok = false;
      try {
        ok = document.execCommand("copy");
      } catch {
        ok = false;
      }
      area.remove();
      return ok;
    }
  };

  for (const button of document.querySelectorAll(".copy[data-copy]")) {
    button.addEventListener("click", async () => {
      const target = document.querySelector(button.dataset.copy);
      if (!target) return;

      /* the visible text minus the "$" prompts, so pasting works; command
         blocks keep their exact text in data-copy-text because CSS may wrap
         a single command for narrow screens */
      const text = target.dataset.copyText ?? (target.textContent || "")
        .split("\n")
        .map((line) => line.replace(/^\s*\$\s?/, "").trim())
        .filter(Boolean)
        .join("\n");

      const ok = await copyText(text);
      flash(button, ok ? "Copied" : "Select it");
    });
  }

  /* ── tabs ──────────────────────────────────────────────────── */

  for (const group of document.querySelectorAll("[data-tabs]")) {
    const tabs = Array.from(group.querySelectorAll('[role="tab"]'));
    if (tabs.length === 0) continue;

    const select = (index, focus = true) => {
      tabs.forEach((tab, i) => {
        const panel = document.getElementById(tab.getAttribute("aria-controls"));
        const active = i === index;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
        if (panel) panel.hidden = !active;
      });
      if (focus) tabs[index].focus();
    };

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => select(index));

      tab.addEventListener("keydown", (event) => {
        let next = -1;
        if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
        else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = tabs.length - 1;
        if (next === -1) return;
        event.preventDefault();
        select(next);
      });
    });

    /* deep-linkable tabs: #security plus a tab id in the hash */
    const fromHash = tabs.findIndex(
      (tab) => `#${tab.id}` === window.location.hash,
    );
    if (fromHash > 0) select(fromHash, false);
  }

  /* ── reveal on scroll ──────────────────────────────────────── */

  const revealables = document.querySelectorAll(".reveal");

  if (reduceMotion || !("IntersectionObserver" in window)) {
    for (const element of revealables) element.classList.add("is-in");
  } else {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.add("is-in");
          observer.unobserve(entry.target);
        }
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 },
    );
    for (const element of revealables) observer.observe(element);
  }
})();
