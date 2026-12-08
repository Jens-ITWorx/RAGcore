// Progressive enhancement for the server-rendered control plane. Server
// actions remain ordinary routes/forms; this file adds CSRF-aware sign-out,
// an accessible responsive navigation drawer, confirmations, copy feedback
// and source-kind form convenience.
const sidenav = document.getElementById("sidenav");
const navToggle = document.querySelector("[data-nav-toggle]");
const navBackdrop = document.querySelector("[data-nav-backdrop]");
const desktopNav = window.matchMedia("(min-width: 1024px)");
let focusBeforeNav = null;

function isDrawerMode() {
  return !desktopNav.matches;
}

function isNavOpen() {
  return Boolean(
    isDrawerMode() && sidenav && sidenav.classList.contains("translate-x-0"),
  );
}

function navFocusableElements() {
  if (!sidenav) {
    return [];
  }
  return Array.from(
    sidenav.querySelectorAll(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    ),
  ).filter(
    (element) =>
      element instanceof HTMLElement &&
      !element.hidden &&
      element.getClientRects().length > 0,
  );
}

function setNavHidden(hidden) {
  if (!sidenav) {
    return;
  }
  sidenav.toggleAttribute("inert", hidden);
  if (hidden) {
    sidenav.setAttribute("aria-hidden", "true");
  } else {
    sidenav.removeAttribute("aria-hidden");
  }
}

function syncNavForViewport() {
  if (!sidenav || !navToggle || !navBackdrop) {
    return;
  }
  if (!isDrawerMode()) {
    sidenav.classList.remove("translate-x-0");
    sidenav.classList.add("-translate-x-full");
    navBackdrop.classList.add("hidden");
    navToggle.setAttribute("aria-expanded", "false");
    navToggle.setAttribute("aria-label", "Open navigation");
    document.documentElement.classList.remove("nav-open");
    setNavHidden(false);
    focusBeforeNav = null;
    return;
  }

  const open = sidenav.classList.contains("translate-x-0");
  if (!open && sidenav.contains(document.activeElement)) {
    navToggle.focus();
  }
  navBackdrop.classList.toggle("hidden", !open);
  navToggle.setAttribute("aria-expanded", String(open));
  navToggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  document.documentElement.classList.toggle("nav-open", open);
  setNavHidden(!open);
}

function setNavOpen(open, restoreFocus = true) {
  if (!sidenav || !navToggle || !navBackdrop || !isDrawerMode()) {
    return;
  }
  if (open) {
    focusBeforeNav = document.activeElement;
    setNavHidden(false);
  }
  sidenav.classList.toggle("translate-x-0", open);
  sidenav.classList.toggle("-translate-x-full", !open);
  navBackdrop.classList.toggle("hidden", !open);
  navToggle.setAttribute("aria-expanded", String(open));
  navToggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  document.documentElement.classList.toggle("nav-open", open);

  if (open) {
    const [firstFocusable] = navFocusableElements();
    if (firstFocusable) {
      firstFocusable.focus();
    }
    return;
  }

  if (restoreFocus) {
    const target = focusBeforeNav instanceof HTMLElement ? focusBeforeNav : navToggle;
    target.focus();
  }
  focusBeforeNav = null;
  setNavHidden(true);
}

if (navToggle) {
  navToggle.addEventListener("click", () => {
    setNavOpen(!isNavOpen());
  });
}

if (navBackdrop) {
  navBackdrop.addEventListener("click", () => {
    setNavOpen(false);
  });
}

desktopNav.addEventListener("change", syncNavForViewport);
syncNavForViewport();

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && isNavOpen()) {
    setNavOpen(false);
    return;
  }
  if (event.key === "Tab" && isNavOpen()) {
    const focusable = navFocusableElements();
    if (!focusable.length) {
      event.preventDefault();
      return;
    }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }
});

document.addEventListener("submit", async (event) => {
  const form = event.target.closest("form[data-csrf]");
  if (!form) {
    return;
  }
  event.preventDefault();
  try {
    const response = await fetch(form.action, {
      method: "POST",
      headers: { "x-csrf-token": form.dataset.csrf },
    });
    if (response.ok || response.redirected) {
      window.location.assign("/login");
    }
  } catch {
    // Network failure: leave the user on the page rather than pretending
    // sign-out succeeded.
  }
});

document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-nav-link]");
  if (link && isNavOpen()) {
    setNavOpen(false, false);
  }
});

document.addEventListener("submit", (event) => {
  const form = event.target.closest("form[data-confirm]");
  if (form && !window.confirm(form.dataset.confirm)) {
    event.preventDefault();
  }
});

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-copy-target]");
  if (!button) {
    return;
  }
  const field = document.getElementById(button.dataset.copyTarget);
  const label = button.querySelector("[data-copy-label]") || button;
  if (!field) {
    return;
  }
  navigator.clipboard.writeText(field.value).then(() => {
    const original = label.textContent;
    label.textContent = "Copied";
    setTimeout(() => {
      label.textContent = original;
    }, 1500);
  });
});

// Source form: show only the settings group for the chosen source type. The
// server validates per kind regardless, so this is a convenience only.
const sourceKindSelect = document.querySelector("[data-source-kind]");
if (sourceKindSelect) {
  const applyKind = () => {
    document.querySelectorAll("[data-kind-fields]").forEach((group) => {
      group.classList.toggle("hidden", group.dataset.kindFields !== sourceKindSelect.value);
    });
  };
  sourceKindSelect.addEventListener("change", applyKind);
  applyKind();
}

// Query Lab and Answers: a link to a collapsed section (stage map, citation
// link, skip link) opens that section and moves focus to its summary or the
// cited row, so following it by keyboard lands on visible content. Without
// JS the link still scrolls.
function openLabTarget(hash) {
  let id = "";
  try {
    id = hash ? decodeURIComponent(hash.slice(1)) : "";
  } catch (error) {
    if (!(error instanceof URIError)) {
      throw error;
    }
    return;
  }
  const target = id ? document.getElementById(id) : null;
  if (!target) {
    return;
  }
  const section = target.matches("details") ? target : target.closest("details");
  if (section) {
    section.open = true;
  }
  const focusable = target.matches("details") ? target.querySelector("summary") : target;
  if (focusable) {
    if (!focusable.matches("summary, a, button") && !focusable.hasAttribute("tabindex")) {
      focusable.setAttribute("tabindex", "-1");
    }
    // After the browser's own fragment navigation, which resets focus.
    setTimeout(() => focusable.focus({ preventScroll: true }), 0);
  }
}

document.addEventListener("click", (event) => {
  const link = event.target.closest(
    'a[href^="#lab-"], a[href^="#citation-"], a[href^="#answer-"]',
  );
  if (link) {
    openLabTarget(link.getAttribute("href"));
  }
});
function openLabTargetFromLocation() {
  if (["#lab-", "#citation-", "#answer-"].some((prefix) => window.location.hash.startsWith(prefix))) {
    openLabTarget(window.location.hash);
  }
}
window.addEventListener("hashchange", openLabTargetFromLocation);
openLabTargetFromLocation();
