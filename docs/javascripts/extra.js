/* Promptise docs theme: tab overflow menu and the search shortcut. */
(function () {
  "use strict";

  var GAP = 4;

  /* Move the tabs that do not fit into the "More" menu. */
  function fitTabs() {
    var nav = document.querySelector("[data-pf-tabs]");
    if (!nav) return;
    var list = nav.querySelector(".pf-tabs__list");
    var more = nav.querySelector(".pf-more");
    var menu = nav.querySelector(".pf-more__menu");
    var button = nav.querySelector(".pf-more__button");
    var items = Array.prototype.slice.call(list.children);

    items.forEach(function (item) { item.hidden = false; });
    more.hidden = true;
    menu.hidden = true;
    menu.textContent = "";
    button.setAttribute("aria-expanded", "false");
    more.classList.remove("pf-more--active");
    nav.classList.add("pf-tabs--ready");
    if (!nav.clientWidth || list.scrollWidth <= list.clientWidth + 1) return;

    more.hidden = false;
    var budget = nav.clientWidth - more.offsetWidth - GAP;
    var used = 0;
    var overflowing = false;
    items.forEach(function (item) {
      used += item.offsetWidth;
      if (!overflowing && used <= budget) return;
      overflowing = true;
      var entry = document.createElement("li");
      var link = item.querySelector("a").cloneNode(true);
      link.className = "pf-more__link";
      if (item.classList.contains("pf-tabs__item--active")) {
        link.classList.add("pf-more__link--active");
        more.classList.add("pf-more--active");
      }
      entry.appendChild(link);
      menu.appendChild(entry);
    });
    items.forEach(function (item, index) {
      item.hidden = index >= items.length - menu.children.length;
    });
  }

  function closeMore() {
    var menu = document.querySelector(".pf-more__menu");
    var button = document.querySelector(".pf-more__button");
    if (!menu || menu.hidden) return;
    menu.hidden = true;
    button.setAttribute("aria-expanded", "false");
  }

  document.addEventListener("click", function (event) {
    var button = event.target.closest(".pf-more__button");
    if (!button) {
      if (!event.target.closest(".pf-more__menu")) closeMore();
      return;
    }
    var menu = button.parentElement.querySelector(".pf-more__menu");
    menu.hidden = !menu.hidden;
    button.setAttribute("aria-expanded", String(!menu.hidden));
  });

  /* Cmd+K or Ctrl+K opens the search. Escape closes the "More" menu. */
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeMore();
    if (!(event.metaKey || event.ctrlKey) || event.altKey || event.key.toLowerCase() !== "k") return;
    var toggle = document.querySelector("[data-md-toggle=search]");
    var input = document.querySelector("[data-md-component=search-query]");
    if (!toggle || !input) return;
    event.preventDefault();
    if (!toggle.checked) {
      toggle.checked = true;
      toggle.dispatchEvent(new Event("change"));
    }
    input.focus();
    input.select();
  });

  function labelShortcut() {
    var mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
    document.querySelectorAll("[data-pf-shortcut]").forEach(function (hint) {
      hint.textContent = mac ? "⌘K" : "Ctrl K";
    });
  }

  function refresh() {
    labelShortcut();
    fitTabs();
  }

  var timer;
  window.addEventListener("resize", function () {
    clearTimeout(timer);
    timer = setTimeout(fitTabs, 80);
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fitTabs);

  /* Material replaces the page on instant navigation and announces it here. */
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(refresh);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", refresh);
  } else {
    refresh();
  }
})();
