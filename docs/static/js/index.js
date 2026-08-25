(() => {
  "use strict";

  document.documentElement.classList.add("js");

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-tabs]").forEach((widget, widgetIndex) => {
      const panels = Array.from(widget.querySelectorAll("[data-panel]"));
      const entries = Array.from(widget.querySelectorAll("[data-tab-target]"))
        .map((tab) => {
          const target = tab.dataset.tabTarget?.replace(/^#/, "");
          const panel = panels.find(
            (candidate) => candidate.id === target || candidate.dataset.panel === target,
          );
          return { tab, panel };
        })
        .filter((entry) => entry.panel);

      if (entries.length === 0) return;

      const tabList = widget.querySelector("[data-tab-list]");
      if (tabList) {
        tabList.setAttribute("role", "tablist");
        tabList.setAttribute("aria-orientation", "horizontal");
      }

      entries.forEach(({ tab, panel }, index) => {
        tab.id ||= `scene-tab-${widgetIndex + 1}-${index + 1}`;
        panel.id ||= `scene-panel-${widgetIndex + 1}-${index + 1}`;
        tab.setAttribute("role", "tab");
        tab.setAttribute("aria-controls", panel.id);
        panel.setAttribute("role", "tabpanel");
        panel.setAttribute("aria-labelledby", tab.id);
      });

      const activate = (nextIndex, moveFocus = false) => {
        entries.forEach(({ tab, panel }, index) => {
          const selected = index === nextIndex;
          tab.setAttribute("aria-selected", String(selected));
          tab.tabIndex = selected ? 0 : -1;
          tab.classList.toggle("is-active", selected);
          panel.hidden = !selected;
        });

        if (moveFocus) entries[nextIndex].tab.focus();
      };

      const initialIndex = Math.max(
        0,
        entries.findIndex(({ tab }) =>
          tab.hasAttribute("data-default-tab") ||
          tab.classList.contains("is-active") ||
          tab.getAttribute("aria-selected") === "true"
        ),
      );
      activate(initialIndex);

      entries.forEach(({ tab }, index) => {
        tab.addEventListener("click", () => activate(index));
        tab.addEventListener("keydown", (event) => {
          let nextIndex;
          if (event.key === "ArrowRight" || event.key === "ArrowDown") {
            nextIndex = (index + 1) % entries.length;
          } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
            nextIndex = (index - 1 + entries.length) % entries.length;
          } else if (event.key === "Home") {
            nextIndex = 0;
          } else if (event.key === "End") {
            nextIndex = entries.length - 1;
          } else {
            return;
          }

          event.preventDefault();
          activate(nextIndex, true);
        });
      });
    });
  });
})();
