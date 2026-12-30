/* evalkit console: keyboard shortcuts and "select all". Every page works
   without this file; it only saves clicks.

   Shortcuts: an element with data-key="x" is clicked when x is pressed, or
   focused when it is a text field. Keys are ignored while typing in a field
   (Escape leaves the field) and when Ctrl, Alt or Meta is held, so browser
   and screen-reader keys are never taken over.

   Select all: a checkbox with data-check-all="name" sets every checkbox of
   that name in its form. It starts hidden, so a page without this script
   never shows a control that does nothing.

   Progress: an element with data-events="url" listens to that server-sent
   event stream. A "progress" event sets each <progress data-side> and its
   text and status from the counts; "done" closes the stream and reloads the
   page, which then shows the finished results. Without this script the page
   says to reload. */
(function () {
  "use strict";

  function typing(el) {
    if (!el || !el.tagName) return false;
    var tag = el.tagName.toLowerCase();
    if (tag === "textarea" || tag === "select") return true;
    if (tag === "input") {
      var kind = (el.getAttribute("type") || "text").toLowerCase();
      return ["checkbox", "radio", "button", "submit", "reset"].indexOf(kind) < 0;
    }
    return el.isContentEditable === true;
  }

  document.addEventListener("keydown", function (event) {
    if (event.defaultPrevented || event.ctrlKey || event.altKey || event.metaKey) return;
    var target = event.target;
    if (typing(target)) {
      if (event.key === "Escape") target.blur();
      return;
    }
    if (event.key.length !== 1) return;
    var found = document.querySelector('[data-key="' + CSS.escape(event.key) + '"]');
    if (!found || found.disabled) return;
    event.preventDefault();
    if (typing(found)) found.focus();
    else found.click();
  });

  document.addEventListener("change", function (event) {
    var box = event.target;
    if (!box.matches || !box.matches("input[data-check-all]") || !box.form) return;
    var name = box.getAttribute("data-check-all");
    box.form.querySelectorAll('input[type="checkbox"]').forEach(function (other) {
      if (other.name === name) other.checked = box.checked;
    });
  });

  var streams = [];

  function show(root, data) {
    Object.keys(data).forEach(function (side) {
      var d = data[side];
      var sel = CSS.escape(side);
      var bar = root.querySelector('progress[data-side="' + sel + '"]');
      if (bar) { bar.max = d.total; bar.value = d.done; bar.textContent = d.done + " of " + d.total; }
      var text = root.querySelector('[data-side-text="' + sel + '"]');
      if (text) text.textContent = d.done + " of " + d.total;
      var status = root.querySelector('[data-side-status="' + sel + '"]');
      if (status) { status.textContent = d.status; status.className = "status status-" + d.status; }
    });
  }

  function listen(root) {
    (root || document).querySelectorAll("[data-events]").forEach(function (el) {
      if (el.dataset.listening) return;
      el.dataset.listening = "1";
      var source = new EventSource(el.getAttribute("data-events"));
      streams.push({ el: el, source: source });
      source.addEventListener("progress", function (event) { show(el, JSON.parse(event.data)); });
      source.addEventListener("done", function (event) {
        source.close();
        show(el, JSON.parse(event.data));
        window.location.reload();
      });
    });
  }

  // A boosted navigation swaps the body: close the streams of pages gone.
  function prune() {
    streams = streams.filter(function (s) {
      if (document.contains(s.el)) return true;
      s.source.close();
      return false;
    });
  }

  function reveal(root) {
    (root || document).querySelectorAll("[data-check-all]").forEach(function (box) {
      var label = box.closest("label") || box;
      label.hidden = false;
    });
  }

  document.addEventListener("DOMContentLoaded", function () { reveal(document); listen(document); });
  document.addEventListener("htmx:load", function (event) { prune(); reveal(event.target); listen(event.target); });
})();
