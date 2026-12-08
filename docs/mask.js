// The initial diagram is complete in HTML and remains readable without JavaScript.
(() => {
  "use strict";
  const figure = document.querySelector(".mask-figure");
  const cursors = figure.querySelectorAll(".cursor");
  const vanilla = document.getElementById("vanilla-keys");
  const strict = document.getElementById("strict-keys");
  const number = document.getElementById("query-number");
  const reading = document.getElementById("mask-reading");
  const toggle = document.getElementById("mask-motion");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let row = Number(number.textContent);
  let direction = 1;
  let playing = !motion.matches;
  let visible = true;
  let timer;

  function keys(count) {
    if (count === 0) return "no keys";
    if (count === 1) return "key 1";
    return "keys 1–" + count;
  }

  function advance() {
    if (row === 5) direction = -1;
    if (row === 1) direction = 1;
    row += direction;
    for (const cursor of cursors) cursor.style.setProperty("--row-y", (row - 1) * 24 + "px");
    vanilla.style.width = row * 24 + "px";
    strict.style.width = (row - 1) * 24 + "px";
    number.textContent = row;
    reading.textContent = "Vanilla reads " + keys(row) + ". Strict reads " + keys(row - 1) + ".";
  }

  function schedule() {
    clearInterval(timer);
    toggle.textContent = playing ? "Pause animation" : "Play animation";
    if (playing && visible && !document.hidden) timer = setInterval(advance, 1800);
  }

  toggle.addEventListener("click", () => { playing = !playing; schedule(); });
  motion.addEventListener("change", () => { playing = !motion.matches; schedule(); });
  document.addEventListener("visibilitychange", schedule);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      schedule();
    }).observe(figure);
  }
  toggle.hidden = false;
  schedule();
})();
