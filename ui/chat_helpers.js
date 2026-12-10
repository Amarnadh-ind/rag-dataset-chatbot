(function () {
  if (window.__ragUiInstalled) return;
  window.__ragUiInstalled = true;

  var ROOT = '.st-key-chat_scroll';
  var lastCount = -1, btn = null, scroller = null, timer = null;

  function findScroller() {
    var root = document.querySelector(ROOT);
    if (!root) return null;
    var cands = [root];
    root.querySelectorAll(':scope > div, :scope > div > div, [data-testid="stVerticalBlock"]').forEach(function (e) { cands.push(e); });
    for (var i = 0; i < cands.length; i++) {
      var oy = getComputedStyle(cands[i]).overflowY;
      if ((oy === 'auto' || oy === 'scroll') && cands[i].clientHeight > 0) return cands[i];
    }
    return null;
  }

  function ensureBtn() {
    if (btn && document.body.contains(btn)) return btn;
    btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'jump-latest';
    btn.setAttribute('aria-label', 'Jump to latest message');
    btn.textContent = '↓  Jump to latest';   // no markup in this file: st.html's sanitiser drops scripts that contain tags
    btn.addEventListener('click', function () {
      if (scroller) scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' });
    });
    document.body.appendChild(btn);
    return btn;
  }

  function toggle() {
    var b = ensureBtn();
    if (!scroller) { b.classList.remove('show'); return; }
    var gap = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    b.classList.toggle('show', gap > 120);
  }

  function update() {
    scroller = findScroller();
    if (!scroller) { lastCount = -1; toggle(); return; }
    var count = scroller.querySelectorAll('[data-testid="stChatMessage"]').length;
    if (count !== lastCount) {           // only when messages were added/removed, never on unrelated reruns
      var first = lastCount === -1;
      lastCount = count;
      scroller.scrollTo({ top: scroller.scrollHeight, behavior: first ? 'auto' : 'smooth' });
    }
    if (!scroller.__ragBound) {
      scroller.__ragBound = true;
      scroller.addEventListener('scroll', toggle, { passive: true });
    }
    toggle();
  }

  new MutationObserver(function () {
    clearTimeout(timer);
    timer = setTimeout(update, 80);
  }).observe(document.body, { childList: true, subtree: true });

  update();
})();
