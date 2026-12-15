// Section links remain visible without JavaScript. Collapse them on small screens once the menu works.
(() => {
  const nav = document.querySelector('.site-nav');
  const toggle = nav.querySelector('.nav-toggle');
  const links = Array.from(nav.querySelectorAll('#section-links a'));
  const sections = links.map(link => document.getElementById(link.hash.slice(1)));
  const closeMenu = () => toggle.setAttribute('aria-expanded', 'false');
  toggle.hidden = false;
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
  });
  nav.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
      closeMenu();
      toggle.focus();
    }
  });
  document.addEventListener('click', (event) => {
    if (toggle.getAttribute('aria-expanded') === 'true' && !toggle.contains(event.target)) { closeMenu(); }
  });
  nav.addEventListener('focusout', (event) => {
    if (event.relatedTarget && !nav.contains(event.relatedTarget)) { closeMenu(); }
  });

  let current;
  const setCurrent = (link) => {
    if (current === link) { return; }
    if (current) { current.removeAttribute('aria-current'); }
    current = link;
    current.setAttribute('aria-current', 'location');
  };
  const highlightSection = () => {
    const top = nav.getBoundingClientRect().bottom + 1;
    let index = sections.length - 1;
    if (window.scrollY + window.innerHeight < document.documentElement.scrollHeight - 1) {
      while (index > 0 && sections[index].getBoundingClientRect().top > top) { index--; }
    }
    setCurrent(links[index]);
  };
  window.addEventListener('hashchange', () => {
    const target = links.find(link => link.hash === location.hash);
    if (target) { setCurrent(target); }
  });
  window.addEventListener('scroll', highlightSection, { passive: true });
  window.addEventListener('resize', highlightSection);
  highlightSection();
})();

// Lazy video playback: a gallery video loads and plays only while it is on screen.
document.addEventListener('DOMContentLoaded', () => {
  const videos = document.querySelectorAll('video[data-lazy]');
  if (!('IntersectionObserver' in window)) {
    videos.forEach((v) => { v.src = v.dataset.src; v.play().catch(() => {}); });
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.src) { v.src = v.dataset.src; }
        v.play().catch(() => {});
      } else if (!v.paused) {
        v.pause();
      }
    });
  }, { rootMargin: '200px 0px', threshold: 0.05 });
  videos.forEach((v) => io.observe(v));

  const copy = document.getElementById('copy-bibtex');
  if (copy) {
    copy.addEventListener('click', () => {
      const text = document.getElementById('bibtex').innerText;
      navigator.clipboard.writeText(text).then(() => { copy.innerText = 'Copied'; setTimeout(() => { copy.innerText = 'Copy'; }, 1500); })
        .catch(() => { const r = document.createRange(); r.selectNode(document.getElementById('bibtex')); window.getSelection().addRange(r); });
    });
  }
});

// GitHub star count next to the Code button. Hidden when the count cannot be loaded.
(() => {
  const el = document.getElementById('gh-stars');
  if (!el) { return; }
  const KEY = 'gh-stars:insait-institute/GaussianDiT';
  const show = (n) => {
    const text = n >= 1000 ? (n / 1000).toFixed(1).replace(/\.0$/, '') + 'k' : String(n);
    el.querySelector('.gh-stars-n').textContent = text;
    el.title = n + ' GitHub stars';
    el.hidden = false;
  };
  let cached = null;
  try { cached = JSON.parse(sessionStorage.getItem(KEY)); } catch (e) { cached = null; }
  if (cached && typeof cached.n === 'number') {
    show(cached.n);
    if (Date.now() - cached.t < 10 * 60 * 1000) { return; }
  }
  fetch('https://api.github.com/repos/insait-institute/GaussianDiT')
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))))
    .then((d) => {
      if (typeof d.stargazers_count !== 'number') { return; }
      show(d.stargazers_count);
      try { sessionStorage.setItem(KEY, JSON.stringify({ n: d.stargazers_count, t: Date.now() })); } catch (e) { /* storage blocked */ }
    })
    .catch(() => {});
})();
