const root = document.documentElement;
const header = document.querySelector('.site-head');
const pages = Array.from(header.querySelectorAll('nav a'), link => ({
  link,
  section: document.getElementById(link.hash.slice(1))
}));
const videos = document.querySelectorAll('video');
let current = pages[0];
let scrollTimer;

function highlightSection() {
  const top = header.offsetHeight;
  const line = top + Math.min(260, (window.innerHeight - top) * 0.3);
  const atEnd = window.scrollY + window.innerHeight >= root.scrollHeight - 1;
  let next = pages[0];
  for (const page of pages) {
    if (!atEnd && page.section.getBoundingClientRect().top > line) break;
    next = page;
  }
  if (next === current) return;

  current.section.querySelectorAll('video').forEach(video => {
    if (video !== document.pictureInPictureElement) video.pause();
  });
  current.link.removeAttribute('aria-current');
  current = next;
  current.link.setAttribute('aria-current', 'location');
  document.title = current === pages[0]
    ? 'Cleaning TurtleBot · EECS 106A Team 30'
    : current.link.textContent + ' · Cleaning TurtleBot';
}

// Preserve deep links and avoid adding history entries as the reader scrolls.
function updateAddress() {
  const anchor = document.getElementById(location.hash.slice(1));
  if (current.section.contains(anchor)) return;
  if (current === pages[0] && (!location.hash || location.hash === '#main')) return;
  history.replaceState(history.state, '', current.link.hash);
}

function measureHeader() {
  root.style.setProperty('--nav-height', header.offsetHeight + 'px');
  highlightSection();
}
measureHeader();
new ResizeObserver(measureHeader).observe(header);
window.addEventListener('pageshow', () => {
  highlightSection();
  root.classList.add('ready');
});
window.addEventListener('scroll', () => {
  highlightSection();
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(updateAddress, 160);
}, { passive: true });

document.querySelectorAll('.chapters[data-player]').forEach(list => {
  const player = document.getElementById(list.dataset.player);
  const chapters = Array.from(list.querySelectorAll('a'));
  const starts = chapters.map(link => Number(link.hash.slice(3)));
  chapters.forEach((link, i) => {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      player.currentTime = starts[i];
      player.play().catch(() => player.focus());
      const bounds = player.getBoundingClientRect();
      if (bounds.top < header.offsetHeight || bounds.bottom > window.innerHeight) {
        player.scrollIntoView({ block: 'center' });
      }
    });
  });
  player.addEventListener('timeupdate', () => {
    chapters.forEach((link, i) => {
      if (player.currentTime >= starts[i] && player.currentTime < (starts[i + 1] ?? Infinity)) {
        link.setAttribute('aria-current', 'time');
      } else {
        link.removeAttribute('aria-current');
      }
    });
  });
});
videos.forEach(video => {
  video.addEventListener('play', () => {
    videos.forEach(other => {
      if (other !== video) other.pause();
    });
  });
});
