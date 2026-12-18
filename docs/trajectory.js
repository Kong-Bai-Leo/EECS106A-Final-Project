// Each clip is a single synchronized pair. All plots use the same 50 ms samples as the video.
const motions = {
  reach: {
    seconds: 9.5, joint: 'Shoulder lift', scale: ['30', '15', '0'],
    note: 'Watch the pauses between poses as the jaws approach the rag.',
    alt: 'The original shoulder velocity falls to zero between poses. The smoothed shoulder continues to move.'
  },
  wipe: {
    seconds: 9.65, joint: 'Pan', scale: ['25', '0', '−25'],
    note: 'Watch the arm slow down and reverse at the ends of each 36° stroke.',
    alt: 'The original pan velocity drops abruptly to zero at each edge. The smoothed velocity curves through zero before the next sweep.'
  },
  fold: {
    seconds: 9.8, joint: 'Shoulder lift', scale: ['0', '−15', '−30'],
    note: 'After releasing the rag, the smoothed arm reaches its folded pose first.',
    alt: 'The original shoulder stops repeatedly as it folds. The smoothed shoulder returns to rest sooner.'
  }
};

function setupMotionComparison(figure) {
  const video = figure.querySelector('video');
  const play = figure.querySelector('#motion-play');
  const seek = figure.querySelector('#motion-seek');
  const clock = figure.querySelector('#motion-clock');
  const rate = figure.querySelector('#motion-rate');
  const tabs = figure.querySelectorAll('[data-motion]');
  const traces = figure.querySelector('.motion-traces');
  const plot = traces.querySelector('img');
  const narrow = matchMedia('(max-width: 660px)');
  const still = figure.querySelector('.motion-second img');
  const canvas = figure.querySelector('.motion-second canvas');
  const context = canvas.getContext('2d');
  let active = 'wipe';
  let pendingSeek = null;

  // On a phone, stack the two halves of the same frame without a second playback clock.
  function drawAfter() {
    if (!narrow.matches || video.readyState < 2) return;
    const half = video.videoWidth / 2;
    context.drawImage(video, half, 0, half, video.videoHeight, 0, 0, canvas.width, canvas.height);
    canvas.hidden = false;
    still.hidden = true;
  }

  function updateTime(t) {
    const duration = motions[active].seconds;
    seek.value = t;
    clock.textContent = t.toFixed(2) + ' / ' + duration.toFixed(2) + ' s';
    traces.style.setProperty('--cursor', 100 * t / duration + '%');
  }

  function updateFrame() {
    if (pendingSeek === null) updateTime(video.currentTime);
    drawAfter();
  }

  function start() {
    video.play().catch(() => {
      if (video.error) video.controls = true;
    });
  }

  function toggle() {
    if (video.paused) start();
    else video.pause();
  }

  function choose(name) {
    if (name === active) return;
    const playing = !video.paused;
    const motion = motions[name];
    const base = './media/trajectory/' + name;
    active = name;
    tabs.forEach(tab => tab.setAttribute('aria-pressed', String(tab.dataset.motion === name)));
    figure.querySelector('#motion-note').textContent = motion.note;
    figure.querySelector('#motion-joint').textContent = motion.joint + ' velocity (°/s)';
    figure.querySelectorAll('.motion-scale span').forEach((label, i) => label.textContent = motion.scale[i]);
    plot.alt = motion.alt;
    plot.src = base + '.svg';
    traces.style.setProperty('--tick', 200 / motion.seconds + '%');
    pendingSeek = null;
    seek.max = motion.seconds;
    updateTime(0);
    canvas.hidden = true;
    still.hidden = false;
    video.poster = still.src = base + '.jpg';
    video.src = figure.querySelector('#motion-open').href = base + '.mp4';
    if (playing) start();
  }

  tabs.forEach(tab => tab.addEventListener('click', () => choose(tab.dataset.motion)));
  play.addEventListener('click', toggle);
  video.addEventListener('click', toggle);
  video.addEventListener('play', () => play.textContent = 'Pause');
  video.addEventListener('pause', () => play.textContent = 'Play');
  rate.addEventListener('change', () => video.playbackRate = Number(rate.value));
  video.addEventListener('loadedmetadata', () => {
    video.playbackRate = Number(rate.value);
    if (pendingSeek !== null) {
      video.currentTime = pendingSeek;
      pendingSeek = null;
    }
  });
  function scrub() {
    video.pause();
    const t = seek.valueAsNumber;
    if (video.readyState) video.currentTime = t;
    else {
      pendingSeek = t;
      video.preload = 'metadata';
    }
    updateTime(t);
  }
  seek.addEventListener('input', scrub);
  plot.addEventListener('click', event => {
    seek.value = motions[active].seconds * event.offsetX / plot.clientWidth;
    scrub();
  });
  narrow.addEventListener('change', drawAfter);
  video.addEventListener('seeked', updateFrame);
  video.addEventListener('loadeddata', updateFrame);
  if (video.requestVideoFrameCallback) {
    video.requestVideoFrameCallback(function frame() {
      updateFrame();
      video.requestVideoFrameCallback(frame);
    });
  } else {
    video.addEventListener('timeupdate', updateFrame);
  }
  figure.querySelector('.motion-picker').hidden = false;
  figure.querySelector('.motion-controls').hidden = false;
  figure.classList.add('enhanced');
  video.controls = false;
  video.loop = true;
}

document.querySelectorAll('.motion-demo').forEach(setupMotionComparison);
