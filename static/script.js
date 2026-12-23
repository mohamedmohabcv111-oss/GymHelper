/* GymHelper — hero entrance choreography
 *
 * 0.00  first paint is an empty panel; the hero image request starts only
 *       after that first paint (double requestAnimationFrame)
 * 1.50  meta labels fade in across the middle band, 1s ease
 * 2.50  small 460px card, rounded and tilted 6 degrees, slides up from the
 *       bottom edge to the center over 0.75s and stops
 * 3.25  a zoomed part of the hero image fades in inside the stopped card;
 *       the card shadow fades out during this pause, before the growth
 * 3.70  card expands to fill the viewport over 0.9s with one ease-out curve,
 *       tilt eases to 0, corners stay rounded (one fixed radius scaled by the
 *       same transform), and the image zooms back out so the whole scene
 *       is revealed
 * 4.20  headline lines wipe upward from bottom left, 80ms apart;
 *       header settles into one row: labels slide top-left, nav and
 *       the primary call to action fade in on the right, 1s ease
 * 4.90  scroll cue fades in
 * 5.60  fully settled
 *
 * Slow connection (hero not loaded by 2.00s): meta labels and headline show
 * while the hero is still loading, and the hero fades in when it arrives.
 * prefers-reduced-motion: reduce: no timers, final hero immediately.
 * Back navigation: final hero, no replay. The entrance never listens to scroll.
 */

(function () {
  'use strict';

  var root = document.documentElement;
  var frame = document.getElementById('frame');
  var brand = document.getElementById('brand');
  var metaCenter = document.getElementById('metaCenter');
  var statusText = document.getElementById('statusText');

  window.__ghIntro = true;

  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var instant = reduce || root.classList.contains('is-done');
  var heroReady = false;
  var slow = false;
  var frameShown = false;
  var img = null;

  function now() {
    return (window.performance && performance.now) ? performance.now() : Date.now();
  }

  /* Schedule at an absolute time from navigation start. */
  function at(ms, fn) {
    var delay = Math.max(0, ms - now());
    return setTimeout(fn, delay);
  }

  function afterPaint(fn) {
    var ran = false;
    function run() {
      if (ran) return;
      ran = true;
      fn();
    }
    if (window.requestAnimationFrame) {
      requestAnimationFrame(function () {
        requestAnimationFrame(run);
      });
    }
    /* Fallback for throttled or hidden tabs; still late enough for first paint. */
    setTimeout(run, 1500);
  }

  function measure() {
    var vw = document.documentElement.clientWidth || window.innerWidth || 1280;
    var vh = window.innerHeight || 720;

    var b = brand.getBoundingClientRect();
    var c = metaCenter.getBoundingClientRect();

    root.style.setProperty('--band-dy', Math.round(vh / 2 - (b.top + b.height / 2)) + 'px');
    root.style.setProperty('--center-dx', Math.round(vw / 2 - (c.left + c.width / 2)) + 'px');

    var cardW = 460;
    root.style.setProperty('--frame-h', (cardW * vh / vw).toFixed(2) + 'px');
    root.style.setProperty('--frame-start', (cardW / vw).toFixed(4));
  }

  function injectHero() {
    if (img) return;
    img = new Image();
    img.className = 'frame__img';
    img.decoding = 'async';
    img.width = 1392;
    img.height = 752;
    img.alt = frame.getAttribute('data-hero-alt') || '';

    var full = frame.getAttribute('data-hero');
    var small = frame.getAttribute('data-hero-small');
    if (full && small) {
      img.srcset = small + ' 640w, ' + full + ' 1392w';
      img.sizes = '100vw';
    }

    img.addEventListener('load', onHeroReady, { once: true });
    img.addEventListener('error', onHeroReady, { once: true });
    img.src = full;
    frame.insertBefore(img, frame.firstChild);
  }

  function onHeroReady() {
    if (heroReady) return;
    heroReady = true;
    /* Decode now, while the page is still empty, so the reveal does not hit
       a decode pause and the image fades in without a hitch. */
    if (img && img.decode) {
      img.decode().then(function () {}, function () {});
    }
    if (slow) showFrameFinal();
  }

  function showFrameFinal() {
    if (frameShown) return;
    frameShown = true;
    root.classList.add('is-slow', 'is-frame', 'is-full');
    if (statusText) statusText.textContent = 'Ready';
  }

  function finishNow() {
    if (statusText) statusText.textContent = 'Ready';
    root.classList.add('is-band', 'is-frame', 'is-reveal', 'is-full', 'is-copy', 'is-cue', 'is-settled');
    frameShown = true;
    afterPaint(injectHero);
  }

  measure();

  if (instant) {
    finishNow();
    return;
  }

  /* Hero asset starts loading after first paint. */
  afterPaint(injectHero);

  /* Meta labels always arrive at 1.5s so the page is never blank for long. */
  at(1500, function () {
    root.classList.add('is-band');
  });

  /* Decide the path at 2s: normal entrance or slow-connection escape. */
  at(2000, function () {
    if (heroReady) {
      normalRest();
    } else {
      slowPath();
    }
  });

  function normalRest() {
    at(2500, function () {
      root.classList.add('is-frame');
    });
    /* Reveal starts when the card has stopped. If decoding is still busy, the
       expansion waits for the reveal, so the image never appears mid-expand. */
    at(3250, revealNow);
  }

  function revealNow() {
    if (!img || !img.decode) {
      doReveal();
      return;
    }
    var done = false;
    function run() {
      if (done) return;
      done = true;
      doReveal();
    }
    img.decode().then(run, run);
    /* Fallback if decode never settles on this browser. */
    setTimeout(run, 300);
  }

  function doReveal() {
    root.classList.add('is-reveal');
    if (statusText) statusText.textContent = 'Ready';
    var fullAt = Math.max(3700, Math.round(now()) + 450);
    at(fullAt, function () {
      root.classList.add('is-full');
    });
    at(fullAt + 500, function () {
      root.classList.add('is-copy');
      root.classList.add('is-settled');
    });
    at(fullAt + 1200, function () {
      root.classList.add('is-cue');
    });
  }

  function slowPath() {
    slow = true;
    root.classList.add('is-slow', 'is-copy');
    if (statusText) statusText.textContent = 'Calibrating';
    at(2550, function () {
      root.classList.add('is-cue');
    });
    at(3750, function () {
      root.classList.add('is-settled');
    });
    /* In case the image finished between the 2s check and now. */
    if (heroReady) showFrameFinal();
  }
})();
