# GymHelper landing page — entrance notes

## Files

- `templates/landing.html` — landing page markup. All copy is real text in the DOM.
- `static/style.css` — landing styles. Uses GymHelper tokens from `static/js/tailwind-config.js` (`#FAF8F5`, `#EFECE6`, `#00668A`, `#C4E7FF`, `#171C20`, `#E3E1DC`) and type (Instrument Sans, Red Hat Mono).
- `static/script.js` — entrance choreography. No scroll listeners.
- `static/assets/hero.jpg` (1392×752, 29 KB) and `static/assets/hero-640.jpg` (640×346, 9.4 KB) — original 3D render of a ceramic kettlebell with a teal handle on a pale-blue coaching disc and steel plates.
- `tests/test_gymhelper.py` — landing copy assertions updated.

## Content

| Slot | Text |
|---|---|
| Meta left | GymHelper |
| Meta centre | AI strength and nutrition coach |
| Meta right | spinner + Calibrating |
| Headline | Lift with real numbers / Eat for your macros / Coached by GymHelper |
| Scroll cue | Scroll |
| Navigation | Features, How it works, Coach |
| Primary call to action | Start Coaching → `/setup` |

## Acceptance criteria and how each was verified

Checked with headless Chrome (CDP) against the local Flask server at `http://127.0.0.1:5000/`, plus Lighthouse 12.6.1 mobile. Test viewport: 1440×900 desktop, 390×844 mobile.

| Criterion | Result | How it was checked |
|---|---|---|
| Cold load plays once, in order | Pass | A fresh page with cache disabled logs the root classes: meta band 1.50 s, card slide from the bottom edge 2.50 s (0.75 s), zoomed image reveal 3.25 s (0.42 s fade), expansion 3.70 s (0.9 s), headline wipe + header settle 4.20 s, scroll cue 4.90 s. The centre meta line stays hidden during the entrance and fades in with the settled header, so it never crosses the card. The reveal starts on the frame after the card stops and finishes before the expansion starts. If image decoding is still busy, the expansion waits for the reveal (up to 300 ms), so the image never appears in the middle of the expansion. |
| Total time to settled hero: 4–6 s | Pass | Last animation ends at about 5.60 s: headline last line 4.20 + 0.08 + 0.9 = 5.18 s, header 4.20 + 1 = 5.20 s, cue 4.90 + 0.7 = 5.60 s. |
| Lighthouse performance > 85 on mobile | Pass (97) | `npx lighthouse@12.6.1` with mobile form factor and simulated throttling: performance 97, LCP 1.5 s, TBT 0 ms, Speed Index 4.4 s, CLS 0.00045. |
| CLS < 0.1, nothing shifts when hero lands | Pass | `layout-shift` PerformanceObserver on cold load: desktop CLS 0.00013, mobile 0.00046, slow 3G 0.00109. The frame scales with `transform` and a counter-scaled `border-radius`, so it causes no layout change. |
| Slow 3G: meta + headline before hero, no blank over 4 s | Pass | Throttled to 500 ms latency and 30 KB/s: first contentful paint 1.76 s, headline visible 2.41 s, meta labels visible 2.81 s, hero image arrived about 5.1 s. The slow path starts when the hero is not loaded at 2.0 s. |
| Hero asset < 2 MB, loaded after first paint, never blocks headline | Pass | `hero.jpg` is 29 KB, `hero-640.jpg` is 9.4 KB. Resource timing in headless Chrome: first paint 560 ms, `hero.jpg` request started 566 ms. With JS on, the `<img>` is created and requested after a double `requestAnimationFrame`. Headline text is DOM text and shows on its own timers. |
| `prefers-reduced-motion` skips entrance | Pass | Emulated `prefers-reduced-motion: reduce`: the `is-done` state was set before paint, all final classes were present at 0.55 s, no staged timers ran, and the screenshot showed the final hero. |
| Below 768px: no tilt, no scale-up, text reveal only | Pass | At 390×844 the frame measured 390×844 with `transform: none` and `border-radius: 0px`; the mobile browser picked `hero-640.jpg`; the headline still wipes in over three lines at 80 ms stagger. |
| JS disabled: final hero, all text visible | Pass | With script execution disabled, the `<noscript>` image loaded at full viewport, the headline lines had `transform: none`, and the header nav, headline, and scroll cue had full opacity. |
| No replay on scroll or back | Pass | After scroll to 900 px and back, no new entrance events fired. After moving to `/setup` and using `history.back()`, the finished hero came back with all six entrance events unchanged and no new events. The head script marks `back_forward` navigation as done, and bfcache restores the finished DOM. |
| No scroll hijacking | Pass by code review | The entrance code adds no wheel, key, or touch handlers. The scroll cue is a plain `#features` anchor; `scroll-behavior: smooth` is disabled under reduced motion. |
| Text is real, selectable, screen-reader readable | Pass | All meta labels, headline lines, nav links, and the cue are HTML text. The spinner and cue bar are `aria-hidden` decoration. The render has no baked-in text. |

## Frame timing check

Measured with headless Chrome 1440×900 on the Intel UHD 630 GPU (ANGLE Direct3D 11), against the local Flask server. Frames were sampled with a continuous `requestAnimationFrame` loop, `long-animation-frame` entries, and a Chrome trace aligned to `performance.mark` timestamps set at each class change. A dropped frame is an interval over 1.5× the 16.7 ms median. Five cold runs were recorded after each change.

| Phase | Before | After |
|---|---|---|
| Slide 2.50–3.25 s | 0 dropped frames | 0 dropped frames in 5/5 runs (max 16.8–17.0 ms) |
| Reveal 3.25–3.70 s | 1 dropped frame (33 ms) in 2/5 runs; 23 ms image decode on first draw | 0 dropped frames in 5/5 runs (max 16.8–18.1 ms) |
| Expansion 3.70–4.60 s | 1 dropped frame (33–100 ms) in 5/5 runs; first 3 GPU frames took 12–19 ms each | 0 dropped frames in 5/5 runs (max 16.8–16.9 ms) |
| Headline + header 4.20–5.60 s | 0 dropped frames | 0 dropped frames in 5/5 runs |

One frame of 33–50 ms still occurs at about 1.6 s when the meta labels first appear (web font swap). It is outside the card motion (before the slide starts).

What the trace showed and what changed:

- The card frame is now laid out at the full viewport size and scaled down to 460 px with a `transform` (start scale `460 / viewport width`, set as `--frame-start`). Its content is rasterised once at the final size, so the slide and expansion only change transform and opacity. The `border-radius` is fixed at 24 px in layout pixels: it looks like 7.7 px on the small card, ends at exactly 24 px on the full page, and never animates (an animated radius forced a main-thread paint every frame).
- The image is decoded early with `img.decode()` after load, and painted from the start at opacity 0.002 (below what the eye can see), so decode, raster and upload happen while the page is blank. The reveal is then a pure opacity fade with no hitch.
- The soft card shadow fades out during the reveal pause (3.25–3.70 s) and its layer is removed (`display: none`) during the expansion. With the shadow layer drawn during growth, the expansion dropped a frame in 4/4 runs; without it, 12/12 runs were clean.
- Card and image still use one ease-out curve, so there is no second start or stop in the growth.

## Notes and limits

- Lighthouse ran against the local Flask development server, so real hosting latency is not included.
- The hero image was checked visually at 460 px in the tilted card and at 1440×900 full viewport, plus mobile 390×844 screenshots. Mobile keeps the full-width frame with no scale-up, no tilt and no card shadow.
- Frame timing was measured in headless Chrome with GPU acceleration, not on a physical phone or in Safari or Firefox. Headless GPU timings can differ from a normal browser window.
- Not checked on a physical phone, Safari, or Firefox. Trackpad, touch, and keyboard scrolling were not tested by hand; the page uses native scrolling only.
- The entrance waits for the hero asset at 2.0 s. On a slow connection the text is shown first and the hero fades in behind it when it arrives. This is intentional to meet the slow-3G requirement.
