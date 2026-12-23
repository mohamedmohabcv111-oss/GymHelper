# GymHelper landing page

Four files, no build step, no npm, no CDN. Drop them into your Flask project.

```
gymhelper-landing/
  index.html
  style.css
  script.js
  assets/hero.jpg      (1258 x 645)
```

## Preview it standalone first

Double-click `index.html`, or run `python3 -m http.server` in this folder and open
`http://localhost:8000`. Everything is relative, so it works straight off the
filesystem, no server needed.

## Putting it in the Flask app

1. `index.html` goes into `templates/`. If you already have a `templates/index.html`,
   either rename this one (`templates/landing.html`) or copy the body into your
   existing template.
2. `style.css`, `script.js` and the whole `assets/` folder go into `static/`.
   You end up with `static/style.css`, `static/script.js`, `static/assets/hero.jpg`.

3. In the template, swap the four plain paths for `url_for` calls:

   | Find | Replace with |
   | --- | --- |
   | `<link rel="stylesheet" href="style.css">` | `<link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">` |
   | `<link rel="preload" as="image" href="assets/hero.jpg">` | `<link rel="preload" as="image" href="{{ url_for('static', filename='assets/hero.jpg') }}">` |
   | `<img ... src="assets/hero.jpg" ...>` | `<img ... src="{{ url_for('static', filename='assets/hero.jpg') }}" ...>` |
   | `<script src="script.js"></script>` | `<script src="{{ url_for('static', filename='script.js') }}"></script>` |

4. Point a route at it:

```python
@app.route("/")
def landing():
    return render_template("landing.html")
```

That's it. No JS build, no imports, no `fetch`, so nothing breaks under Flask's
static handling.

## How the page behaves

- `index.html` is a complete page (`<html>`, `<head>`, `<body>`). If you have a
  `base.html`, keep its `<head>` bits (fonts, analytics) and paste the `.hero` and
  `<main class="page">` blocks into it, keeping the CSS and JS links.
- The entrance is driven by `script.js`. If JavaScript is off, or the visitor has
  "reduce motion" on, the page simply renders in its final state.
- Timing lives in one place at the bottom of `script.js`: the `after(...)` calls
  inside `start()`. The `3750` is when the header settles; the `1500` is the
  minimum empty beat while the hero image loads.
- Below 768px the tilt and the zoom are dropped (the hero just starts full width)
  and only the headline wipe plays.
- Nav links are in-page anchors: `#features`, `#studio`, `#setup`. Point them at
  real routes when those pages exist. The "Start Coaching" buttons go to `#setup`.
- Colours and spacing are CSS variables at the top of `style.css` (`--cream`,
  `--ink`, `--teal`, `--pad`).

## Notes

- The hero image is `assets/hero.jpg`, 1258 x 645, cleaned: white border cropped and
  the old baked-in header and tagline removed. All wording on the page is real text
  in the HTML.
- No scroll hijacking: the page scrolls normally and the hero is just a tall block.
