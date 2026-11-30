# wallswipe

Tinder for wallpapers. Search several wallpaper sites at once, get one fused stream,
swipe **right to download** the original-resolution file into a folder, **left to skip**.
Anything you've swiped is remembered and never shown again.

Single-file Python (stdlib only) + one HTML page. It runs a local server on 127.0.0.1
and opens itself in a chromeless Chromium app window (falls back to your default browser).

## Run

```sh
./wallswipe.py              # opens the window; closing it stops the server
./wallswipe.py --no-window  # just serve, prints the URL
```

Install as an app:

```sh
ln -s "$PWD/wallswipe.py" ~/.local/bin/wallswipe
cp wallswipe.desktop ~/.local/share/applications/
```

## Taste model (optional)

A local image model that learns from your swipes: every card gets a `🤖 yes 78%` /
`🤖 no 64%` guess, and "For you" ranks its candidates by it. It looks at each thumbnail
with CLIP (ViT-L/14, frozen) and trains a small classifier on your verdicts, retrained
after every swipe in milliseconds. Needs its own venv, since wallswipe itself stays
stdlib-only:

```sh
uv venv --python 3.13 ~/.local/share/wallswipe/venv
VIRTUAL_ENV=~/.local/share/wallswipe/venv uv pip install torch open_clip_torch pillow numpy
```

(or point `WALLSWIPE_PYTHON` at any Python that has those). The first start downloads the
CLIP weights (~900 MB); it uses CUDA if available (~1 GB VRAM), CPU otherwise. It needs
at least 20 swipes with 5 of each verdict, and backfills older swipes from their
Wallhaven thumbnails. The Taste panel shows how accurate it is on swipes it wasn't trained
on. Without the venv everything works as before, minus the guesses.

## Sources

| Source    | Key needed | Env var               | Notes |
|-----------|------------|-----------------------|-------|
| Wallhaven | no         | `WALLHAVEN_API_KEY`   | SFW only. Server-side ratio / resolution / category filters. |
| Unsplash  | yes (free) | `UNSPLASH_ACCESS_KEY` | https://unsplash.com/oauth/applications |
| Pexels    | yes (free) | `PEXELS_API_KEY`      | https://www.pexels.com/api/ |

Sources without a key show up greyed out. If the env var is unset and a `secret`
command is on `PATH`, it tries `secret get wallhaven.api_key` / `unsplash.access_key` /
`pexels.api_key`.

## Controls

| Action           | Mouse                | Keys                  |
|------------------|----------------------|-----------------------|
| Download         | drag right / ♥       | `→` `L` `D`           |
| Skip             | drag left / ✕        | `←` `H` `A`           |
| Undo             | ↶                    | `Z` `U` `Backspace` (also deletes the downloaded file) |
| Open source page | ↗                    | `O`                   |
| Search           |                      | `/`                   |

Filters: sort (relevance / top / latest / random), aspect ratio (incl. 21:9 and 32:9),
minimum resolution, sources, Wallhaven categories. They persist between runs.

## Files

- Downloads: `~/Pictures/Wallpapers` by default — click the folder button to change it.
  Named `<source>-<id>.<ext>`.
- Mirror (optional): set `"mirror": "remote:folder"` in `config.json` to copy every download
  to an [rclone](https://rclone.org) remote (any backend: Proton Drive, Google Drive, S3, …);
  undo deletes it there too, and anything missing is uploaded on start. One way only:
  to get other devices' downloads, `rclone copy remote:folder ~/Pictures/Wallpapers`.
- Image cache: `~/.cache/wallswipe/` (capped at 1 GB, oldest first). Cards only appear
  once their full-resolution image is downloaded and decoded; the next 10 are kept ready
  in the background, and a right-swipe copies the cached file instead of downloading again.
- Taste (`T` or the ♥ Taste button): which tags, categories and shapes you swipe right on
  more than left, from Wallhaven's tags for every swipe (fetched in the background,
  ~40/min; older swipes are backfilled on start). Click a tag to search it.
- For you (sort menu): searches built from your taste instead of a query. Each page searches a
  few liked tags (random order, so it never runs dry) and excludes your most-skipped tags;
  the green badge says which tag found it. Anything typed in the search box is added to
  every search. With the taste model it also pulls untagged random pages, ranks everything
  and only shows what it guesses you'd like (at least the top 8 per page), plus two
  `🎲 wildcard`s it guessed no on, so it keeps learning outside its comfort zone. Without
  the model it puts your favourite shapes first instead. Needs a few likes first.
- Search history: dropdown under the search box (↑/↓, Enter, ✕ to forget one); picking an
  entry restores its filters too. Last 100 searches, in `history.json`.
- State: `~/.local/state/wallswipe/` (`config.json`, `seen.json`, `history.json`,
  `embeddings.npz` with the model's view of every swiped wallpaper). Delete `seen.json`
  to see skipped wallpapers again.
