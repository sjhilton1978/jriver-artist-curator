# JRiver Artist Image Curator

A locally hosted Docker service that builds and maintains a high-resolution, AI-curated artist slideshow library for **JRiver Media Center** (including native **JRiver Media Center 36 Theater View Rich Data** support across Library Server clients).

## Features

- **Automatic Artist Discovery:** Queries your JRiver Server directly via MCWS (`MCWS/v1/Library/Values` on `Album Artist` for audio files) and/or scans a local music directory.
- **Multi-Source Image Aggregation:**
  - **Identity-anchored (MusicBrainz MBID):** Fanart.tv, TheAudioDB, Wikimedia Commons & Wikipedia, Discogs, Bandcamp (via MusicBrainz URL relations), Genius, and Deezer.
  - **Sparse-artist keyword fallbacks:** Openverse (Creative Commons / Flickr concert photography) and an optional self-hosted **SearXNG** instance — automatically triggered only when structured music databases return fewer than `KEYWORD_FALLBACK_THRESHOLD` candidates.
- **Technical Filtering & Two-Tier Fallback:**
  - Enforces landscape aspect ratio and HD+ resolution (`1280×720+`, capped at 4K) with perceptual-hash (`pHash`) deduplication against both new candidates and existing files on disk.
  - Automatically relaxes thresholds (`800×500+`, aspect `≥ 0.95`) for sparse/obscure artists with fewer than `FALLBACK_MIN_IMAGES` (default `3`) strict widescreen hits, allowing clean `1000×1000` studio portraits from Deezer/Genius/Discogs without diluting major artists.
- **Local AI Vision Curation (Ollama):** Vets candidates with a local vision model (e.g. `gemma4:E4B`, `gemma3:4b`, or `qwen2.5vl:7b`) to reject stock watermarks, tour-date flyers, screenshots, and poor crops while keeping clean promotional portraits, studio shots, live concert photos, and tasteful fanart backdrops. Supports custom extra curation rules via `OLLAMA_MUSIC_PROMPT_EXTRA` and `OLLAMA_VIDEO_PROMPT_EXTRA`.
- **Native JRiver MC 36 Rich Data Sync:** Automatically packages each artist's curated JPEGs into an uncompressed (`ZIP_STORED`) `artist_images.zip`, imports it into JRiver via MCWS (`Library/Import`), and links its integer `Key` to the artist's tracks (`File/SetInfo` on `Rich Data`) without overwriting existing Rich Data (such as album booklets).
- **Embedded Metadata Tags:** Writes `EXIF:Artist`, `IPTC:By-line`/`Keywords`, and `XMP-dc:Creator` into every saved JPEG via ExifTool.
- **Optional Video Support (Movies, TV Shows & Music Videos):** Discovers Movies, TV Series, and Music Videos via JRiver MCWS; curates textless 1080p/4K backdrops from **TheMovieDB (TMDb)**, **Fanart.tv**, and optional SearXNG; stores them under `_movies/` and `_tv/` (`movie_images.zip` / `series_images.zip`); links Music Videos directly to their artist's existing `artist_images.zip`; and supports Music / Movies / TV tabs in the Web Review UI.
- **Built-In Web Review UI, Settings & Permanent Blocklist:** Browse curated images from your phone or desktop (`http://<host>:8787`), jump straight to **▶ Now Playing** in JRiver Theater View (music, movies, or TV), trigger manual runs or per-item **↻ Re-curate** with live log output, adjust non-secret curation settings and extra AI prompt rules directly in **⚙ Settings & Run** (persisted in SQLite on top of `.env`), and click **Reject & Block** to permanently blocklist both URL and `pHash` (immune even to `--force`), delete the file, and immediately rebuild the Rich Data zip. Supports optional built-in **OIDC (SSO)** and/or **local username/password** authentication.

---

## Image Sources Overview

| Source | API Key Required? | Notes |
| --- | --- | --- |
| **MusicBrainz** | No (set `MUSICBRAINZ_USER_AGENT`) | Resolves exact artist MBIDs + Wikidata, Discogs, and Bandcamp links |
| **Fanart.tv** | Free personal key ([get key](https://fanart.tv/get-an-api-key/)) | Best source for clean 1920×1080 widescreen TV backdrops |
| **TheAudioDB** | Free key `2` included | Good widescreen artist fanart & banners |
| **Wikimedia / Wikipedia** | No | High-res concert & press photography (great for indie/regional acts) |
| **Discogs** | Free Personal Access Token ([settings](https://www.discogs.com/settings/developers)) | Deep archive of classic, obscure, and indie artist press photos |
| **Bandcamp** | No | Official artist headers & bio photos via MusicBrainz link |
| **Genius** | Free Client Access Token ([api-clients](https://genius.com/api-clients)) | Widescreen artist headers & portraits |
| **Deezer** | No | Clean `1000×1000` artist portraits (fallback tier for sparse artists) |
| **Openverse** | Optional free OAuth ([register](https://api.openverse.org/v1/auth_tokens/register/)) | Creative Commons concert photos (Flickr + archives); OAuth raises rate limit from ~5/hr to 100/min |
| **TheMovieDB (TMDb)** | Free v3 key or v4 Bearer token ([settings](https://www.themoviedb.org/settings/api)) | Optional video mode: textless 1080p/4K movie & TV backdrops and scene stills |
| **SearXNG** | Self-hosted (`SEARXNG_URL`) | Catch-all fallback; requires `json` under `search.formats` in SearXNG `settings.yml` |

---

## Quick Start

### 1. Configure `.env`
```bash
cp .env.example .env
```
Edit `.env` and set at minimum:
- `HOST_OUTPUT_DIR` — destination folder for per-artist images (e.g. `/mnt/media/ArtistImages`)
- `HOST_STATE_DIR` — local disk path for SQLite state (avoid SMB/CIFS network mounts for SQLite locking)
- `PUID` / `PGID` — UID/GID with write access to `HOST_OUTPUT_DIR` (use `0`/`0` if writing through a `root`-owned CIFS mount)
- `JRIVER_URL` — your JRiver Server MCWS URL (default port `52199`)
- `OLLAMA_HOST` & `OLLAMA_MODEL` — your existing Ollama instance (e.g. `gemma4:E4B`, `gemma3:4b`, or `qwen2.5vl:7b`)
- `MUSICBRAINZ_USER_AGENT` — contact string per MusicBrainz API etiquette
- `FANART_API_KEY` (and optionally `DISCOGS_TOKEN`, `GENIUS_ACCESS_TOKEN`, `OPENVERSE_CLIENT_ID`/`SECRET`, `SEARXNG_URL`)

### 2. Pull a Vision Model on Ollama (if not already installed)
```bash
ollama pull gemma4:E4B     # Great balance of speed & visual judgment on 8 GB GPUs
# Alternatives:
# ollama pull gemma3:4b
# ollama pull qwen2.5vl:7b
```

### 3. Build & Verify Connectivity
```bash
docker compose build
docker compose run --rm jriver-artist-curator test-jriver
docker compose run --rm jriver-artist-curator test-ollama
docker compose run --rm jriver-artist-curator test-sources --artist "Pink Floyd" --all
```

### 4. Test on a Small Batch, Then Start Daemon Mode
```bash
# Dry-run one artist to inspect AI accept/reject decisions
docker compose run --rm jriver-artist-curator run --artist "Pink Floyd" --dry-run

# Curate your first 5 artists
docker compose run --rm jriver-artist-curator run --limit 5

# Start scheduled background daemon + Web Review UI (port 8787)
docker compose up -d
docker compose logs -f
```

---

## JRiver MC 36 Rich Data Sync (Theater View Slideshow)

JRiver Media Center 36 allows Theater View's media slideshow (under **Options → Theater View → Appearance → Theme → Online media slideshow / Media slideshow**) to pull from **Rich Data images**, which sync automatically over Library Server to remote clients.

1. Enable authentication on your JRiver Server (**Tools → Options → Media Network → Authentication**) and add `JRIVER_USERNAME` / `JRIVER_PASSWORD` to `.env`.
2. Enable Rich Data sync in `.env`:
   ```env
   ENABLE_RICH_DATA_SYNC=true
   RICH_DATA_ZIP_NAME=artist_images.zip
   # Path as seen inside JRiver (e.g. /mnt/media/ArtistImages or D:\Media\ArtistImages):
   JRIVER_RICH_DATA_BASE_PATH=/mnt/media/ArtistImages
   RICH_DATA_OVERWRITE_EXISTING=false
   ```
3. Sync all already-downloaded artist folders into JRiver in one shot:
   ```bash
   docker compose run --rm jriver-artist-curator sync-rich-data --dry-run
   docker compose run --rm jriver-artist-curator sync-rich-data
   ```
4. Going forward, every scheduled `run` / `daemon` pass updates `artist_images.zip` in-place whenever new photos are added and automatically links newly imported albums/tracks.

---

## Optional Video Support (Movies, TV Shows & Music Videos)

Video curation is opt-in (`ENABLE_VIDEO_CURATION=false` by default) so existing music-only installs remain unaffected.

1. Get a free API key (v3 key or v4 Read Access Token) from [themoviedb.org/settings/api](https://www.themoviedb.org/settings/api).
2. Enable video curation in `.env`:
   ```env
   ENABLE_VIDEO_CURATION=true
   TMDB_API_KEY=your_tmdb_key_or_bearer_token
   ENABLE_MOVIES=true
   ENABLE_TV_SHOWS=true
   ENABLE_MUSIC_VIDEOS=true
   TARGET_IMAGES_PER_VIDEO=15
   ```
3. Test discovery and sources before running a batch:
   ```bash
   docker compose run --rm jriver-artist-curator test-jriver
   docker compose run --rm jriver-artist-curator test-sources --media movie --title "The Matrix" --year 1999
   docker compose run --rm jriver-artist-curator run --media movies --limit 5 --dry-run
   docker compose run --rm jriver-artist-curator run --media video
   ```
   - Movies are stored under `_movies/<Title (Year)>/movie_images.zip`, TV series under `_tv/<Series>/series_images.zip` (shared across all episodes), and Music Videos link directly to the matching music artist's `artist_images.zip`.
   - For a **video-only** setup (Movies & TV Shows without audio/music curation), set `ENABLE_MUSIC_CURATION=false` alongside `ENABLE_VIDEO_CURATION=true`.

---

## Web Review UI & Permanent Blocklist

While `daemon` mode is running (`ENABLE_WEB_UI=true`, default port `8787`), open `http://<docker-host>:8787` in your browser:
- **▶ Now Playing:** Queries JRiver MCWS (`JRIVER_PLAYBACK_URL`, falling back to `JRIVER_URL`) and jumps straight to the artist currently playing in Theater View. *(If playback runs on a separate Library Client with MCWS enabled, set `JRIVER_PLAYBACK_URL=http://<client-ip>:52199` in `.env`.)*
- **Reject & Block:** Permanently adds the image's URL and perceptual `pHash` to SQLite's `blocklist` table (never re-downloaded, even under `--force`), deletes the `.jpg`, and rebuilds `artist_images.zip` immediately in-place.
- **Blocklist tab:** View or unblock previously rejected entries.
- **⇄ Merge Rich Data:** Combine images from one or more existing artists, movies, or TV shows into an item's Rich Data zip without duplicating JPEGs on disk (great for one-off collaborations like `"Julien Baker, Torres"`, DVD extras, or concert films). Includes automatic merge suggestions for collaboration names and cross-category matches, immediate zip rebuild + MCWS sync on save, and automatic cascade updates whenever images are added or rejected in a source item.
- **⚙ Settings & Run tab:** Edit non-secret curation settings (music/video toggles, targets, quality thresholds, Ollama vision model picker, multi-line extra music/video prompt rules, free source toggles, and schedule interval) — saved as SQLite overrides on top of `.env` with one-click reset to `.env` defaults. Also lets you launch **▶ Run Curation Now**, **⇄ Sync Rich Data Now**, per-item **↻ Re-curate**, or **⟲ Reset & Re-curate** (deletes existing images for that item and searches fresh while preserving your permanent blocklist) with a live progress and log banner. *(Container paths, ports, API keys, and Web UI/OIDC auth stay in `.env`.)*

### Optional Web UI Authentication (OIDC & Local Login)

Authentication is **disabled by default** when unconfigured, so existing LAN-only installs work without any changes. When configured, all UI pages, `/api/*`, and `/media/*` routes require a valid signed `HttpOnly` session cookie (only `/favicon.*` and `/apple-touch-icon.png` remain public so browser bookmarks display the icon).

Set `WEB_UI_AUTH_MODE` to `auto` (default — enables whichever method is configured), `local`, `oidc`, `both`, or `none`:

- **Local username & password:**
  ```env
  WEB_UI_USERNAME=admin
  WEB_UI_PASSWORD=your-password-or-pbkdf2-hash
  WEB_UI_SESSION_SECRET=replace-with-a-random-32-byte-hex-string
  WEB_UI_SESSION_HOURS=168
  ```
  To avoid storing a plaintext password in `.env`, generate a `pbkdf2_sha256` hash:
  ```bash
  python3 -c 'import hashlib, secrets; salt=secrets.token_hex(16); pw="changeme"; print(f"pbkdf2_sha256$600000${salt}${hashlib.pbkdf2_hmac(\"sha256\", pw.encode(), salt.encode(), 600000).hex()}")'
  ```
- **OIDC (Authentik, Authelia, Pocket ID, Keycloak, etc. — Authorization Code + PKCE):**
  Register a redirect/callback URI of `https://<your-domain>/auth/callback` in your identity provider, then configure:
  ```env
  OIDC_ISSUER_URL=https://auth.example.com/application/o/curator/
  OIDC_CLIENT_ID=your-client-id
  OIDC_CLIENT_SECRET=your-client-secret
  OIDC_REDIRECT_URI=https://curator.example.com/auth/callback
  OIDC_SCOPES=openid profile email
  OIDC_PROVIDER_NAME=SSO
  # Optional comma-separated allowlists (leave empty to allow any authenticated user):
  OIDC_ALLOWED_EMAILS=
  OIDC_ALLOWED_GROUPS=
  ```
  If both local credentials and OIDC settings are present (with `WEB_UI_AUTH_MODE=auto` or `both`), `/login` offers both an SSO button and a local login fallback form. Behind a reverse proxy, ensure `X-Forwarded-Proto` is forwarded so cookies are marked `Secure` over HTTPS.

---

## CLI Commands Reference

| Command | Description |
| --- | --- |
| `daemon` | Run scheduled curation passes + Web Review UI continuously |
| `run [--artist "..."] [--media all\|music\|video\|movies\|tv\|music-videos] [--limit N] [--force] [--dry-run] [--missing-only]` | Run a single curation pass |
| `sync-rich-data [--artist "..."] [--media ...] [--limit N] [--overwrite] [--dry-run]` | Package folders into Rich Data zips and link in JRiver via MCWS |
| `web` | Run only the local Web Review UI server |
| `status` | Print SQLite curation & blocklist statistics (music & video) |
| `test-jriver` | Verify JRiver MCWS connectivity and artist/video discovery |
| `test-ollama` | Verify Ollama connectivity and vision model availability |
| `test-sources --artist/--title "..." [--media music\|movie\|tv] [--year YYYY] [--all]` | Inspect candidate counts and URLs returned per source (no Ollama/disk writes) |

---

## GPU & Performance Notes
- Images are resized to `≤ 1024px` solely for the Ollama vision prompt while full-resolution images (up to `MAX_OUTPUT_WIDTH=3840`) are saved to disk.
- `OLLAMA_KEEP_ALIVE=5m` keeps the vision model warm across a batch (typically a few seconds per image on an 8 GB GPU) and unloads it shortly after the run completes to free VRAM for other Ollama tasks.
- `OLLAMA_TIMEOUT_SECONDS=180` gives comfortable headroom for cold-loading the model and vision projector.

## Development & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
