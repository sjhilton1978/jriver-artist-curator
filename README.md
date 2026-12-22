# JRiver Artist Image Curator

A locally hosted Docker service that builds and maintains a high-resolution, AI-curated artist slideshow library for **JRiver Media Center** (including native **JRiver Media Center 36 Theater View Rich Data** support across Library Server clients) without relying on Last.fm.

## Features

- **Automatic Artist Discovery:** Queries your JRiver Server directly via MCWS (`MCWS/v1/Library/Values` on `Album Artist` for audio files) and/or scans a local music directory.
- **Multi-Source Image Aggregation (Zero Last.fm):**
  - **Identity-anchored (MusicBrainz MBID):** Fanart.tv, TheAudioDB, Wikimedia Commons & Wikipedia, Discogs, Bandcamp (via MusicBrainz URL relations), Genius, and Deezer.
  - **Sparse-artist keyword fallbacks:** Openverse (Creative Commons / Flickr concert photography) and an optional self-hosted **SearXNG** instance — automatically triggered only when structured music databases return fewer than `KEYWORD_FALLBACK_THRESHOLD` candidates.
- **Technical Filtering & Two-Tier Fallback:**
  - Enforces landscape aspect ratio and HD+ resolution (`1280×720+`, capped at 4K) with perceptual-hash (`pHash`) deduplication against both new candidates and existing files on disk.
  - Automatically relaxes thresholds (`800×500+`, aspect `≥ 0.95`) for sparse/obscure artists with fewer than `FALLBACK_MIN_IMAGES` (default `3`) strict widescreen hits, allowing clean `1000×1000` studio portraits from Deezer/Genius/Discogs without diluting major artists.
- **Local AI Vision Curation (Ollama):** Vets candidates with a local vision model (e.g. `gemma4:E4B`, `gemma3:4b`, or `qwen2.5vl:7b`) to reject stock watermarks, tour-date flyers, screenshots, and poor crops while keeping clean promotional portraits, studio shots, live concert photos, and tasteful fanart backdrops.
- **Native JRiver MC 36 Rich Data Sync:** Automatically packages each artist's curated JPEGs into an uncompressed (`ZIP_STORED`) `artist_images.zip`, imports it into JRiver via MCWS (`Library/Import`), and links its integer `Key` to the artist's tracks (`File/SetInfo` on `Rich Data`) without overwriting existing Rich Data (such as album booklets).
- **Embedded Metadata Tags:** Writes `EXIF:Artist`, `IPTC:By-line`/`Keywords`, and `XMP-dc:Creator` into every saved JPEG via ExifTool.
- **Built-In Web Review UI & Permanent Blocklist:** Browse curated images from your phone or desktop (`http://<host>:8787`), jump straight to **▶ Now Playing** in JRiver Theater View, and click **Reject & Block** to permanently blocklist both URL and `pHash` (immune even to `--force`), delete the file, and immediately rebuild `artist_images.zip`.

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
   # Path as seen inside your JRiver Server container/host:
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

## Web Review UI & Permanent Blocklist

While `daemon` mode is running (`ENABLE_WEB_UI=true`, default port `8787`), open `http://<docker-host>:8787` in your browser:
- **▶ Now Playing:** Queries JRiver MCWS (`JRIVER_PLAYBACK_URL`, falling back to `JRIVER_URL`) and jumps straight to the artist currently playing in Theater View. *(If playback runs on a separate Library Client with MCWS enabled, set `JRIVER_PLAYBACK_URL=http://<client-ip>:52199` in `.env`.)*
- **Reject & Block:** Permanently adds the image's URL and perceptual `pHash` to SQLite's `blocklist` table (never re-downloaded, even under `--force`), deletes the `.jpg`, and rebuilds `artist_images.zip` immediately in-place.
- **Blocklist tab:** View or unblock previously rejected entries.

---

## CLI Commands Reference

| Command | Description |
| --- | --- |
| `daemon` | Run scheduled curation passes + Web Review UI continuously |
| `run [--artist "..."] [--limit N] [--force] [--dry-run] [--missing-only]` | Run a single curation pass |
| `sync-rich-data [--artist "..."] [--limit N] [--overwrite] [--dry-run]` | Package per-artist folders into `artist_images.zip` and link in JRiver via MCWS |
| `web` | Run only the local Web Review UI server |
| `status` | Print SQLite curation & blocklist statistics |
| `test-jriver` | Verify JRiver MCWS connectivity and artist discovery |
| `test-ollama` | Verify Ollama connectivity and vision model availability |
| `test-sources --artist "..." [--all]` | Inspect candidate counts and URLs returned per source (no Ollama/disk writes) |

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
