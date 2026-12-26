"""Unit tests for JRiver Artist Image Curator (offline / mocked)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw

from curator.ai_curator import (
    _SYSTEM_PROMPT,
    _VIDEO_SYSTEM_PROMPT,
    CurationVerdict,
    build_system_prompt,
    parse_verdict_json,
)
from curator.config import Config
from curator.db import StateDB
from curator.image_ops import (
    build_artist_rich_data_zip,
    inspect_image,
    is_duplicate_phash,
    sanitize_folder_name,
)
from curator.jriver import (
    JRiverClient,
    discover_artists,
    join_jriver_path,
    parse_mcws_mpl_items,
    parse_mcws_values_xml,
)
from curator.jobs import JobManager
from curator.pipeline import CurationPipeline, RunStats
from curator.settings_store import (
    get_settings_payload,
    load_effective_config,
    reset_settings_overrides,
    save_settings_overrides,
)
from curator.sources import (
    ArtistIdentity,
    BandcampClient,
    ImageCandidate,
    SearXNGClient,
)
from curator.video_sources import VideoIdentity, VideoTarget
from curator.web_auth import AuthManager, sanitize_next_path, verify_password
from curator.web_ui import reject_artist_image


def _make_jpeg_bytes(width: int, height: int, pattern: int = 0) -> bytes:
    img = Image.new("RGB", (width, height), color=(20 + pattern * 30, 40, 80))
    draw = ImageDraw.Draw(img)
    # Draw distinct geometric features so different patterns have distinct perceptual hashes
    if pattern == 0:
        draw.rectangle([0, 0, width // 2, height], fill=(220, 180, 60))
        draw.ellipse([width // 3, height // 4, width * 2 // 3, height * 3 // 4], fill=(40, 120, 200))
    elif pattern == 1:
        draw.polygon([(0, height), (width // 2, 0), (width, height)], fill=(240, 80, 90))
        draw.rectangle([width // 4, height // 2, width * 3 // 4, height], fill=(30, 30, 30))
    else:
        for i in range(0, width, max(1, width // 10)):
            if (i // max(1, width // 10)) % 2 == 0:
                draw.rectangle([i, 0, i + width // 12, height], fill=(230, 230, 230))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_parse_mcws_values_xml_and_discover_folder(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <Response Status="OK">
        <Item>Pink Floyd</Item>
        <Item>Miles Davis; John Coltrane</Item>
        <Item>Various Artists</Item>
    </Response>"""
    values = parse_mcws_values_xml(xml)
    assert values == ["Pink Floyd", "Miles Davis; John Coltrane", "Various Artists"]

    music_dir = tmp_path / "music"
    (music_dir / "Radiohead").mkdir(parents=True)
    (music_dir / "Various Artists").mkdir(parents=True)
    (music_dir / ".hidden").mkdir(parents=True)

    cfg = Config(artist_source="folder", music_dir=music_dir)
    artists = discover_artists(cfg)
    assert artists == ["Radiohead"]


def test_sanitize_folder_name() -> None:
    assert sanitize_folder_name("AC/DC") == "AC_DC"
    assert sanitize_folder_name("Sun Ra: Arkestra?") == "Sun Ra_ Arkestra_"
    assert sanitize_folder_name("  The Cure... ") == "The Cure"


def test_inspect_image_and_phash_dedup() -> None:
    cfg = Config(min_width=1280, min_height=720, min_aspect_ratio=1.25, max_aspect_ratio=2.4)

    ok_bytes = _make_jpeg_bytes(1920, 1080, pattern=0)
    inspected, reason = inspect_image(ok_bytes, cfg)
    assert inspected is not None
    assert reason == ""
    assert (inspected.width, inspected.height) == (1920, 1080)

    # Low-res reject
    low_res, reason = inspect_image(_make_jpeg_bytes(800, 450, pattern=0), cfg)
    assert low_res is None
    assert "below min resolution" in reason

    # Portrait reject
    portrait, reason = inspect_image(_make_jpeg_bytes(1080, 1920, pattern=0), cfg)
    assert portrait is None
    assert "narrow/portrait" in reason

    # Corrupt bytes reject
    corrupt, reason = inspect_image(b"not-a-jpeg", cfg)
    assert corrupt is None
    assert "unreadable" in reason

    # Perceptual hash deduplication
    same_reencoded, _ = inspect_image(_make_jpeg_bytes(1280, 720, pattern=0), cfg)
    different_img, _ = inspect_image(_make_jpeg_bytes(1920, 1080, pattern=1), cfg)
    assert same_reencoded is not None and different_img is not None
    assert is_duplicate_phash(same_reencoded.phash, [inspected.phash], max_distance=8)
    assert not is_duplicate_phash(different_img.phash, [inspected.phash], max_distance=8)


def test_parse_verdict_json() -> None:
    fenced = """```json
    {
      "is_relevant": true,
      "has_watermark": false,
      "has_heavy_text": false,
      "quality_score": 8,
      "reason": "Clean live photo."
    }
    ```"""
    v = parse_verdict_json(fenced)
    assert v.is_accepted(min_score=6)
    assert v.quality_score == 8

    watermarked = parse_verdict_json(
        '{"is_relevant": true, "has_watermark": true, "has_heavy_text": false, "quality_score": 9, "reason": "Getty watermark"}'
    )
    assert not watermarked.is_accepted(min_score=6)


def test_pipeline_end_to_end_mocked(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    state_db = tmp_path / "state" / "curator.db"

    cfg = Config(
        output_dir=output_dir,
        state_db=state_db,
        target_images_per_artist=2,
        enable_ai_curation=True,
        embed_metadata_tags=False,
    )

    img_good_a = _make_jpeg_bytes(1920, 1080, pattern=0)
    img_dup_a = _make_jpeg_bytes(1280, 720, pattern=0)
    img_good_b = _make_jpeg_bytes(1920, 1080, pattern=1)
    img_bad_ai = _make_jpeg_bytes(1920, 1080, pattern=2)

    url_map = {
        "https://example.test/a.jpg": img_good_a,
        "https://example.test/a_dup.jpg": img_dup_a,
        "https://example.test/b.jpg": img_good_b,
        "https://example.test/wm.jpg": img_bad_ai,
    }
    candidates = [
        ImageCandidate(url="https://example.test/a.jpg", source="fanart.tv", priority=100),
        ImageCandidate(url="https://example.test/a_dup.jpg", source="theaudiodb", priority=90),
        ImageCandidate(url="https://example.test/wm.jpg", source="wikimedia", priority=60),
        ImageCandidate(url="https://example.test/b.jpg", source="theaudiodb", priority=88),
    ]

    pipeline = CurationPipeline(cfg)
    try:
        pipeline.aggregator.fetch_for_artist = MagicMock(
            return_value=(ArtistIdentity(name="Pink Floyd", mbid="mbid-pf"), candidates)
        )

        verdicts = iter(
            [
                CurationVerdict(True, False, False, 9, "Great live shot"),
                CurationVerdict(True, True, False, 8, "Contains watermark"),
                CurationVerdict(True, False, False, 7, "Clean portrait"),
            ]
        )
        assert pipeline.ai is not None
        pipeline.ai.evaluate = MagicMock(side_effect=lambda *_a, **_k: next(verdicts))

        with patch(
            "curator.pipeline.download_image_bytes",
            side_effect=lambda url, _sess, _cfg: url_map[url],
        ):
            # Dry-run should not write files
            dry_stats = pipeline.run(artists=["Pink Floyd"], dry_run=True)
            assert dry_stats.artists_processed == 1
            assert not (output_dir / "Pink Floyd").exists()

            # Reset iterator for real run
            verdicts = iter(
                [
                    CurationVerdict(True, False, False, 9, "Great live shot"),
                    CurationVerdict(True, True, False, 8, "Contains watermark"),
                    CurationVerdict(True, False, False, 7, "Clean portrait"),
                ]
            )
            stats = pipeline.run(artists=["Pink Floyd"], dry_run=False)

        assert stats.images_saved == 2
        assert stats.candidates_rejected_dup == 1
        assert stats.candidates_rejected_ai == 1

        saved_files = sorted((output_dir / "Pink Floyd").glob("*.jpg"))
        assert len(saved_files) == 2

        # Second run should skip because target_images_per_artist is satisfied
        stats2 = pipeline.run(artists=["Pink Floyd"], dry_run=False)
        assert stats2.artists_skipped == 1
        assert stats2.artists_processed == 0

        summary = StateDB(state_db).get_summary()
        assert summary["artists_with_images"] == 1
        assert summary["candidates_saved"] == 2
    finally:
        pipeline.close()


def test_rich_data_zip_and_mcws_sync(tmp_path: Path) -> None:
    artist_dir = tmp_path / "Alex Lahey"
    artist_dir.mkdir()
    (artist_dir / "01_wikimedia.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=0))
    (artist_dir / "02_wikimedia.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=1))

    zip_path, updated = build_artist_rich_data_zip(artist_dir, "artist_images.zip")
    assert zip_path == artist_dir / "artist_images.zip"
    assert updated is True

    # Calling again with unchanged files should be a no-op
    zip_path2, updated2 = build_artist_rich_data_zip(artist_dir, "artist_images.zip")
    assert zip_path2 == zip_path
    assert updated2 is False

    # Adding a new image triggers rebuild
    (artist_dir / "03_fanarttv.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=2))
    _, updated3 = build_artist_rich_data_zip(artist_dir, "artist_images.zip")
    assert updated3 is True

    mpl = """<?xml version="1.0" encoding="UTF-8"?>
    <MPL Version="2.0">
        <Item>
            <Field Name="Key">5512388</Field>
            <Field Name="Name">Good Time</Field>
            <Field Name="Rich Data">7646852</Field>
        </Item>
        <Item>
            <Field Name="Key">5512389</Field>
            <Field Name="Name">Congratulations</Field>
        </Item>
        <Item>
            <Field Name="Key">5512390</Field>
            <Field Name="Name">Booklet Track</Field>
            <Field Name="Rich Data">9999999</Field>
        </Item>
    </MPL>"""
    items = parse_mcws_mpl_items(mpl)
    assert len(items) == 3

    client = JRiverClient(Config())
    client.ensure_rich_data_zip_imported = MagicMock(return_value="7646852")
    client.find_artist_audio_tracks = MagicMock(return_value=items)
    client.set_file_info = MagicMock()

    res = client.sync_artist_rich_data(
        "Alex Lahey",
        "/mnt/media/ArtistImages/Alex Lahey/artist_images.zip",
        overwrite_existing=False,
        dry_run=False,
    )
    assert res.tracks_total == 3
    assert res.tracks_already_linked == 1
    assert res.tracks_skipped_existing == 1
    assert res.tracks_updated == 1
    client.set_file_info.assert_called_once_with("5512389", "Rich Data", "7646852")

    assert (
        join_jriver_path("/mnt/media/ArtistImages/", "Alex Lahey", "artist_images.zip")
        == "/mnt/media/ArtistImages/Alex Lahey/artist_images.zip"
    )
    assert (
        join_jriver_path(r"D:\Media\ArtistImages\\", "Alex Lahey", "artist_images.zip")
        == r"D:\Media\ArtistImages\Alex Lahey\artist_images.zip"
    )


def test_fallback_square_and_missing_only(tmp_path: Path) -> None:
    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_ai_curation=False,
        embed_metadata_tags=False,
        fallback_min_images=2,
        fallback_min_width=800,
        fallback_min_height=500,
        fallback_min_aspect_ratio=0.95,
    )

    square_bytes = _make_jpeg_bytes(1000, 1000, pattern=0)
    # Strict mode rejects 1000x1000 square; relaxed fallback mode accepts it
    strict_img, _ = inspect_image(square_bytes, cfg, relaxed=False)
    relaxed_img, reason = inspect_image(square_bytes, cfg, relaxed=True)
    assert strict_img is None
    assert relaxed_img is not None and reason == ""

    # Pre-populate one artist so --missing-only skips it
    existing_dir = cfg.output_dir / "Existing Band"
    existing_dir.mkdir(parents=True)
    (existing_dir / "01_fanarttv.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=1))

    pipeline = CurationPipeline(cfg)
    try:
        pipeline.aggregator.fetch_for_artist = MagicMock(
            return_value=(
                ArtistIdentity(name="#1 Dads", mbid="mbid-1dads"),
                [
                    ImageCandidate(
                        url="https://example.test/deezer.jpg",
                        source="deezer",
                        priority=40,
                        width_hint=1000,
                        height_hint=1000,
                        is_fallback=True,
                    )
                ],
            )
        )
        with patch("curator.pipeline.download_image_bytes", return_value=square_bytes):
            stats = pipeline.run(
                artists=["Existing Band", "#1 Dads"],
                missing_only=True,
                force=True,
                dry_run=False,
            )
        assert stats.artists_skipped == 1
        assert stats.artists_processed == 1
        assert stats.images_saved == 1
        assert len(list((cfg.output_dir / "#1 Dads").glob("*.jpg"))) == 1
    finally:
        pipeline.close()


def test_bandcamp_extract_and_searxng_filtering() -> None:
    sample_html = """
    <div id="customHeader"><img src="https://f4.bcbits.com/img/0012345_100.png" /></div>
    <div class="artists-bio-pic">
      <a class="popupImage" href="https://f4.bcbits.com/img/0099999_10.jpg">
        <img class="band-photo" src="https://f4.bcbits.com/img/0099999_2.jpg" />
      </a>
    </div>
    """
    bc_cands = BandcampClient.extract_from_html(sample_html)
    assert len(bc_cands) == 2
    assert bc_cands[0].url == "https://f4.bcbits.com/img/0012345_100.png"
    assert bc_cands[0].is_fallback is False
    assert bc_cands[1].url == "https://f4.bcbits.com/img/0099999_10.jpg"
    assert bc_cands[1].is_fallback is True

    sx = SearXNGClient(Config(searxng_url="http://searxng:8080"), MagicMock())
    sx_cands = sx.parse_results(
        [
            {"img_src": "https://media.gettyimages.com/photos/band.jpg", "resolution": "1920x1080"},
            {"img_src": "https://preview.redd.it/thumb.png?width=140&height=79"},
            {"img_src": "https://cdn.example.com/tiny.jpg", "resolution": "300x200"},
            {"img_src": "https://cdn.example.com/live-hd.jpg", "resolution": "1920 x 1080"},
            {"img_src": "https://cdn.example.com/press-sq.jpg", "resolution": "1000x1000"},
        ]
    )
    assert len(sx_cands) == 2
    assert sx_cands[0].url == "https://cdn.example.com/live-hd.jpg"
    assert sx_cands[0].is_fallback is False
    assert sx_cands[1].url == "https://cdn.example.com/press-sq.jpg"
    assert sx_cands[1].is_fallback is True


def test_reject_image_blocklist_survives_force(tmp_path: Path) -> None:
    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_ai_curation=False,
        embed_metadata_tags=False,
        enable_rich_data_sync=False,
        target_images_per_artist=5,
    )
    img_bad = _make_jpeg_bytes(1920, 1080, pattern=0)
    img_good = _make_jpeg_bytes(1920, 1080, pattern=1)

    pipeline = CurationPipeline(cfg)
    try:
        pipeline.aggregator.fetch_for_artist = MagicMock(
            return_value=(
                ArtistIdentity(name="Test Band", mbid="mbid-tb"),
                [
                    ImageCandidate(url="https://example.test/bad.jpg", source="searxng", priority=55),
                    ImageCandidate(url="https://example.test/good.jpg", source="fanart.tv", priority=100),
                ],
            )
        )
        url_map = {
            "https://example.test/bad.jpg": img_bad,
            "https://example.test/good.jpg": img_good,
        }
        with patch("curator.pipeline.download_image_bytes", side_effect=lambda u, _s, _c: url_map[u]):
            stats1 = pipeline.run(artists=["Test Band"], dry_run=False)
        assert stats1.images_saved == 2

        artist_dir = cfg.output_dir / "Test Band"
        build_artist_rich_data_zip(artist_dir, cfg.rich_data_zip_name)
        bad_file = next(p.name for p in artist_dir.glob("*searxng.jpg"))

        res = reject_artist_image(cfg, "Test Band", bad_file)
        assert res["ok"] is True
        assert res["remaining"] == 1
        assert res["zip_updated"] is True
        assert not (artist_dir / bad_file).exists()

        # Re-running with --force MUST NOT re-download the blocked URL or a re-hosted duplicate pHash
        pipeline.aggregator.fetch_for_artist = MagicMock(
            return_value=(
                ArtistIdentity(name="Test Band", mbid="mbid-tb"),
                [
                    ImageCandidate(url="https://example.test/bad.jpg", source="searxng", priority=55),
                    ImageCandidate(url="https://other-host.test/bad-copy.jpg", source="searxng", priority=55),
                ],
            )
        )
        with patch("curator.pipeline.download_image_bytes", return_value=img_bad):
            stats2 = pipeline.run(artists=["Test Band"], force=True, dry_run=False)
        assert stats2.images_saved == 0
        assert len(list(artist_dir.glob("*.jpg"))) == 1
    finally:
        pipeline.close()


def test_video_curation_and_reject_blocklist(tmp_path: Path) -> None:
    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_ai_curation=False,
        embed_metadata_tags=False,
        enable_rich_data_sync=False,
        enable_video_curation=True,
        target_images_per_video=3,
    )
    backdrop_a = _make_jpeg_bytes(1920, 1080, pattern=0)
    backdrop_b = _make_jpeg_bytes(1920, 1080, pattern=1)
    movie = VideoTarget(media_kind="movie", title="The Matrix", year="1999", tracks=[{"Key": "101"}])

    pipeline = CurationPipeline(cfg)
    try:
        pipeline.jriver.discover_movies = MagicMock(return_value=[movie])
        pipeline.video_aggregator.fetch_for_video = MagicMock(
            return_value=(
                VideoIdentity(media_kind="movie", title="The Matrix", year="1999", tmdb_id="603"),
                [
                    ImageCandidate(url="https://tmdb.test/a.jpg", source="tmdb", priority=100),
                    ImageCandidate(url="https://fanart.test/b.jpg", source="fanart.tv", priority=95),
                ],
            )
        )
        url_map = {
            "https://tmdb.test/a.jpg": backdrop_a,
            "https://fanart.test/b.jpg": backdrop_b,
        }
        with patch("curator.pipeline.download_image_bytes", side_effect=lambda u, _s, _c: url_map[u]):
            stats = pipeline.run(media="movies", dry_run=False)
        assert stats.images_saved == 2

        movie_dir = cfg.output_dir / "_movies" / "The Matrix (1999)"
        saved = sorted(movie_dir.glob("*.jpg"))
        assert len(saved) == 2

        build_artist_rich_data_zip(movie_dir, cfg.movie_zip_name)
        res = reject_artist_image(cfg, "The Matrix (1999)", saved[0].name, media_kind="movie")
        assert res["ok"] is True
        assert res["remaining"] == 1
        assert res["zip_updated"] is True
    finally:
        pipeline.close()


def test_web_auth_password_and_next_path() -> None:
    import hashlib

    assert verify_password("secret", "secret") is True
    assert verify_password("wrong", "secret") is False
    assert verify_password("secret", "") is False

    salt = "testsalt123"
    digest = hashlib.pbkdf2_hmac("sha256", b"s3cr3t!", salt.encode("utf-8"), 10000).hex()
    hashed = f"pbkdf2_sha256$10000${salt}${digest}"
    assert verify_password("s3cr3t!", hashed) is True
    assert verify_password("nope", hashed) is False
    assert verify_password("s3cr3t!", "pbkdf2_sha256$bad$salt$hex") is False

    assert sanitize_next_path("/") == "/"
    assert sanitize_next_path("/artists?tab=movies") == "/artists?tab=movies"
    assert sanitize_next_path("//evil.example/phish") == "/"
    assert sanitize_next_path("https://evil.example/") == "/"
    assert sanitize_next_path("/\\evil.example") == "/"
    assert sanitize_next_path(None) == "/"


def test_web_auth_manager_modes_sessions_and_oidc_allowlists() -> None:
    # Disabled by default when unconfigured
    mgr_off = AuthManager(Config())
    assert mgr_off.enabled is False
    assert mgr_off.describe_mode() == "disabled"

    # Explicit none disables auth even if credentials exist
    mgr_none = AuthManager(
        Config(
            web_ui_auth_mode="none",
            web_ui_username="admin",
            web_ui_password="pw",
            oidc_issuer_url="https://idp.example.com",
            oidc_client_id="cid",
        )
    )
    assert mgr_none.enabled is False

    # Both local + OIDC enabled via auto
    mgr = AuthManager(
        Config(
            web_ui_auth_mode="auto",
            web_ui_username="admin",
            web_ui_password="pw",
            web_ui_session_secret="unit-test-secret",
            oidc_issuer_url="https://idp.example.com",
            oidc_client_id="cid",
            oidc_provider_name="Authentik",
            oidc_allowed_emails=["alice@example.com"],
            oidc_allowed_groups=["media-admins"],
        )
    )
    assert mgr.enabled is True
    assert mgr.describe_mode() == "local+oidc"

    # Local authentication + signed session cookie roundtrip
    assert mgr.authenticate_local("admin", "wrong") is None
    sess = mgr.authenticate_local("admin", "pw")
    assert sess is not None and sess.user == "admin" and sess.method == "local"

    token = mgr.create_session_token(sess.user, sess.method)
    verified = mgr.verify_session_token(token)
    assert verified is not None and verified.user == "admin" and verified.method == "local"
    assert mgr.verify_session_token(token + "tamper") is None

    cookie_sess = mgr.get_session_from_cookie_header(f"other=1; curator_session={token}")
    assert cookie_sess is not None and cookie_sess.user == "admin"

    # OIDC allowlist checks
    mgr._check_oidc_authorization({"email": "Alice@Example.com", "groups": ["users", "media-admins"]})
    try:
        mgr._check_oidc_authorization({"email": "bob@example.com", "groups": ["media-admins"]})
        assert False, "Expected PermissionError for disallowed email"
    except PermissionError:
        pass
    try:
        mgr._check_oidc_authorization({"email": "alice@example.com", "groups": ["guests"]})
        assert False, "Expected PermissionError for disallowed group"
    except PermissionError:
        pass

    # Login page renders both OIDC button and local form
    page = mgr.render_login_page(next_path="/")
    assert "Sign in with Authentik" in page
    assert 'action="/login"' in page
    assert 'class="divider"' in page


def test_build_system_prompt_extra_rules() -> None:
    assert build_system_prompt(_SYSTEM_PROMPT, "") == _SYSTEM_PROMPT
    assert build_system_prompt(_SYSTEM_PROMPT, "   ") == _SYSTEM_PROMPT

    music_prompt = build_system_prompt(_SYSTEM_PROMPT, "Reject black-and-white photos.")
    assert "Reject black-and-white photos." in music_prompt
    assert music_prompt.index("Reject black-and-white photos.") < music_prompt.index(
        "Respond ONLY with valid JSON matching this exact schema:"
    )

    video_prompt = build_system_prompt(_VIDEO_SYSTEM_PROMPT, "No title logos.")
    assert "No title logos." in video_prompt
    assert video_prompt.index("No title logos.") < video_prompt.index(
        "Respond ONLY with valid JSON matching this exact schema:"
    )


def test_video_only_mode_disables_music(tmp_path: Path) -> None:
    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_music_curation=False,
        enable_video_curation=True,
        enable_movies=True,
        enable_tv_shows=False,
        enable_music_videos=False,
        enable_ai_curation=False,
        embed_metadata_tags=False,
        enable_rich_data_sync=False,
    )
    movie = VideoTarget(media_kind="movie", title="Blade Runner", year="1982", tracks=[{"Key": "201"}])
    pipeline = CurationPipeline(cfg)
    try:
        pipeline.jriver.discover_movies = MagicMock(return_value=[movie])
        pipeline.video_aggregator.fetch_for_video = MagicMock(
            return_value=(
                VideoIdentity(media_kind="movie", title="Blade Runner", year="1982", tmdb_id="78"),
                [ImageCandidate(url="https://tmdb.test/br.jpg", source="tmdb", priority=100)],
            )
        )
        with (
            patch("curator.pipeline.discover_artists") as mock_discover_music,
            patch(
                "curator.pipeline.download_image_bytes",
                return_value=_make_jpeg_bytes(1920, 1080, pattern=0),
            ),
        ):
            stats = pipeline.run(media="all", dry_run=False)
            mock_discover_music.assert_not_called()

        assert stats.images_saved == 1
        assert (cfg.output_dir / "_movies" / "Blade Runner (1982)").exists()
    finally:
        pipeline.close()


def test_settings_store_overlay_validation_and_reset(tmp_path: Path) -> None:
    base = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_music_curation=True,
        min_ai_quality_score=6,
        ollama_music_prompt_extra="",
        fanart_api_key="secret-key-must-stay-env",
    )

    # Initial payload has 0 overrides and does not expose secrets
    initial = get_settings_payload(base)
    assert initial["override_count"] == 0
    assert initial["env_status"]["fanart_configured"] is True
    assert all(f["key"] != "fanart_api_key" for f in initial["fields"])

    # Save overrides (unknown/secret keys must be ignored)
    saved = save_settings_overrides(
        base,
        {
            "enable_music_curation": False,
            "min_ai_quality_score": 8,
            "ollama_music_prompt_extra": "Prefer live concert photos.",
            "ignore_artists": "Various Artists, Soundtrack",
            "fanart_api_key": "attempted-overwrite",
        },
    )
    assert saved["override_count"] == 4

    eff = load_effective_config(base)
    assert eff.enable_music_curation is False
    assert eff.min_ai_quality_score == 8
    assert eff.ollama_music_prompt_extra == "Prefer live concert photos."
    assert eff.ignore_artists == ["Various Artists", "Soundtrack"]
    assert eff.fanart_api_key == "secret-key-must-stay-env"

    # Setting a value back to the .env default removes its SQLite override
    reverted = save_settings_overrides(base, {"min_ai_quality_score": 6})
    assert reverted["override_count"] == 3

    # Out-of-range value raises ValueError
    try:
        save_settings_overrides(base, {"min_ai_quality_score": 99})
        assert False, "Expected ValueError for min_ai_quality_score > 10"
    except ValueError:
        pass

    # Reset clears all overrides
    cleared = reset_settings_overrides(base)
    assert cleared["override_count"] == 0
    assert load_effective_config(base).enable_music_curation is True


def test_job_manager_single_active_job_and_logs(tmp_path: Path) -> None:
    import logging
    import threading

    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
    )
    jm = JobManager(cfg)
    gate = threading.Event()
    entered = threading.Event()

    def _slow_job(_effective: Config) -> RunStats:
        entered.set()
        logging.getLogger("curator.test").info("Job running test line")
        gate.wait(timeout=5)
        return RunStats(artists_seen=1, artists_processed=1, images_saved=3)

    started, snap = jm.start_background("run", "Test run", _slow_job)
    assert started is True
    assert snap["running"] is True
    assert entered.wait(timeout=2)

    # Second concurrent job is rejected cleanly
    started2, snap2 = jm.start_background("run", "Duplicate", _slow_job)
    assert started2 is False
    assert snap2["running"] is True

    gate.set()
    # Wait briefly for thread completion
    for _ in range(50):
        if not jm.is_running():
            break
        threading.Event().wait(0.05)

    final = jm.status()
    assert final["running"] is False
    assert final["error"] is None
    assert final["result"]["images_saved"] == 3
    assert any("Job running test line" in line for line in final["logs"])


def test_reset_item_clears_images_and_preserves_blocklist(tmp_path: Path) -> None:
    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_ai_curation=False,
        embed_metadata_tags=False,
        enable_rich_data_sync=False,
    )
    artist_dir = cfg.output_dir / "Reset Band"
    artist_dir.mkdir(parents=True)
    (artist_dir / "01_fanarttv.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=0))
    (artist_dir / "02_wikimedia.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=1))
    build_artist_rich_data_zip(artist_dir, cfg.rich_data_zip_name)

    pipeline = CurationPipeline(cfg)
    try:
        pipeline.db.upsert_artist("Reset Band", "Reset Band", saved_count=2, mark_checked=True)
        pipeline.db.record_candidate(
            url="https://example.test/old.jpg",
            artist_name="Reset Band",
            source="fanart.tv",
            status="saved",
            local_path=str(artist_dir / "01_fanarttv.jpg"),
        )
        pipeline.db.add_to_blocklist(
            "Reset Band", url="https://example.test/blocked.jpg", phash="abcd1234"
        )

        deleted = pipeline.reset_item("Reset Band", media_kind="music")
        assert deleted == 2
        assert list(artist_dir.glob("*.jpg")) == []
        assert pipeline.db.has_seen_url("https://example.test/old.jpg") is False
        rec = pipeline.db.get_artist("Reset Band")
        assert rec is not None and rec.saved_count == 0 and rec.last_checked is None
        # Permanent blocklist MUST remain intact
        assert pipeline.db.is_url_blocked("https://example.test/blocked.jpg") is True
    finally:
        pipeline.close()


def test_web_ui_media_url_escapes_hash_and_special_chars(tmp_path: Path) -> None:
    from urllib.parse import unquote
    from curator.web_ui import _list_artist_images

    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
    )
    artist_dir = cfg.output_dir / "#1 Dads"
    artist_dir.mkdir(parents=True)
    (artist_dir / "01_deezer.jpg").write_bytes(_make_jpeg_bytes(1000, 1000, pattern=0))

    listing = _list_artist_images(cfg, "#1 Dads", media_kind="music")
    assert listing["count"] == 1
    url = listing["images"][0]["url"]
    assert url == "/media/%231%20Dads/01_deezer.jpg"
    assert "#" not in url
    assert unquote(url[len("/media/"):]) == "#1 Dads/01_deezer.jpg"


def test_rich_data_merges_combined_zip_cascade_and_suggestions(tmp_path: Path) -> None:
    import zipfile
    from curator.merges import build_item_rich_data_zip, suggest_merges_for_item

    cfg = Config(
        output_dir=tmp_path / "output",
        state_db=tmp_path / "state" / "curator.db",
        enable_ai_curation=False,
        embed_metadata_tags=False,
        enable_rich_data_sync=False,
    )
    jb_dir = cfg.output_dir / "Julien Baker"
    tr_dir = cfg.output_dir / "Torres"
    jb_dir.mkdir(parents=True)
    tr_dir.mkdir(parents=True)
    (jb_dir / "01_fanarttv.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=0))
    (jb_dir / "02_wikimedia.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=1))
    (tr_dir / "01_fanarttv.jpg").write_bytes(_make_jpeg_bytes(1920, 1080, pattern=2))

    db = StateDB(cfg.state_db)
    try:
        saved = db.set_merge_sources(
            "music",
            "Julien Baker, Torres",
            [("music", "Julien Baker"), ("music", "Torres"), ("music", "Julien Baker, Torres")],
        )
        assert len(saved) == 2

        zip_path, updated, total = build_item_rich_data_zip(
            cfg, db, "Julien Baker, Torres", "music"
        )
        assert zip_path is not None and updated is True and total == 3
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = sorted(zf.namelist())
        assert len(names) == 3

        # Re-building unchanged zip is a no-op
        _, updated2, total2 = build_item_rich_data_zip(cfg, db, "Julien Baker, Torres", "music")
        assert updated2 is False and total2 == 3
    finally:
        db.close()

    # Rejecting an image on Julien Baker cascades to rebuild Julien Baker, Torres's zip
    res = reject_artist_image(cfg, "Julien Baker", "02_wikimedia.jpg", media_kind="music")
    assert res["ok"] is True
    assert res["dependents_rebuilt"] == 1
    with zipfile.ZipFile(cfg.output_dir / "Julien Baker, Torres" / cfg.rich_data_zip_name, "r") as zf:
        assert len(zf.namelist()) == 2

    # Collaboration & cross-category auto-suggestions
    catalog = [
        {"media_kind": "music", "name": "Julien Baker", "count": 10},
        {"media_kind": "music", "name": "Torres", "count": 8},
        {"media_kind": "music", "name": "Julien Baker, Torres", "count": 0},
        {"media_kind": "music", "name": "Black Rebel Motorcycle Club", "count": 12},
        {"media_kind": "movie", "name": "A Hard Day's Night (1964)", "count": 6},
        {"media_kind": "movie", "name": "A Hard Day's Night (DVD Extra)", "count": 0},
        {"media_kind": "movie", "name": "Black Rebel Motorcycle Club - Live", "count": 0},
    ]
    collab_sugg = suggest_merges_for_item("Julien Baker, Torres", "music", catalog)
    assert [s["name"] for s in collab_sugg] == ["Julien Baker", "Torres"]

    dvd_sugg = suggest_merges_for_item("A Hard Day's Night (DVD Extra)", "movie", catalog)
    assert [s["name"] for s in dvd_sugg] == ["A Hard Day's Night (1964)"]

    live_sugg = suggest_merges_for_item("Black Rebel Motorcycle Club - Live", "movie", catalog)
    assert [(s["media_kind"], s["name"]) for s in live_sugg] == [
        ("music", "Black Rebel Motorcycle Club")
    ]

