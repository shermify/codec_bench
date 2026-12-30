"""Curated Open-Vocabulary Musical Tag Taxonomy for Zero-Shot Contrastive Tagging (MuQ-MuLan)
and Deterministic Physical DSP Production Tagging.

Zero prose-LLM captioning! Every tag is a clean, auditable canonical token grouped into 5 axes:
  1. genre_style       (broad + sub-genre acoustics)
  2. vocal_delivery    (gated OFF physically when HDEMUCS vocal_rms_ratio indicates instrumental!)
  3. instruments       (gated by physical HDEMUCS drums/bass presence where applicable)
  4. production_timbre (recording era, acoustic space, mix coloration, sonic texture)
  5. mood_energy       (emotional valence, energy, groove/atmosphere)

Because we also persist each track's 512-D normalized MuQ-MuLan embedding (1 KB/track in fp16),
you can expand or replace this taxonomy later and re-tag 20,000 tracks in <20 ms!
"""

from __future__ import annotations

from typing import Any


# Canonical tag -> prompt phrase for MuQ-MuLan text tower (short, clean musical phrases)
MULAN_TAXONOMY: dict[str, dict[str, str]] = {
    "genre_style": {
        "heavy_metal": "heavy metal music",
        "thrash_metal": "thrash metal with fast palm-muted guitar riffs",
        "metalcore": "modern metalcore with heavy breakdowns and soaring chorus",
        "groove_metal": "heavy groove metal with chugging syncopated riffs",
        "melodic_death_metal": "melodic death metal with harmonized twin guitars",
        "power_metal": "symphonic power metal with soaring epic vocals and fast double bass",
        "gothic_rock": "dark theatrical gothic hard rock",
        "hard_rock": "classic hard rock with crunchy guitars",
        "alternative_rock": "alternative rock and post-grunge",
        "indie_rock": "indie rock with jangly electric guitars",
        "punk_rock": "fast energetic punk rock",
        "pop_rock": "catchy melodic pop rock",
        "synth_pop": "1980s synth-pop and new wave with electronic synthesizers",
        "dance_pop": "upbeat commercial dance pop",
        "rnb_soul": "smooth R&B and soul music",
        "hip_hop_rap": "hip hop and rap music with rhythmic vocal flow",
        "electronic_edm": "electronic dance music with synth drops and club beat",
        "house_techno": "four-on-the-floor house or techno club track",
        "ambient_cinematic": "atmospheric ambient or cinematic film score",
        "classical_baroque": "classical orchestral or baroque chamber music",
        "jazz_blues": "jazz or blues with expressive swing and improvisation",
        "folk_acoustic": "acoustic folk singer-songwriter music",
        "country_americana": "country and americana with twangy guitars",
        "reggae_dub": "reggae or dub with offbeat skank rhythm",
        "latin_pop": "latin pop or reggaeton with syncopated percussion",
    },
    "vocal_delivery": {
        "male_clean_vocals": "clean male lead singing vocals",
        "female_clean_vocals": "clean female lead singing vocals",
        "harsh_screamed_vocals": "harsh screamed or growled extreme metal vocals",
        "mixed_clean_harsh_vocals": "alternating screamed metal verses and clean melodic chorus vocals",
        "raspy_gritty_vocals": "raspy gritty rock singing voice",
        "anthemic_choir_harmonies": "anthemic multi-part vocal harmonies or backing choir",
        "falsetto_soaring_vocals": "high soaring falsetto or operatic vocals",
        "rap_spoken_vocals": "rhythmic rap or spoken word vocals",
        "intimate_breathy_vocals": "soft intimate breathy close-mic singing",
        "duet_vocals": "male and female vocal duet singing together",
    },
    "instruments": {
        "distorted_electric_guitar": "heavily distorted electric guitar riffs",
        "clean_electric_guitar": "clean electric guitar arpeggios and chords",
        "acoustic_guitar": "acoustic steel-string or nylon guitar",
        "heavy_bass_guitar": "prominent driving electric bass guitar",
        "double_bass_drums": "fast double bass metal drumming and crashing cymbals",
        "acoustic_rock_drums": "punchy live acoustic rock drum kit",
        "electronic_808_drums": "electronic drum machine and deep 808 sub bass",
        "analog_synthesizer": "vintage analog synthesizers and lush synth pads",
        "lead_synth": "bright melodic lead synthesizer riff",
        "piano_grand": "acoustic grand piano or upright piano",
        "electric_piano_organ": "warm electric piano rhodes or hammond organ",
        "violin_strings": "classical violin and lush orchestral string section",
        "cello_low_strings": "deep expressive cello and low orchestral strings",
        "brass_horns_sax": "brass section trumpet horns or saxophone",
        "woodwinds_flute": "flute clarinet or orchestral woodwinds",
    },
    "production_timbre": {
        "modern_glossy_studio": "modern polished high-impact commercial studio production",
        "vintage_80s_production": "vintage 1980s gated reverb synth and pop rock production",
        "analog_vintage_rock": "warm analog vintage 1970s or classic rock studio sound",
        "raw_gritty_garage": "raw gritty overdriven garage or underground production",
        "tight_dry_punchy": "tight dry punchy close-mic studio mix",
        "lush_reverb_atmospheric": "lush spacious reverb-drenched atmospheric soundstage",
        "concert_hall_classical": "natural spacious concert hall acoustic classical recording",
        "intimate_acoustic_room": "intimate natural acoustic room recording",
        "wall_of_sound_dense": "dense layered wall of sound high-energy arrangement",
        "sparse_minimal_arrangement": "sparse minimal open arrangement with lots of space",
    },
    "mood_energy": {
        "aggressive_intense": "aggressive fierce intense high-energy music",
        "dark_brooding": "dark sinister brooding moody atmosphere",
        "epic_heroic": "epic triumphant heroic dramatic cinematic feel",
        "anthemic_uplifting": "uplifting anthemic catchy soaring chorus energy",
        "melancholic_emotional": "melancholic sad bittersweet emotional mood",
        "nostalgic_warm": "nostalgic warm sentimental throwback vibe",
        "groovy_danceable": "groovy rhythmic funky danceable beat",
        "energetic_driving": "fast driving energetic high-momentum pace",
        "calm_peaceful": "calm serene peaceful relaxed atmosphere",
        "playful_upbeat": "bright cheerful playful upbeat fun energy",
    },
}


# Per-category selection rules: (top_k, min_cosine_threshold)
CATEGORY_RULES: dict[str, tuple[int, float]] = {
    "genre_style": (3, 0.14),
    "vocal_delivery": (2, 0.14),
    "instruments": (4, 0.14),
    "production_timbre": (2, 0.12),
    "mood_energy": (3, 0.13),
}


def flat_taxonomy() -> tuple[list[tuple[str, str]], list[str]]:
    pairs: list[tuple[str, str]] = []
    prompts: list[str] = []
    for cat, mapping in MULAN_TAXONOMY.items():
        for tag_id, prompt in mapping.items():
            pairs.append((cat, tag_id))
            prompts.append(prompt)
    return pairs, prompts


def select_mulan_tags(
    sims: list[float] | Any,
    pairs: list[tuple[str, str]],
    *,
    is_instrumental: bool,
    drums_rms_ratio: float,
) -> dict[str, list[dict[str, Any]]]:
    """Convert raw MuQ-MuLan cosine similarities into clean, physically-gated structured tags."""
    by_cat: dict[str, list[tuple[str, float]]] = {}
    for (cat, tag_id), score in zip(pairs, sims):
        by_cat.setdefault(cat, []).append((tag_id, float(score)))

    out: dict[str, list[dict[str, Any]]] = {}
    for cat, items in by_cat.items():
        if cat == "vocal_delivery" and is_instrumental:
            out[cat] = [{"tag": "instrumental", "score": 1.0}]
            continue
        top_k, thresh = CATEGORY_RULES[cat]
        # Physically suppress drum tags if HDEMUCS drums stem is near-silent (e.g. solo piano / strings)
        if cat == "instruments" and drums_rms_ratio < 0.04:
            items = [(t, s) for (t, s) in items if "drum" not in t]
        items.sort(key=lambda x: -x[1])
        picked = [{"tag": t, "score": round(s, 3)} for (t, s) in items[:top_k] if s >= thresh]
        if not picked and items:
            # Keep top-1 only if reasonably above noise floor (> 0.08)
            if items[0][1] >= 0.08:
                picked = [{"tag": items[0][0], "score": round(items[0][1], 3)}]
        out[cat] = picked
    return out


def derive_dsp_production_tags(dsp: dict[str, Any], gpu: dict[str, Any]) -> list[str]:
    """100% deterministic physical production/acoustics/arrangement tags from DSP + HDEMUCS + beat_this."""
    tags: list[str] = []

    # Dynamics & loudness
    lufs = float(dsp.get("lufs_i", -14.0) or -14.0)
    crest = float(dsp.get("crest_db", 12.0) or 12.0)
    if crest >= 16.0 or lufs <= -16.0:
        tags.append("high_dynamic_range")
    elif lufs >= -9.0 and crest <= 10.5:
        tags.append("loud_slammed_master")
    else:
        tags.append("balanced_studio_dynamics")

    # Stereo & spatial room continuity
    sm_db = float(dsp.get("side_mid_db", -12.0) or -12.0)
    val_wid = float(dsp.get("val_wid", 0.0) or 0.0)
    sm_tail = float(dsp.get("sm_tail", -5.0) or -5.0)
    if sm_db >= -8.0:
        tags.append("wide_stereo_stage")
    elif sm_db <= -18.0:
        tags.append("narrow_intimate_stereo")
    if val_wid >= 4.5 and sm_tail >= -5.0:
        tags.append("rich_stereo_reverb")
    elif val_wid <= 1.5 and sm_tail <= -7.5:
        tags.append("dry_tight_acoustics")

    # Tonal brightness & transient character
    centroid = float(dsp.get("centroid_hz", 1500.0) or 1500.0)
    atk = float(dsp.get("atk_sharpness", 2.0) or 2.0)
    if centroid >= 2200.0:
        tags.append("bright_crisp_top")
    elif centroid <= 950.0:
        tags.append("warm_dark_timbre")
    if atk >= 2.4:
        tags.append("sharp_percussive_transients")

    # Physical stem balance (HDEMUCS)
    if gpu.get("is_instrumental"):
        tags.append("instrumental")
    else:
        vr = float(gpu.get("vocal_rms_ratio", 0.0) or 0.0)
        if vr >= 0.30:
            tags.append("vocal_forward_mix")
        elif vr >= 0.10:
            tags.append("balanced_band_vocals")
    if float(gpu.get("drums_rms_ratio", 0.0) or 0.0) < 0.04:
        tags.append("drumless")

    # Tempo & meter
    bpm = float(gpu.get("bpm_beat_this") or dsp.get("bpm") or 0.0)
    if bpm > 0:
        if bpm < 85:
            tags.append("slow_tempo")
        elif bpm < 115:
            tags.append("mid_tempo")
        elif bpm < 145:
            tags.append("upbeat_fast_tempo")
        else:
            tags.append("very_fast_tempo")
    ts = gpu.get("time_sig_est", "")
    if ts:
        tags.append(f"meter_{ts.replace('/', '_')}")
    key_name = dsp.get("key_name", "")
    if key_name:
        tags.append(f"key_{key_name.lower().replace(' ', '_')}")

    return tags
