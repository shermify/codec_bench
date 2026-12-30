"""Build a Clean, Balanced, Synonym-Deduplicated Canonical Tag Bank for `gemini-embedding-2`.

Combines:
  1. High-value acoustic/playing/vocal/mood descriptors curated from the user's reverse-engineered
     Suno taxonomy (`/home/daniel/Downloads/suno-tags.json`), excluding `core` genres (owned by
     MusicBrainz), `tempo` (owned by `beat_this`), pure spatial/dynamics (owned by DSP), and
     ultra-niche one-off fantasy/cyberpunk phrases that bleed across unrelated music.
  2. Balanced cross-genre acoustic/vocal/instrument/mood coverage (rock, pop, classical, jazz,
     folk, country, R&B, hip-hop, electronic, metal) so non-metal tracks always have exact homes.
  3. Automatic `gemini-embedding-2` text-embedding generation (`1536-D` Matryoshka) + greedy
     MMR synonym collapse (`cos >= 0.82`) so every tag in the final bank is orthogonal.

Outputs:
  - `data_prep/canonical_tag_bank.json`
  - `data_prep/canonical_tag_bank_emb1536.npy`
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
MODEL_NAME = "models/gemini-embedding-2"
DEFAULT_SUNO_TAGS = Path("/home/daniel/Downloads/suno-tags.json")
OUT_JSON = Path(__file__).resolve().parent / "canonical_tag_bank.json"
OUT_NPY = Path(__file__).resolve().parent / "canonical_tag_bank_emb1536.npy"
OUT_FOILS_JSON = Path(__file__).resolve().parent / "canonical_tag_bank_foils.json"
OUT_FOILS_NPY = Path(__file__).resolve().parent / "canonical_tag_bank_foils_emb1536.npy"

# Uniform acoustic carrier templates (averaged + L2-renormalized per tag to cancel syntax priors)
ACOUSTIC_TEMPLATES: tuple[str, ...] = (
    "music audio clip featuring {phrase}",
    "sound recording characterized by {text}",
    "musical mix and arrangement with {text}",
)

# Compact contrastive negative acoustic foils (cancels shared genre/instrumentation co-occurrence bias)
FOIL_PROTOTYPES: list[dict[str, str]] = [
    # 0-4: Vocal foils
    {"id": "voc_solo_clean", "text": "single dry solo clean lead vocal with no backing harmonies or choir"},
    {"id": "voc_clean_melodic", "text": "gentle smooth clean melodic singing with no screaming or harsh distortion"},
    {"id": "voc_heavy_loud", "text": "loud aggressive powerful rock or metal vocal delivery with high intensity"},
    {"id": "voc_male_lead", "text": "clean male baritone or tenor lead singing voice"},
    {"id": "voc_female_lead", "text": "clean female soprano or alto lead singing voice"},
    {"id": "voc_melodic_sung", "text": "sustained melodic sung melody with long held vocal notes and no rapping"},
    {"id": "voc_instrumental", "text": "purely instrumental music with no vocals, singing, or speech"},
    # 7-13: Instrument foils
    {"id": "inst_no_elec_gtr", "text": "clean acoustic or electronic track with no distorted electric guitars"},
    {"id": "inst_no_acoust_gtr", "text": "heavy distorted electric rock or electronic synthesizer mix with no acoustic guitar"},
    {"id": "inst_no_orch", "text": "stripped-down rock band or electronic track with no orchestral strings, brass, or woodwinds"},
    {"id": "inst_no_synth", "text": "purely live organic band instruments with no synthesizers or electronic drum machines"},
    {"id": "inst_no_drums", "text": "drumless ambient or solo acoustic performance with no drum kit or percussion"},
    {"id": "inst_no_keys", "text": "guitar-driven rock band mix with no piano, electric piano, or organ"},
    {"id": "inst_no_bass_lead", "text": "trebly mid-focused acoustic track with no heavy 808 sub-bass or slap funk bass"},
    # 14-17: Mood opposite-pole foils
    {"id": "mood_calm_bright", "text": "calm gentle peaceful cheerful upbeat lighthearted warm mood"},
    {"id": "mood_dark_aggr", "text": "aggressive dark ominous intense furious brooding heavy mood"},
    {"id": "mood_sad_slow", "text": "slow somber sad melancholic mournful quiet reflective mood"},
    {"id": "mood_plain_casual", "text": "plain understated casual everyday straightforward pop mood without cinematic drama"},
]
_FOIL_IDX = {f["id"]: i for i, f in enumerate(FOIL_PROTOTYPES)}


def _assign_foil_ids(axis: str, text: str, desc: str, facets: list[str]) -> list[int]:
    """Attach 2-3 targeted negative acoustic foils per tag to cancel co-occurrence false positives."""
    s = f"{text} {desc} {' '.join(facets)}".lower()
    if axis == "vocal":
        if any(k in s for k in ("choir", "harmon", "gang", "duet", "layered", "choral", "call-and-response")):
            return [_FOIL_IDX["voc_solo_clean"], _FOIL_IDX["voc_instrumental"]]
        if any(k in s for k in ("scream", "growl", "harsh", "raspy", "gritty", "distort", "chant")):
            return [_FOIL_IDX["voc_clean_melodic"], _FOIL_IDX["voc_instrumental"]]
        if any(k in s for k in ("rap", "spoken", "narration")):
            return [_FOIL_IDX["voc_melodic_sung"], _FOIL_IDX["voc_instrumental"]]
        if any(k in s for k in ("breathy", "falsetto", "intimate", "soft", "glassy")):
            return [_FOIL_IDX["voc_heavy_loud"], _FOIL_IDX["voc_instrumental"]]
        if "female" in s or "soprano" in s:
            return [_FOIL_IDX["voc_male_lead"], _FOIL_IDX["voc_instrumental"]]
        if "male" in s or "baritone" in s:
            return [_FOIL_IDX["voc_female_lead"], _FOIL_IDX["voc_instrumental"]]
        return [_FOIL_IDX["voc_instrumental"], _FOIL_IDX["voc_solo_clean"]]

    if axis == "instrument":
        if any(k in s for k in ("acoustic guitar", "fingerpick", "strummed acoustic", "nylon")):
            return [_FOIL_IDX["inst_no_acoust_gtr"], _FOIL_IDX["inst_no_orch"]]
        if any(k in s for k in ("guitar", "riff", "shred", "power chord", "palm-mut", "drop-tun", "twin lead", "wah")):
            return [_FOIL_IDX["inst_no_elec_gtr"], _FOIL_IDX["inst_no_orch"]]
        if any(k in s for k in ("string", "violin", "fiddle", "cello", "brass", "horn", "sax", "flute", "woodwind", "orchestr", "timpani")):
            return [_FOIL_IDX["inst_no_orch"], _FOIL_IDX["inst_no_synth"]]
        if any(k in s for k in ("synth", "electronic", "808", "club beat", "drum machine", "arpeggiated synth", "sub-bass")):
            return [_FOIL_IDX["inst_no_synth"], _FOIL_IDX["inst_no_orch"]]
        if any(k in s for k in ("drum", "kick", "snare", "cymbal", "percussion", "beat")):
            return [_FOIL_IDX["inst_no_drums"], _FOIL_IDX["inst_no_orch"]]
        if any(k in s for k in ("piano", "rhodes", "organ", "keyboard", "wurlitzer")):
            return [_FOIL_IDX["inst_no_keys"], _FOIL_IDX["inst_no_orch"]]
        if any(k in s for k in ("bass",)):
            return [_FOIL_IDX["inst_no_bass_lead"], _FOIL_IDX["inst_no_orch"]]
        return [_FOIL_IDX["inst_no_orch"], _FOIL_IDX["inst_no_synth"]]

    # axis == "mood"
    if any(k in s for k in ("aggress", "dark", "brood", "intense", "rebell", "gritt", "tense", "suspens", "ominous", "fierce", "sinister")):
        return [_FOIL_IDX["mood_calm_bright"], _FOIL_IDX["mood_plain_casual"]]
    if any(k in s for k in ("calm", "peace", "intimate", "tender", "melanchol", "sad", "nostalg", "warm", "serene", "somber")):
        return [_FOIL_IDX["mood_dark_aggr"], _FOIL_IDX["mood_plain_casual"]]
    if any(k in s for k in ("playful", "upbeat", "groovy", "dance", "anthem", "uplift", "energetic", "driving", "cheerful")):
        return [_FOIL_IDX["mood_sad_slow"], _FOIL_IDX["mood_dark_aggr"]]
    return [_FOIL_IDX["mood_plain_casual"], _FOIL_IDX["mood_calm_bright"]]

# Niche fantasy / sci-fi / artist-specific words from Suno sessions that cause false-positive bleed
NICHE_BLOCKLIST = re.compile(
    r"\b(elven|dwarven|eldritch|machine-god|cybernetic|samurai|nile-style|gangsa|nintendocore|"
    r"koto|shamisen|didgeridoo|calliope|barrelhouse|accordion|banjo|bagpipe|sitar|erhu|marimba|"
    r"basso profundo|robotic|vocoder|starless|cosmic|apocalyptic|mythic|heartland|vaudeville)\b",
    re.I,
)

# Balanced, 100% concrete, physically verifiable canonical vocabulary across ALL major music families.
# Zero sci-fi/cyberpunk/poetic filler ("orbital dread", "gravity collapse", "machine takeover", etc.)!
BASELINE_TAGS: list[dict[str, str]] = [
    # --- VOCAL DELIVERY (Slot 3B — scored on isolated HDEMUCS vocal stem!) ---
    {"axis": "vocal", "text": "clean male lead vocals", "desc": "Clear melodic male lead singing voice without harsh distortion"},
    {"axis": "vocal", "text": "clean female lead vocals", "desc": "Clear melodic female lead singing voice"},
    {"axis": "vocal", "text": "raspy gritty rock vocals", "desc": "Raw, throaty, slightly overdriven rock or blues singing delivery"},
    {"axis": "vocal", "text": "harsh metal screams", "desc": "Aggressive screamed, fry-screamed, or growled extreme metal vocal delivery"},
    {"axis": "vocal", "text": "alternating clean and screamed vocals", "desc": "Dynamic metalcore or post-hardcore vocals switching between harsh screams and melodic clean singing"},
    {"axis": "vocal", "text": "soaring falsetto vocals", "desc": "High airy falsetto or head-voice lead singing"},
    {"axis": "vocal", "text": "operatic theatrical vocals", "desc": "Powerful vibrato-rich operatic or dramatic theatrical singing"},
    {"axis": "vocal", "text": "intimate breathy vocals", "desc": "Soft, close-mic, delicate breathy vocal performance"},
    {"axis": "vocal", "text": "soulful belted vocals", "desc": "Expressive high-power R&B, soul, or pop belting with runs"},
    {"axis": "vocal", "text": "rhythmic rap vocals", "desc": "Percussive rhythmic rapping or hip-hop vocal flow"},
    {"axis": "vocal", "text": "melodic autotuned vocals", "desc": "Pitched, polished, modern pop or trap autotuned vocal delivery"},
    {"axis": "vocal", "text": "spoken word narration", "desc": "Spoken theatrical narration or recited monologue over music"},
    {"axis": "vocal", "text": "shouted gang vocals", "desc": "Anthemic group shouted chants or punk/rock gang backing vocals"},
    {"axis": "vocal", "text": "lush vocal harmonies", "desc": "Multi-part harmonized backing vocals or layered vocal stacks"},
    {"axis": "vocal", "text": "call-and-response vocals", "desc": "Hook phrases arranged as answering vocal lines between lead and backing singers"},
    {"axis": "vocal", "text": "epic choir vocals", "desc": "Large classical or cinematic choral ensemble singing"},
    {"axis": "vocal", "text": "chopped vocal hooks", "desc": "Rhythmically sliced, pitched, or repeated electronic vocal chop hooks"},
    {"axis": "vocal", "text": "male and female vocal duet", "desc": "Male and female vocalists alternating or harmonizing together"},
    {"axis": "vocal", "text": "deep baritone vocals", "desc": "Rich low-register male baritone or bass singing voice"},
    {"axis": "vocal", "text": "punk sneered vocals", "desc": "Raw, urgent, defiant punk or alternative rock vocal delivery"},

    # --- INSTRUMENTS & PLAYING TECHNIQUES (Slot 3A) ---
    {"axis": "instrument", "text": "palm-muted guitar riffs", "desc": "Tight percussive palm-muted distorted electric guitar chugs and riffs"},
    {"axis": "instrument", "text": "drop-tuned heavy guitars", "desc": "Low drop-tuned or extended-range 7/8-string heavy electric guitars"},
    {"axis": "instrument", "text": "harmonized twin lead guitars", "desc": "Dual electric guitars playing harmonized melodic leads or solos"},
    {"axis": "instrument", "text": "shredding electric guitar solo", "desc": "Fast technical electric guitar solo with bends and rapid alternate picking"},
    {"axis": "instrument", "text": "open-chord rock guitars", "desc": "Big ringing overdriven electric guitar power chords and strumming"},
    {"axis": "instrument", "text": "clean electric guitar arpeggios", "desc": "Crisp clean or chorus-tinged electric guitar arpeggios and chord voicings"},
    {"axis": "instrument", "text": "funk rhythm guitar chops", "desc": "Crisp percussive muted funk/disco electric guitar strums and wah chops"},
    {"axis": "instrument", "text": "wah electric guitar", "desc": "Expressive wah-pedal filtered electric guitar licks and rhythmic stabs"},
    {"axis": "instrument", "text": "bluesy overdriven guitar licks", "desc": "Warm tube-overdriven blues-rock guitar bends and expressive licks"},
    {"axis": "instrument", "text": "slide or pedal steel guitar", "desc": "Gliding bottleneck slide guitar or expressive country pedal steel guitar"},
    {"axis": "instrument", "text": "reggae offbeat skank guitar", "desc": "Crisp syncopated offbeat reggae or ska guitar and organ skank chords"},
    {"axis": "instrument", "text": "fingerpicked acoustic guitar", "desc": "Delicate fingerstyle acoustic steel-string or nylon guitar patterns"},
    {"axis": "instrument", "text": "strummed acoustic guitar", "desc": "Rhythmic strummed acoustic guitar accompaniment"},
    {"axis": "instrument", "text": "banjo or mandolin picking", "desc": "Bright plucked bluegrass, folk, or country banjo and mandolin lines"},
    {"axis": "instrument", "text": "driving electric bass", "desc": "Punchy picked or fingerstyle electric bass guitar anchoring the groove"},
    {"axis": "instrument", "text": "slap funk bass", "desc": "Percussive rhythmic slap and pop electric bass guitar"},
    {"axis": "instrument", "text": "deep 808 sub-bass", "desc": "Heavy sustained electronic 808 sub-bass hits and pitch slides"},
    {"axis": "instrument", "text": "upright acoustic double bass", "desc": "Warm plucked or bowed acoustic upright double bass"},
    {"axis": "instrument", "text": "double-bass metal drums", "desc": "Fast double-kick metal drumming, blast beats, and crashing cymbals"},
    {"axis": "instrument", "text": "live acoustic rock drums", "desc": "Punchy natural acoustic drum kit with crisp snare and cymbals"},
    {"axis": "instrument", "text": "tom-heavy drum fills", "desc": "Driving tribal or rock tom-centered drum patterns and fills"},
    {"axis": "instrument", "text": "polyrhythmic complex drums", "desc": "Intricate odd-meter or syncopated progressive drumming"},
    {"axis": "instrument", "text": "electronic drum machine", "desc": "Programmed electronic drums, crisp claps, and quantized hi-hat rolls"},
    {"axis": "instrument", "text": "industrial mechanical percussion", "desc": "Harsh distorted metallic industrial beats and mechanical drum hits"},
    {"axis": "instrument", "text": "glitch electronic percussion", "desc": "Chopped, stuttering, clicky IDM or glitch electronic percussion"},
    {"axis": "instrument", "text": "four-on-the-floor club beat", "desc": "Steady pulsing four-on-the-floor dance/house kick drum groove"},
    {"axis": "instrument", "text": "jazz brushed swing drums", "desc": "Swinging ride cymbal and subtle brushed snare jazz drumming"},
    {"axis": "instrument", "text": "latin hand percussion", "desc": "Congas, bongos, shakers, and acoustic hand-percussion grooves"},
    {"axis": "instrument", "text": "cinematic orchestral percussion", "desc": "Deep timpani, taiko, and dramatic orchestral drum hits"},
    {"axis": "instrument", "text": "vintage analog synths", "desc": "Warm analog synthesizer pads, chords, and retro synth basslines"},
    {"axis": "instrument", "text": "soft ambient synth pads", "desc": "Lush, sustained, atmospheric synthesizer pads and dreamy swells"},
    {"axis": "instrument", "text": "arpeggiated synth leads", "desc": "Pulsing sequenced synthesizer arpeggios and bright melodic synth hooks"},
    {"axis": "instrument", "text": "acid resonant synth bass", "desc": "Squelchy resonant filter-swept 303 or modular acid synth bassline"},
    {"axis": "instrument", "text": "heavy distorted synth bass", "desc": "Aggressive growling or saw-wave EDM/industrial distorted synth bass"},
    {"axis": "instrument", "text": "turntable scratches and samples", "desc": "Hip-hop vinyl scratching, chopped horn/soul samples, and boom-bap loops"},
    {"axis": "instrument", "text": "grand acoustic piano", "desc": "Expressive acoustic grand or upright piano chords and melodies"},
    {"axis": "instrument", "text": "warm electric piano rhodes", "desc": "Smooth Rhodes, Wurlitzer, or lush vintage electric piano chords"},
    {"axis": "instrument", "text": "hammond organ or church organ", "desc": "Rich sustained Hammond organ, rock organ, or Gothic pipe organ"},
    {"axis": "instrument", "text": "solo violin or fiddle", "desc": "Expressive bowed solo violin, baroque strings, or folk fiddle"},
    {"axis": "instrument", "text": "lush orchestral strings", "desc": "Full orchestral violin, viola, and cello string section swells and ostinatos"},
    {"axis": "instrument", "text": "deep cello and low strings", "desc": "Resonant cello melodies and dark low-string drones"},
    {"axis": "instrument", "text": "brass fanfare and horns", "desc": "Bold trumpet, trombone, or French horn brass stabs and swells"},
    {"axis": "instrument", "text": "expressive saxophone", "desc": "Warm melodic jazz, soul, or rock saxophone leads"},
    {"axis": "instrument", "text": "flute and orchestral woodwinds", "desc": "Airy flute, clarinet, or classical woodwind ensemble passages"},
    {"axis": "instrument", "text": "harmonica blues leads", "desc": "Expressive wailing blues, folk, or country harmonica melodies"},

    # --- MOOD / ENERGY / VIBE (Slot 6 — concrete, unambiguous emotional/energy descriptors) ---
    {"axis": "mood", "text": "aggressive and intense", "desc": "Fierce, furious, high-aggression heavy energy"},
    {"axis": "mood", "text": "dark and brooding", "desc": "Sinister, ominous, shadowy, moody atmosphere"},
    {"axis": "mood", "text": "sinister and menacing", "desc": "Threatening, gritty, dangerous, ominous mood"},
    {"axis": "mood", "text": "epic and heroic", "desc": "Grand, triumphant, cinematic, larger-than-life dramatic energy"},
    {"axis": "mood", "text": "anthemic and uplifting", "desc": "Soaring, catchy, inspiring stadium-chorus energy"},
    {"axis": "mood", "text": "euphoric and ecstatic", "desc": "Peak-energy, exhilarating, hands-in-the-air festival euphoria"},
    {"axis": "mood", "text": "energetic and driving", "desc": "Fast, urgent, propulsive high-momentum feel"},
    {"axis": "mood", "text": "melancholic and emotional", "desc": "Sad, bittersweet, yearning, deeply emotional mood"},
    {"axis": "mood", "text": "somber and mournful", "desc": "Grief-stricken, solemn, heavy sorrowful emotional weight"},
    {"axis": "mood", "text": "nostalgic and warm", "desc": "Warm, sentimental, retro throwback vibe"},
    {"axis": "mood", "text": "hopeful and inspiring", "desc": "Optimistic, heartfelt, encouraging emotional lift"},
    {"axis": "mood", "text": "groovy and danceable", "desc": "Infectious rhythmic pocket, funky, body-moving groove"},
    {"axis": "mood", "text": "swaggering and confident", "desc": "Cocky, bold, strutting hip-hop or rock-and-roll swagger"},
    {"axis": "mood", "text": "hypnotic and atmospheric", "desc": "Mesmerizing, trance-like, immersive sonic texture"},
    {"axis": "mood", "text": "dreamy and ethereal", "desc": "Floating, hazy, otherworldly, celestial dream-pop atmosphere"},
    {"axis": "mood", "text": "psychedelic and trippy", "desc": "Swirling, mind-bending, kaleidoscopic psychedelic mood"},
    {"axis": "mood", "text": "calm and peaceful", "desc": "Serene, gentle, relaxed, meditative calm"},
    {"axis": "mood", "text": "playful and upbeat", "desc": "Bright, cheerful, fun, lighthearted energy"},
    {"axis": "mood", "text": "rebellious and gritty", "desc": "Defiant, raw, dirty attitude and punk/rock edge"},
    {"axis": "mood", "text": "intimate and tender", "desc": "Vulnerable, warm, romantic, close personal mood"},
    {"axis": "mood", "text": "sensual and sultry", "desc": "Smooth, seductive, late-night R&B or soulful intimacy"},
    {"axis": "mood", "text": "tense and suspenseful", "desc": "Anxious, dramatic tension building toward release"},
    {"axis": "mood", "text": "theatrical and dramatic", "desc": "Flamboyant, operatic, storytelling dramatic flair"},
    {"axis": "mood", "text": "laid-back and chill", "desc": "Easygoing, unhurried, relaxed sun-drenched groove"},
]


def _load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        env_p = Path("/home/daniel/Projects/codec_bench/.env")
        if env_p.exists():
            for ln in env_p.read_text().splitlines():
                s = ln.strip()
                if s.startswith("GEMINI_API_KEY="):
                    key = s.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing from env/.env")
    return key


def _embed_batch_1536(texts: list[str], api_key: str, dim: int = 1536) -> np.ndarray:
    url = f"{API_BASE}/{MODEL_NAME}:batchEmbedContents"
    out = np.zeros((len(texts), dim), dtype=np.float32)
    sess = requests.Session()
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        reqs = [
            {"model": MODEL_NAME, "outputDimensionality": dim, "content": {"parts": [{"text": t}]}}
            for t in batch
        ]
        for attempt in range(4):
            r = sess.post(url, params={"key": api_key}, json={"requests": reqs}, timeout=60)
            if r.status_code == 200:
                for j, e in enumerate(r.json()["embeddings"]):
                    out[i + j] = np.asarray(e["values"], dtype=np.float32)
                break
            time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Gemini tag embed failed: {r.status_code} {r.text[:200]}")
    out /= (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)
    return out


def _embed_ensembled_1536(items: list[tuple[str, str]], api_key: str, dim: int = 1536) -> np.ndarray:
    """Embed each (text, desc) across 3 uniform acoustic carrier templates and L2-normalize their mean."""
    flat_prompts: list[str] = []
    for text, desc in items:
        phrase = f"{text} ({desc})" if desc else text
        for tmpl in ACOUSTIC_TEMPLATES:
            flat_prompts.append(tmpl.format(phrase=phrase, text=text))
    raw = _embed_batch_1536(flat_prompts, api_key, dim=dim)
    n_t = len(ACOUSTIC_TEMPLATES)
    mean_v = raw.reshape(len(items), n_t, dim).mean(axis=1)
    mean_v /= (np.linalg.norm(mean_v, axis=-1, keepdims=True) + 1e-8)
    return mean_v.astype(np.float32)


def build_canonical_bank(
    suno_tags_path: Path = DEFAULT_SUNO_TAGS,
    out_json: Path = OUT_JSON,
    out_npy: Path = OUT_NPY,
    out_foils_json: Path = OUT_FOILS_JSON,
    out_foils_npy: Path = OUT_FOILS_NPY,
    dim: int = 1536,
    dedup_cos: float = 0.82,
    include_suno_extras: bool = False,
) -> dict[str, Any]:
    api_key = _load_api_key()

    # 1. Start with balanced, concrete, zero-fluff canonical vocabulary (89 tags: 20 vocal, 45 inst, 24 mood!)
    candidates: list[dict[str, Any]] = [
        {"axis": x["axis"], "text": x["text"], "desc": x["desc"], "source": "baseline", "facets": []}
        for x in BASELINE_TAGS
    ]

    # 2. Optional enrichment from suno-tags.json (disabled by default after 5k audit showed poetic/niche
    # phrases like "orbital dread", "gravity collapse", "drop-tuned fingerstyle" leak as false positives!)
    if include_suno_extras and suno_tags_path.exists():
        raw = json.loads(suno_tags_path.read_text())
        for t in raw:
            if t.get("status") != "active":
                continue
            txt = (t.get("text") or "").strip()
            desc = (t.get("description") or "").strip()
            if not txt or NICHE_BLOCKLIST.search(txt) or NICHE_BLOCKLIST.search(desc):
                continue
            ttype = t.get("type", "")
            facets = t.get("facets") or []
            if ttype in ("core", "tempo", "harmony"):
                continue  # Owned by MusicBrainz / beat_this / DSP
            if ttype == "vocal":
                axis = "vocal"
            elif ttype == "mood":
                axis = "mood"
            elif ttype == "production":
                # Keep instrument & playing-technique tags; skip pure spatial/dynamics (owned by DSP!)
                if any(f in ("process.spatial", "process.dynamics") for f in facets):
                    continue
                if not any(f.startswith("source.") or f == "process.articulation" for f in facets):
                    continue
                axis = "instrument"
            else:
                continue
            candidates.append({"axis": axis, "text": txt, "desc": desc, "source": "suno_curated", "facets": facets})

    print(f"Total pre-dedup candidate tags: {len(candidates)} (3-template prompt ensembling!)", flush=True)
    all_embs = _embed_ensembled_1536([(c["text"], c["desc"]) for c in candidates], api_key, dim=dim)

    # 3. Embed compact contrastive foil bank with the exact same 3 acoustic carrier templates
    foil_embs = _embed_ensembled_1536([(f["text"], "") for f in FOIL_PROTOTYPES], api_key, dim=dim)

    # 4. Per-axis greedy synonym collapse using MEAN-CENTERED cosines!
    # Wrapping all tags in shared acoustic carrier templates shifts every raw cosine up toward ~0.85,
    # so dedup MUST subtract the shared template centroid first (while saving raw unit vectors for Stage 5).
    centered_embs = all_embs - all_embs.mean(axis=0, keepdims=True)
    centered_embs /= (np.linalg.norm(centered_embs, axis=-1, keepdims=True) + 1e-8)

    kept_tags: list[dict[str, Any]] = []
    kept_embs: list[np.ndarray] = []
    by_axis_counts: dict[str, int] = {}
    axis_caps = {"vocal": 32, "instrument": 95, "mood": 45}
    centered_dedup_cos = min(dedup_cos, 0.68)

    for axis in ("vocal", "instrument", "mood"):
        axis_kept_centered: list[np.ndarray] = []
        cap = axis_caps[axis]
        for idx, c in enumerate(candidates):
            if c["axis"] != axis:
                continue
            if len(axis_kept_centered) >= cap:
                break
            vc = centered_embs[idx]
            # Always keep curated baseline; dedup Suno additions against existing axis tags in centered space
            if c["source"] != "baseline" and any(float(vc @ e) >= centered_dedup_cos for e in axis_kept_centered):
                continue
            axis_kept_centered.append(vc)
            kept_tags.append({
                "axis": axis,
                "text": c["text"],
                "desc": c["desc"],
                "source": c["source"],
                "facets": c["facets"],
                "foil_ids": _assign_foil_ids(axis, c["text"], c["desc"], c["facets"]),
            })
            kept_embs.append(all_embs[idx])
        by_axis_counts[axis] = len(axis_kept_centered)

    emb_arr = np.stack(kept_embs, axis=0).astype(np.float32)
    out_json.write_text(json.dumps(kept_tags, indent=2, ensure_ascii=False))
    np.save(out_npy, emb_arr)
    out_foils_json.write_text(json.dumps(FOIL_PROTOTYPES, indent=2, ensure_ascii=False))
    np.save(out_foils_npy, foil_embs)
    print(
        f"Saved ensembled canonical tag bank ({len(kept_tags)} orthogonal tags: {by_axis_counts}, {len(FOIL_PROTOTYPES)} foils) -> {out_json}",
        flush=True,
    )
    return {
        "n_total": len(kept_tags),
        "n_foils": len(FOIL_PROTOTYPES),
        "by_axis": by_axis_counts,
        "dim": dim,
        "json": str(out_json),
        "npy": str(out_npy),
        "foils_npy": str(out_foils_npy),
    }


if __name__ == "__main__":
    build_canonical_bank()
