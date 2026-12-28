"""Stage 2 (llama-mtmd-cli): Exhaustive VLM video keyframe color inventory, zone refiner, and FLUX.3 prompt upsampling."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from restorevideo.models import ensure_model, resolve_llama_mtmd_cli, run_timed_subprocess
from restorevideo.platform_paths import IS_MACOS


@dataclass
class ZoneColor:
    zone: str
    location: str
    material: str
    color_description: str


@dataclass
class VariantPalette:
    name: str
    slug: str
    hero_overrides: list[ZoneColor]


@dataclass
class SceneSpec:
    era_and_setting: str
    lighting_and_weather: str
    zones: list[ZoneColor]
    achromatic_zones: list[ZoneColor]
    variants: list[VariantPalette] = field(default_factory=list)
    raw_vlm_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VLM_SCENE_SYSTEM_PROMPT = (
    "You are an archival historical motion-picture colorist and computer-vision analyst. "
    "Inspect the monochrome film frame carefully and output ONLY valid JSON (no markdown fences, no commentary)."
)

VLM_SCENE_USER_PROMPT_TEMPLATE = """Analyze every visible region of this historical archival video frame from foreground to deepest background so a temporal colorization engine leaves ZERO uncolored grey or sepia areas across the shot.
Residual input color hint (if any): {residual_hint}

Return strictly valid JSON matching this exact schema:
{{
  "era_and_setting": "concise description of approximate decade and physical setting ONLY (do NOT mention black-and-white, monochrome, or sepia here)",
  "lighting_and_weather": "natural daylight/indoor lighting quality, season, sky condition (note snow if visible on roofs/ground!)",
  "zones": [
    {{
      "zone": "6 to 14 distinct major visible elements covering foreground to deepest background (every person's face/hands skin, major garments, main subject/vehicle body vs roof, background buildings/fences, foliage/water, road/ground, AND upper sky if visible — group small sub-parts so the list stays concise)",
      "location": "frame-relative position (e.g. foreground-center, upper-left sky, upper background, right foreground)",
      "material": "observable physical surface (e.g. weathered grey-brown log wood, dusty painted sheet metal, brick, fair skin, overcast sky)",
      "color_description": "authentic, muted natural real-world daylight color consistent across motion (NEVER sepia, NEVER neon/oversaturated; sky should be soft pale daylight blue)"
    }}
  ],
  "achromatic_zones": [
    {{
      "zone": "strictly neutral/low-saturation element (e.g. rubber tires, clear windshield glass, chrome trim, white snow, sclera/teeth, dark interior shadow, asphalt)",
      "location": "frame-relative position",
      "material": "rubber / clear glass / chrome / snow / shadow",
      "color_description": "exact neutral appearance so neighboring paint never bleeds onto it"
    }}
  ],
  "variants": [
    {{
      "name": "Primary Historical Palette",
      "slug": "primary",
      "hero_overrides": [
        {{
          "zone": "exact zone name matching the main color-ambiguous hero subject in zones",
          "location": "frame-relative position",
          "material": "material",
          "color_description": "most historically authentic primary color applied consistently across the entire subject surface"
        }}
      ]
    }},
    {{
      "name": "Alternative Historical Palette",
      "slug": "alt",
      "hero_overrides": [
        {{
          "zone": "same exact zone name as Variant 1",
          "location": "frame-relative position",
          "material": "material",
          "color_description": "a DISTINCTLY DIFFERENT historically authentic hue family from Variant 1 applied consistently across the entire subject surface"
        }}
      ]
    }}
  ]
}}"""


def _clean_llm_output(stdout: str) -> str:
    """Strip <think>...</think> blocks and CLI banners from llama-mtmd-cli stdout."""
    text = re.sub(r"<think>.*?</think>", "", stdout, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract the outermost JSON object from LLM output (tolerating trailing commas)."""
    cleaned = _clean_llm_output(raw)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in VLM output:\n{raw[-800:]}")
    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        # Repair common minor LLM JSON slips (trailing commas before } or ])
        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
        return json.loads(repaired)


def run_llama_mtmd(
    model_path: Path,
    mmproj_path: Path,
    image_path: Path,
    user_prompt: str,
    work_dir: Path,
    system_prompt: str | None = None,
    max_tokens: int = 1600,
    temp: float = 0.0,
    ctx_size: int = 8192,
    cancel_event: threading.Event | None = None,
) -> tuple[str, dict[str, float]]:
    """Invoke llama-mtmd-cli as an isolated short-lived subprocess with q8_0 KV cache."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    llama_bin = resolve_llama_mtmd_cli()
    prompt_file = (work_dir / "_mtmd_prompt.txt").resolve()
    prompt_file.write_text(user_prompt, encoding="utf-8")

    cmd = [
        str(llama_bin),
        "-m",
        str(model_path.resolve()),
        "--mmproj",
        str(mmproj_path.resolve()),
        "--image",
        str(image_path.resolve()),
        "-f",
        str(prompt_file),
        "-c",
        str(ctx_size),
        "-n",
        str(max_tokens),
        "-ngl",
        "99" if IS_MACOS else "auto",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--temp",
        f"{temp:.2f}",
        "--top-k",
        "1" if temp <= 0.01 else "20",
        "--repeat-penalty",
        "1.12",
        "--presence-penalty",
        "0.0",
        "--no-warmup",
    ]
    if system_prompt:
        cmd.extend(["-sys", system_prompt])

    proc, stats = run_timed_subprocess(cmd, cwd=work_dir, timeout=420, cancel_event=cancel_event)
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-mtmd-cli failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr[-1500:]}\nSTDOUT:\n{proc.stdout[-800:]}"
        )
    return _clean_llm_output(proc.stdout), stats


def analyze_scene_vlm(
    image_path: Path,
    work_dir: Path,
    residual_hint: str = "none",
    temperature: float = 0.0,
    cancel_event: threading.Event | None = None,
) -> SceneSpec:
    """Run Qwen3-VL-4B via llama-mtmd-cli to produce exhaustive `scene_spec.json`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    vlm_model = ensure_model("qwen3vl_4b")
    vlm_mmproj = ensure_model("qwen3vl_4b_mmproj")

    user_prompt = VLM_SCENE_USER_PROMPT_TEMPLATE.format(residual_hint=residual_hint) + "\n/no_think"
    raw_out, stats = run_llama_mtmd(
        model_path=vlm_model,
        mmproj_path=vlm_mmproj,
        image_path=image_path,
        user_prompt=user_prompt,
        work_dir=work_dir,
        system_prompt=VLM_SCENE_SYSTEM_PROMPT,
        max_tokens=2800,
        temp=temperature,
        cancel_event=cancel_event,
    )

    try:
        data = _extract_json_object(raw_out)
    except Exception:
        raw_out, stats = run_llama_mtmd(
            model_path=vlm_model,
            mmproj_path=vlm_mmproj,
            image_path=image_path,
            user_prompt=user_prompt,
            work_dir=work_dir,
            system_prompt=VLM_SCENE_SYSTEM_PROMPT,
            max_tokens=2800,
            temp=0.20,
            cancel_event=cancel_event,
        )
        data = _extract_json_object(raw_out)

    zones: list[ZoneColor] = []
    seen_zone_keys: set[tuple[str, str]] = set()
    for z in data.get("zones", []):
        z_name = str(z.get("zone", "")).strip()
        if not z_name:
            continue
        z_loc = str(z.get("location", "")).strip()
        dedup_k = (z_name.lower(), z_loc.lower())
        if dedup_k in seen_zone_keys:
            continue
        seen_zone_keys.add(dedup_k)
        zones.append(
            ZoneColor(
                zone=z_name,
                location=z_loc,
                material=str(z.get("material", "")),
                color_description=str(z.get("color_description", "")),
            )
        )
        if len(zones) >= 16:
            break
    achromatic = [
        ZoneColor(
            zone=str(z.get("zone", "")),
            location=str(z.get("location", "")),
            material=str(z.get("material", "")),
            color_description=str(z.get("color_description", "")),
        )
        for z in data.get("achromatic_zones", [])
        if z.get("zone")
    ]
    variants: list[VariantPalette] = []
    for idx, v in enumerate(data.get("variants", []), start=1):
        slug_raw = re.sub(r"[^a-z0-9_]+", "_", str(v.get("slug") or f"variant_{idx}").lower()).strip("_")
        overrides = [
            ZoneColor(
                zone=str(o.get("zone", "")),
                location=str(o.get("location", "")),
                material=str(o.get("material", "")),
                color_description=str(o.get("color_description", "")),
            )
            for o in v.get("hero_overrides", [])
            if o.get("zone")
        ]
        variants.append(
            VariantPalette(
                name=str(v.get("name", f"Variant {idx}")),
                slug=slug_raw or f"variant_{idx}",
                hero_overrides=overrides,
            )
        )

    era_clean = re.sub(
        r",?\s*\b(black[- ]and[- ]white|monochrome|sepia|grayscale|b&w)\s*(film\s*)?(photograph(y)?|photo|image|footage|film|video)?\b",
        "",
        str(data.get("era_and_setting", "mid-20th-century archival film scene")),
        flags=re.IGNORECASE,
    ).strip(" ,.-")
    if not era_clean:
        era_clean = "mid-20th-century historical film scene"

    spec = SceneSpec(
        era_and_setting=era_clean,
        lighting_and_weather=str(data.get("lighting_and_weather", "natural overcast daylight")),
        zones=zones,
        achromatic_zones=sanitize_achromatic_zones(zones, achromatic),
        variants=variants,
        raw_vlm_stats=stats,
    )
    (work_dir / "scene_spec.json").write_text(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


_COLOR_TOKENS = (
    "olive-green",
    "olive",
    "sage",
    "green",
    "blue-grey",
    "grey-blue",
    "blue",
    "navy",
    "red",
    "burgundy",
    "maroon",
    "yellow",
    "ochre",
    "orange",
    "turquoise",
    "teal",
    "cream",
    "tan",
)


def _zones_for_variant(spec: SceneSpec, variant_index: int) -> tuple[list[ZoneColor], str, str]:
    """Apply variant hero overrides onto the base zone list, propagating to split sub-parts of the same hero object."""
    if not spec.variants:
        return list(spec.zones), "Primary Palette", "primary"

    v = spec.variants[min(variant_index, len(spec.variants) - 1)]
    override_by_name = {o.zone.lower().strip(): o for o in v.hero_overrides}

    sibling_propagations: list[tuple[str, set[str], str]] = []
    for z in spec.zones:
        key = z.zone.lower().strip()
        for ok, ov in override_by_name.items():
            if key == ok or ok in key or key in ok:
                words = re.findall(r"[a-z]+", key)
                if words:
                    prefix = words[0]
                    orig_colors = {tok for tok in _COLOR_TOKENS if tok in z.color_description.lower()}
                    if orig_colors:
                        sibling_propagations.append((prefix, orig_colors, ov.color_description))

    merged: list[ZoneColor] = []
    used_keys: set[str] = set()
    for z in spec.zones:
        key = z.zone.lower().strip()
        matched_key = None
        if key in override_by_name:
            matched_key = key
        else:
            for ok in override_by_name:
                if ok in key or key in ok:
                    matched_key = ok
                    break
        if matched_key:
            merged.append(override_by_name[matched_key])
            used_keys.add(matched_key)
            continue

        words = re.findall(r"[a-z]+", key)
        prefix = words[0] if words else ""
        propagated_desc: str | None = None
        for sib_prefix, orig_colors, new_desc in sibling_propagations:
            if prefix == sib_prefix and any(tok in z.color_description.lower() for tok in orig_colors):
                propagated_desc = new_desc
                break

        if propagated_desc is not None:
            merged.append(
                ZoneColor(
                    zone=z.zone,
                    location=z.location,
                    material=z.material,
                    color_description=propagated_desc,
                )
            )
        else:
            merged.append(z)

    for ok, ov in override_by_name.items():
        if ok not in used_keys:
            merged.insert(0, ov)

    return merged, v.name, v.slug


_CONFLICTING_TONE_WORDS_RE = re.compile(
    r"\b(fair|pale|white|caucasian|light[- ]skinned|blonde|blond|beige|ivory|rosy|pinkish)\b",
    flags=re.IGNORECASE,
)

_ALBEDO_SHIFT_TRIGGER_RE = re.compile(
    r"\b(black|afro|african|ebony|espresso|mahogany|dark[- ]brown|deep[- ]brown|dark[- ]skin|"
    r"charcoal|jet[- ]black|midnight|deep[- ]navy|snow[- ]white|pure[- ]white|bright[- ]white|"
    r"platinum|blonde|schwarz|dunkel)\b",
    flags=re.IGNORECASE,
)

_TRUE_ACHROMATIC_SURFACES = (
    "glass",
    "window",
    "windshield",
    "pane",
    "headlight",
    "lens",
    "tire",
    "tyre",
    "rubber",
    "snow",
    "ice",
    "frost",
    "steam",
    "smoke",
    "vapor",
    "sclera",
    "eye",
    "teeth",
    "chrome",
    "mirror",
    "interior shadow",
    "shadowed interior",
)

_STOP_NOUNS = {
    "the", "and", "with", "from", "under", "over", "near", "left", "right",
    "upper", "lower", "center", "middle", "front", "back", "behind", "side",
    "part", "area", "zone", "main", "subtle", "dark", "light", "pale", "soft",
    "faded", "slight", "natural", "muted", "surface", "texture", "sheen",
}


def sanitize_achromatic_zones(
    zones: list[ZoneColor],
    achromatic_zones: list[ZoneColor],
) -> list[ZoneColor]:
    """Keep ONLY genuine transparent/colorless physics (glass, tires, snow, steam, sclera, chrome)."""
    colored_text = " ".join(f"{z.zone} {z.color_description}".lower() for z in zones)
    colored_words = set(re.findall(r"[a-z]{4,}", colored_text)) - _STOP_NOUNS

    kept: list[ZoneColor] = []
    for a in achromatic_zones:
        az_full = f"{a.zone} {a.material} {a.color_description}".lower()
        az_name = a.zone.lower()
        if not any(term in az_full for term in _TRUE_ACHROMATIC_SURFACES):
            continue
        if any(bad in az_name for bad in ("mouth", "lip", "hand", "face", "skin", "boiler", "smokestack", "chimney", "nose", "cowcatcher")):
            continue
        part_nouns = [
            w for w in re.findall(r"[a-z]{4,}", az_name)
            if w not in _STOP_NOUNS and w not in ("locomotive", "train", "vehicle", "car", "automobile", "woman", "man", "person", "child", "building", "house")
        ]
        if part_nouns and all(pn in colored_words for pn in part_nouns) and not any(g in az_name for g in ("glass", "window", "windshield", "eye", "sclera", "smoke", "steam", "snow", "tire")):
            continue
        kept.append(a)
    return kept


def has_albedo_shift_keywords(text: str) -> bool:
    """Return True if a custom zone description explicitly requests a darker or brighter lightness/albedo."""
    return bool(_ALBEDO_SHIFT_TRIGGER_RE.search(text or ""))


def compile_edit_instruction(
    spec: SceneSpec,
    variant_index: int = 0,
    backend: str = "flux3",
    critic_feedback: str = "",
    modified_zone_indices: set[int] | None = None,
) -> tuple[str, str, str]:
    """Compile model-tailored video keyframe editing instruction with temporal color consistency directives."""
    mod_idx = modified_zone_indices or set()
    if mod_idx and variant_index == 0:
        zones = list(spec.zones)
        variant_name = "Custom Zone Palette"
        variant_slug = "custom_zones"
    else:
        zones, variant_name, variant_slug = _zones_for_variant(spec, variant_index)

    override_clauses: list[str] = []
    zone_clauses: list[str] = []
    modified_keywords: set[str] = set()

    for idx, z in enumerate(zones):
        is_mod = idx in mod_idx
        if is_mod:
            clause = f"{z.zone} ({z.location}) MUST be rendered as {z.color_description}"
            override_clauses.append(clause)
            zone_clauses.append(f"{z.zone} ({z.location}) in {z.color_description}")
            for w in re.findall(r"[a-z]{3,}", z.zone.lower()):
                modified_keywords.add(w)
            if any(k in z.zone.lower() for k in ("face", "skin", "woman", "man", "person", "child", "hand", "head")):
                modified_keywords.update({"mouth", "lips", "hand", "hands", "face", "skin", "neck"})
        else:
            clean_mat = z.material
            if modified_keywords and any(w in z.zone.lower() for w in modified_keywords):
                clean_mat = _CONFLICTING_TONE_WORDS_RE.sub("", clean_mat).strip(" ,;-")
            mat_part = f" ({clean_mat})" if clean_mat else ""
            zone_clauses.append(f"{z.zone} ({z.location}) in {z.color_description}{mat_part}")

    clean_achromatic = sanitize_achromatic_zones(zones, spec.achromatic_zones)
    neutral_clauses: list[str] = []
    for a in clean_achromatic:
        az_low = (a.zone + " " + a.color_description).lower()
        if modified_keywords:
            if "sclera" not in az_low and "eye" not in a.zone.lower():
                if any(k in a.zone.lower() for k in modified_keywords):
                    continue
        neutral_clauses.append(f"{a.zone} ({a.location}) as {a.color_description}")

    if backend == "fibo2":
        parts = [
            f"Authentic full-color cinema film frame of {spec.era_and_setting} captured in {spec.lighting_and_weather} based on <image_1>.",
            "Full scene colors and surface textures: " + "; ".join(zone_clauses) + ".",
        ]
        if override_clauses:
            parts.append(
                "Strict spatial color isolation: "
                + "; ".join(override_clauses)
                + ", keeping all other background buildings, walls, ground, and borders strictly in their own natural colors with zero spill."
            )
        if neutral_clauses:
            parts.append("Neutral and transparent surfaces show realistic natural tones: " + "; ".join(neutral_clauses) + ".")
        if critic_feedback:
            parts.append(critic_feedback)
        return " ".join(parts), variant_name, variant_slug

    parts = [
        f"Convert the monochrome motion-picture frame into an authentic full-color {spec.era_and_setting} in {spec.lighting_and_weather}, "
        "colorizing every foreground, midground, and distant background element completely with steady cinema color grading:",
    ]
    if override_clauses:
        parts.append(
            "MANDATORY SPATIALLY ISOLATED COLOR & ALBEDO OVERRIDES (apply strictly within each specified object's exact boundaries with zero color spill onto neighboring surfaces, preserving exact geometry and wrinkles): "
            + "; ".join(override_clauses)
            + "."
        )
    parts.append("; ".join(zone_clauses) + ".")
    if neutral_clauses:
        parts.append(
            "Render neutral and transparent elements cleanly without color spill: "
            + "; ".join(neutral_clauses)
            + "."
        )
    if critic_feedback:
        parts.append(critic_feedback)
    parts.append(
        "Keep every person's exact facial geometry, expression, clothing folds, moving object contours, and background structure strictly unchanged."
    )
    return " ".join(parts), variant_name, variant_slug


def upsample_prompt_flux3_pup(
    ref_padded_path: Path,
    edit_instruction: str,
    work_dir: Path,
    cancel_event: threading.Event | None = None,
) -> tuple[str, dict[str, float]]:
    """Run Black Forest Labs' official `flux-3-image-klein-pup` (Qwen3.5-9B) in an isolated subprocess."""
    pup_model = ensure_model("flux3_pup")
    pup_mmproj = ensure_model("flux3_pup_mmproj")
    prompts_json = ensure_model("flux3_pup_prompts")

    sys_prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    i2i_system = sys_prompts["i2i"]

    user_msg = (
        "Reference images follow in order (the first image).\n"
        f"User request: {edit_instruction}\n"
        "Output the caption."
    )

    caption, stats = run_llama_mtmd(
        model_path=pup_model,
        mmproj_path=pup_mmproj,
        image_path=ref_padded_path,
        user_prompt=user_msg,
        work_dir=work_dir,
        system_prompt=i2i_system,
        max_tokens=900,
        temp=0.0,
        ctx_size=8192,
        cancel_event=cancel_event,
    )
    clean_caption = " ".join(caption.split())
    return clean_caption, stats


VLM_ZONE_REFINE_SYSTEM_PROMPT = (
    "You are a master film colorist and prompt translator for a temporal OKLab luminance-locked video colorization engine. "
    "CRITICAL RULE 1 (100% OBEY USER INTENT): The user's zone edits or style directive are an ABSOLUTE COLOR COMMAND. "
    "Whether the user asks for realistic historical colors, dark skin tones, bold saturated paint, or creative/neon/cyberpunk colors, "
    "you MUST faithfully fulfill and enrich their requested colors — NEVER revert or tone them down to muted/gray/historical defaults! "
    "CRITICAL RULE 2 (IGNORE B&W GRAYNESS): The attached film frame is a black-and-white source shown ONLY for surface context. "
    "NEVER describe surfaces as gray, pale gray-white, or desaturated unless the user explicitly asked for gray. "
    "CRITICAL RULE 3 (SURFACE & LIGHT ONLY): Because 3D geometry and motion are locked to the original video, express stylized/abstract terms "
    "purely through vivid SURFACE COLORS, PIGMENTS, FINISHES, and COLORED LIGHT REFLECTIONS on the existing physical objects. Output ONLY valid JSON."
)


def refine_zones_vlm(
    image_path: Path,
    scene_spec_dict: dict[str, Any],
    modified_indices: list[int],
    work_dir: Path,
    directive: str = "",
) -> dict[str, Any]:
    """Use Qwen3-VL-4B to translate shorthand user zone edits or a style directive into precision colorist English."""
    vlm_model = ensure_model("qwen3vl_4b")
    vlm_mmproj = ensure_model("qwen3vl_4b_mmproj")

    zones_raw = list(scene_spec_dict.get("zones", []))
    if not zones_raw:
        return scene_spec_dict

    directive_clean = (directive or "").strip()
    target_set = set(i for i in modified_indices if 0 <= i < len(zones_raw))
    refine_all = bool(directive_clean) or len(target_set) == 0

    lines: list[str] = []
    for i, z in enumerate(zones_raw):
        if i in target_set:
            lines.append(
                f"{i}: [USER_EDIT_TO_TRANSLATE] surface={z.get('zone')!r} ({z.get('location')}, material={z.get('material')}) "
                f"=> USER_WANTS: {z.get('color_description')!r}"
            )
        else:
            lines.append(
                f"{i}: [UNCHANGED_CONTEXT] surface={z.get('zone')!r} ({z.get('location')}, material={z.get('material')}) "
                f"=> current: {z.get('color_description')!r}"
            )

    if directive_clean:
        scope_rule = (
            f"USER GLOBAL/TARGETED DIRECTIVE: {directive_clean!r}\n"
            "- If this directive describes an overall look/palette/mood (e.g. 'Cyberpunk Neon', 'Golden Sunset', '1955 Kodachrome'), "
            "rewrite `lighting_and_weather` AND every relevant zone in `updates` with vivid, cohesive colors matching that directive.\n"
            "- If this directive targets specific objects only (e.g. 'Auto dunkelblau, Mantel rot'), update ONLY those matching zone indices."
        )
    else:
        scope_rule = (
            f"Translate and enrich ONLY the zones marked [USER_EDIT_TO_TRANSLATE] (indices {sorted(target_set)}).\n"
            "- Every single `USER_WANTS` phrase MUST be honored with full color intensity! Never replace a user's colorful/bold request with muted gray.\n"
            "- Also update `lighting_and_weather` if the edited zones imply a new lighting atmosphere; otherwise keep `lighting_and_weather` consistent."
        )

    user_prompt = f"""Previous lighting_and_weather: {scene_spec_dict.get('lighting_and_weather', 'natural daylight')!r}

Video scene zones:
{chr(10).join(lines)}

Instruction:
{scope_rule}

Requirements for each `color_description` in `updates`:
1. 10 to 22 words of concrete, vivid ENGLISH hues, pigments, material sheen, and colored light reflections on that physical surface.
2. Express abstract or stylized themes purely through physical paint, finish, and colored light casts without inventing new 3D props.
3. NEVER output dull grey/monochrome descriptions for a user-edited zone unless the user explicitly asked for grey/black/white.

Output strictly valid JSON:
{{
  "lighting_and_weather": "updated English lighting and atmosphere matching the colors",
  "updates": [
    {{"index": 0, "color_description": "vivid English surface color and light reflection description"}}
  ]
}}
/no_think"""

    num_targets = len(zones_raw) if refine_all else max(1, len(target_set))
    tok_budget = min(1400, max(380, 140 + num_targets * 75))

    raw_out, _ = run_llama_mtmd(
        model_path=vlm_model,
        mmproj_path=vlm_mmproj,
        image_path=image_path,
        user_prompt=user_prompt,
        work_dir=work_dir,
        system_prompt=VLM_ZONE_REFINE_SYSTEM_PROMPT,
        max_tokens=tok_budget,
        temp=0.2,
        ctx_size=4096,
    )
    try:
        parsed = _extract_json_object(raw_out)
    except Exception:
        raw_out, _ = run_llama_mtmd(
            model_path=vlm_model,
            mmproj_path=vlm_mmproj,
            image_path=image_path,
            user_prompt=user_prompt,
            work_dir=work_dir,
            system_prompt=VLM_ZONE_REFINE_SYSTEM_PROMPT,
            max_tokens=tok_budget,
            temp=0.1,
            ctx_size=4096,
        )
        parsed = _extract_json_object(raw_out)

    out_spec = json.loads(json.dumps(scene_spec_dict))
    new_lighting = str(parsed.get("lighting_and_weather") or "").strip()
    if new_lighting:
        out_spec["lighting_and_weather"] = new_lighting

    allowed_indices = set(range(len(zones_raw))) if refine_all else target_set
    updated_by_name: dict[str, str] = {}

    for upd in parsed.get("updates", []):
        try:
            idx = int(upd.get("index", -1))
        except (TypeError, ValueError):
            continue
        desc = str(upd.get("color_description") or "").strip()
        if idx in allowed_indices and desc:
            out_spec["zones"][idx]["color_description"] = desc
            updated_by_name[str(out_spec["zones"][idx].get("zone", "")).lower()] = desc

    combined_color_text = " ".join([out_spec.get("lighting_and_weather", ""), *updated_by_name.values()])
    if re.search(r"\b(neon|cyberpunk|sunset|golden hour|twilight|magenta|cyan|violet)\b", combined_color_text, re.IGNORECASE):
        out_spec["achromatic_zones"] = [
            az
            for az in out_spec.get("achromatic_zones", [])
            if "shadow" not in str(az.get("zone", "")).lower()
        ]

    variants = out_spec.get("variants") or []
    if variants and updated_by_name:
        for ho in variants[0].get("hero_overrides", []):
            hname = str(ho.get("zone", "")).lower()
            if hname in updated_by_name:
                ho["color_description"] = updated_by_name[hname]

    return out_spec
