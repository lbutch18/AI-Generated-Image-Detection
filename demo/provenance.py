"""Inspect original JPEG/PNG bytes for AI-related provenance."""

import json
import re
from dataclasses import dataclass
from io import BytesIO

import c2pa
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

AI_GENERATED = "AI generation declared"
AI_EDITED = "AI editing declared"
SOURCE_TYPE = "{http://iptc.org/std/Iptc4xmpExt/2008-02-29/}DigitalSourceType"
CREATOR_TOOL = "{http://ns.adobe.com/xap/1.0/}CreatorTool"
SOURCE_PREFIX = "cv.iptc.org/newscodes/digitalsourcetype/"
AI_EDIT_TYPES = {"compositeWithTrainedAlgorithmicMedia", "compositedWithTrainedAlgorithmicMedia"}
AI_SOFTWARE = re.compile(
    r"\b(?:midjourney|dall[- .·]?e|stable diffusion|sdxl|comfyui|automatic1111|adobe firefly|gpt[- ]image|ideogram)\b",
    re.I,
)


@dataclass(frozen=True)
class Claim:
    label: str
    tool: str = ""


@dataclass(frozen=True)
class Credentials:
    state: str
    claims: tuple[Claim, ...] = ()
    issuer: str = ""


def short_text(value):
    """Keep file-supplied labels short and remove nonprintable characters."""
    if not isinstance(value, str):
        return ""
    return " ".join("".join(c for c in value[:240] if c.isprintable()).split())[:120]


def source_type(value):
    if isinstance(value, str):
        for scheme in ("https://", "http://"):
            prefix = scheme + SOURCE_PREFIX
            if value.startswith(prefix):
                return value[len(prefix):]
    return ""


def signed_claims(manifest):
    claims = []
    for assertion in manifest.get("assertions", []):
        if assertion.get("label") not in {"c2pa.actions", "c2pa.actions.v2"}:
            continue
        for action in assertion.get("data", {}).get("actions", []):
            kind = source_type(action.get("digitalSourceType"))
            operation = action.get("action")
            if operation == "c2pa.created" and kind == "trainedAlgorithmicMedia":
                label = AI_GENERATED
            elif kind in AI_EDIT_TYPES or (
                operation in {"c2pa.edited", "c2pa.placed"} and kind == "trainedAlgorithmicMedia"
            ):
                label = AI_EDITED
            else:
                continue
            agent = action.get("softwareAgent")
            if isinstance(agent, dict):
                agent = agent.get("name")
            claims.append(Claim(label, short_text(agent)))
    return tuple(dict.fromkeys(claims))


def inspect_credentials(payload, mime_type):
    """Use the SDK trust anchors and validate embedded credentials offline."""
    settings = {"verify": {
        "verify_after_reading": True,
        "verify_trust": True,
        "remote_manifest_fetch": False,
        "ocsp_fetch": False,
    }}
    try:
        with (
            c2pa.Context.from_dict(settings) as context,
            c2pa.Reader(mime_type, BytesIO(payload), context=context) as reader,
        ):
            store = json.loads(reader.json())
    except c2pa.C2paError.ManifestNotFound:
        return Credentials("absent")
    except c2pa.C2paError:
        return Credentials("unavailable")

    manifest = store.get("manifests", {}).get(store.get("active_manifest"))
    if not manifest:
        return Credentials("unavailable")
    state = (store.get("validation_state") or "").lower()
    if state not in {"trusted", "valid"}:
        return Credentials("invalid" if state == "invalid" else "unavailable")
    issuer = short_text((manifest.get("signature_info") or {}).get("issuer"))
    return Credentials(state, signed_claims(manifest), issuer)


def unsigned_hints(image):
    """Read narrow, explicit clues without displaying prompts or raw metadata."""
    hints = []
    software_tags = [image.info.get("Software"), image.info.get("Generator"), image.getexif().get(305)]
    xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    if isinstance(xmp, (bytes, str)) and len(xmp) <= 262_144:
        try:
            root = ElementTree.fromstring(xmp)
            for element in root.iter():
                software_tags.append(element.get(CREATOR_TOOL))
                if element.tag == CREATOR_TOOL:
                    software_tags.append(element.text)
                value = element.get(SOURCE_TYPE)
                if element.tag == SOURCE_TYPE:
                    value = element.text or element.get(
                        "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
                    )
                kind = source_type(value)
                if kind == "trainedAlgorithmicMedia":
                    hints.append(AI_GENERATED)
                elif kind in AI_EDIT_TYPES:
                    hints.append(AI_EDITED)
        except (ElementTree.ParseError, DefusedXmlException, ValueError):
            pass

    for software in software_tags:
        name = short_text(software)
        if AI_SOFTWARE.search(name):
            hints.append(name)
    parameters = image.info.get("parameters")
    if isinstance(parameters, str):
        for line in parameters[-8192:].splitlines():
            if line.startswith("Steps: ") and ", Sampler: " in line and ", Seed: " in line:
                model = re.search(r"(?:^|, )Model: ([^,\r\n]+)", line)
                model_name = short_text(model.group(1)) if model else ""
                hints.append(f"Stable Diffusion settings (model: {model_name})" if model_name else "Stable Diffusion settings")
                break
    return tuple(dict.fromkeys(hints))
