import json
import re
import numpy as np

from mcpdict import readings
from prosody import TONE_DIGITS, literal_word_forms, word_forms
from render import save


def pronunciations(request):
    table = request["table"]
    tones = json.loads(request["tones"] or "{}")
    for raw in re.split(r"\t|\n| / (?![^()（）]*[)）])|、", request["ipa"]):
        raw = raw.strip()
        if not raw:
            continue
        if table:
            try:
                items = list(readings(table, raw, tones))
            except (ValueError, KeyError, IndexError):
                continue
            preferred = request["preferred"]
            matched = [item for item in items if item.original == preferred]
            if preferred and not matched and len(items) > 1:
                choices = word_forms(preferred)
                matched = [item for item in items if item.segment and item.ipa in choices]
            for item in matched or items:
                if item.segment and not item.silent:
                    yield item.ipa
                    if table in {"廣韻", "中唐", "中原音韻"}:
                        break
        else:
            forms = literal_word_forms(raw, tones)
            if forms:
                preferred = word_forms(request.get("preferred") or "")
                yield from ([form for form in forms if form in preferred] or forms)
                continue
            value = raw.translate(TONE_DIGITS)
            value = re.sub(r"[⓪①-⑨꜀-꜇]|[陰陽]?[平上去入]|[-=?*]$", "", value)
            value = value.strip("/[] ").replace(" · ", " ")
            if tones:
                def contour(match):
                    mapping = tones.get(match[0])
                    return mapping[0] if mapping and re.fullmatch("[0-6]+", mapping[0]) else ""
                value = re.sub(r"[0-9]+[a-z]?", contour, value)
            yield re.sub(r"(?<=[0-6])(?=[^0-9\s/.,-])", " ", value)


async def synthesize(reader, request_json):
    request = json.loads(request_json)
    clips = []
    length = 0
    for text in pronunciations(request):
        if not text or len(text) > 100:
            continue
        try:
            clip = await reader.synth(text)
        except (ValueError, KeyError, IndexError):
            continue
        if not clip.any():
            continue
        if clips:
            clips.append(np.zeros(1600, dtype="f4"))
        clips.append(clip)
        length += len(clip)
        if length >= 160000:
            break
    if not clips:
        raise ValueError("No supported pronunciation")
    save('/speech.wav', np.concatenate(clips))
    return False
