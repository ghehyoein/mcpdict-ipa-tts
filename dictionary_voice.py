import json
import re

from mcpdict import MULTI, readings
from prosody import TONE_DIGITS, literal_word_forms, split_readings, word_forms
from render import join_clips, save


def table_readings(table, raw, tones):
    try:
        items = list(readings(table, raw, tones))
    except (ValueError, KeyError, IndexError):
        items = []
    if table in MULTI or table == "廣韻" or any(item.segment for item in items):
        return items
    for part in split_readings(raw):
        if part == raw:
            continue
        try:
            items.extend(readings(table, part, tones))
        except (ValueError, KeyError, IndexError):
            continue
    return items


def pronunciations(request):
    table = request["table"]
    tones = json.loads(request["tones"] or "{}")
    preferred = request.get("preferred") or ""

    def selected(forms):
        return dict.fromkeys(forms) if preferred and request.get("oncePerReading") is True else forms

    for raw in re.split(r"[\t\r\n、]", request["ipa"]):
        raw = re.sub(r"\s*/\s*", "/", raw.strip().replace("／", "/"))
        if not raw:
            continue
        if table:
            items = table_readings(table, raw, tones)
            matched = [item for item in items if item.original == preferred]
            if preferred and not matched and len(items) > 1:
                choices = word_forms(preferred)
                matched = [item for item in items if item.segment and item.ipa in choices]
            yield from selected(item.ipa for item in (matched or items) if item.segment and not item.silent)
        else:
            forms = literal_word_forms(raw, tones)
            if forms:
                choices = word_forms(preferred)
                yield from selected([form for form in forms if form in choices] or forms)
                continue
            value = raw.translate(TONE_DIGITS)
            value = re.sub(r"[⓪①-⑨꜀-꜇]|[陰陽]?[平上去入]|[-=?*]$", "", value)
            value = value.strip("/[] ").replace(" · ", " ")
            if tones:
                def contour(match):
                    mapping = tones.get(match[0])
                    return mapping[0] if mapping and re.fullmatch("[0-6]+", mapping[0]) else ""
                value = re.sub(r"[0-9]+[a-z]?", contour, value)
            forms = word_forms(value)
            yield from selected([preferred] if preferred in forms else forms)


async def synthesize(reader, request_json):
    request = json.loads(request_json)
    clips = []
    for text in pronunciations(request):
        if not text or len(text) > 100:
            continue
        try:
            clip = await reader.synth(text)
        except (ValueError, KeyError, IndexError):
            continue
        if not clip.any():
            continue
        clips.append(clip)
    if not clips:
        raise ValueError("No supported pronunciation")
    save('/speech.wav', join_clips(clips))
    return False
