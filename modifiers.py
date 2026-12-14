import unicodedata

from certain import VOWELS

FRICATION = dict(zip("ᶹᵝᶽᶨᶾᵛᶻᶠˣ", "ʋβʑʝʒvzfx", strict=True))
NASALS = dict(zip("ⁿᵑᵐ", "nŋm", strict=True))
GLIDES = dict(zip("ᵘⁱᶦʸᵃᵄᵉᵓᵅᶷᶶᶟᵒᵋᶺ", "uiɪyaɐeɔɑʊʉɜoɛʌ", strict=True))
RELEASES = dict(zip("ᵇᵈᶢᵍᵗˡ", "bdɡɡtl", strict=True))
AFFRICATES = {"tθ", "tç", "dɮ", "ɡɣ", "ɢʁ"}
ALIASES = str.maketrans(
    {
        "ʦ": "ts",
        "ʣ": "dz",
        "ʨ": "tɕ",
        "ʥ": "dʑ",
        "ǳ": "dz",
        "ɂ": "ʔ",
        "ʚ": "ɞ",
        "ǝ": "ə",
        "ә": "ə",
        "͜": "͡",
    }
)
SYLLABIC = "vʋβɭɹɻʑʐzʒɫȵɳɱɲrlmnŋ"


def register(reader):
    extra = {}

    def add(key, phone, **action):
        key = unicodedata.normalize("NFD", key)
        if key not in reader.keys:
            reader.keys[key] = key
            extra[key] = dict(phone=phone, **action)

    for key, ph in GLIDES.items():
        add(key, ph, length=0.3)
    for key, ph in (FRICATION | NASALS | RELEASES).items():
        add(key, ph, reduced=True)
    for ph in SYLLABIC:
        for mark in ("̩", "̍"):
            for rounded in ("", "ʷ"):
                key = ph + mark + rounded
                if ph in "ɹɻɫ" and not rounded:
                    reader.keys.pop(key, None)
                add(key, ph, syllabic=True, rounded=bool(rounded))
    for ph in ("ɹ", "ɻ"):
        for ending in ("̍", "̩", "̍ʷ", "̩ʷ"):
            add(ph + "̠" + ending, ph + "̠", syllabic=True, rounded=ending.endswith("ʷ"))
    for ph in VOWELS:
        add(ph + "̑", ph, length=0.4)
        for mark in ("̠", "̞", "̝", "̈", "̜", "̽", "̟", "̃", "̤", "̰"):
            if ph in "ᴇɿʅʮʯ":
                if mark in "̠̈̃":
                    add(ph + mark, ph, adjustment=mark)
            else:
                add(ph + mark, ph + mark)
        for marks in ("̠̃", "̞̃", "̝̃", "̃ˠ", "̜̃"):
            if ph not in "ᴇɿʅʮʯ":
                add(ph + marks, ph + marks)
    for ph in ("ɿ", "ʅ"):
        add(ph + "˗", ph, adjustment="̠")
    for ph in ("s", "z", "t", "d", "n"):
        add(ph + "̻", ph, adjustment="̻")
    for ph in ("p", "t", "k", "b", "d", "ɡ", "q", "β"):
        add(ph + "̚", ph, unreleased=True)
    for ph in (*"tdkpbɡʈʔȡzsʂʃɕθɸβfvxhɦɲŋmnlɾ", "ɾ̥", "z̥", "k̘"):
        add(ph + "ʰ", ph, asp=True)
        add(ph + "ʱ", ph, breathy=True)
    for ph in AFFRICATES | {
        "ts",
        "dz",
        "tʃ",
        "dʒ",
        "tɕ",
        "dʑ",
        "tʂ",
        "dʐ",
        "tɬ",
        "pf",
        "kx",
        "qχ",
        "ʈʂ",
        "ȶɕ",
        "ȡʑ",
    }:
        for suffix in ("", "ʰ", "ʱ"):
            for tie in ("", "͡"):
                add(
                    ph[0] + tie + ph[1] + suffix,
                    ph,
                    asp=suffix == "ʰ",
                    breathy=suffix == "ʱ",
                )
    for cluster in ("kw", "kv", "kʋ", "tj", "tɹ", "tr"):
        add(cluster + "ʰ", cluster[-1], prefix=cluster[0], asp=True)
    for ph in ("ts", "dz"):
        for tie in ("", "͡"):
            for suffix in ("", "ʰ"):
                add(
                    ph[0] + tie + ph[1] + "̻" + suffix,
                    ph,
                    adjustment="̻",
                    asp=bool(suffix),
                )
    for ph in ("m͡b", "n͡d", "ŋ͡ɡ", "ŋ͡g", "ŋ͡m"):
        add(ph, ph[-1], prefix=ph[0])
    for ph in ("ɤ͡ʊ", "ɑ͡ɔ"):
        add(ph, ph[0], offglide=ph[-1])
    for ph in ("n", "m", "ŋ", "l", "ɲ"):
        add("ˀ" + ph + "̩", ph, pre=True, syllabic=True)
    for ph in VOWELS:
        add("ˀ" + ph, ph, pre=True)
    add("ᶤ̞", "ɨ̞", length=0.30)
    add("ᶠʰ", "f", reduced=True, asp=True)
    add("ⱼ", "j", reduced=True)
    add("ᵿ", "ʊ̈")
    add("u̟˔", "u̟̝")
    for ph in ("i", "y"):
        add(ph + "̻", ph, adjustment="̻")
    add("ˀ", "ʔ", reduced=True)
    add("ɹ̆", "ɹ", length=0.55)
    add("ɡ̊", "ɡ̥")
    add("ɹ̠ʷ", "ɹ̠ʷ")
    add("ŋ̩̊", "ŋ̥", syllabic=True)
    add("ŋ̇", "ŋ", syllabic=True)
    add("ʀ̥", "ʀ̥")
    add("ʔʷˤ", "ʔʷˤ")
    for ph in "kpts":
        add(ph + "͈", ph, adjustment="͈", length=1.35)
    for ph in "mn":
        add(ph + "̇", ph, syllabic=True)
    for ph in "ptkmn":
        add(ph + "̤", ph, breathy=True)
    for ph in VOWELS:
        add(ph + "ʰ", ph, asp=True)
    add("m̤̍", "m", syllabic=True, breathy=True)
    add("ʰ", "h", reduced=True)
    add("ʱ", "ɦ", reduced=True)
    add("ʳ", "r", reduced=True)
    add("ᵣ", "r", reduced=True)
    add("ₔ", "ə", length=0.3)
    add("ə͊", "ə", adjustment="͊")
    add("y̩", "y")
    add("tsʰ̃", "ts", asp=True, adjustment="̃")
    add("a̱", "a̠")
    return extra


def actions_for(reader, phones):
    actions = [
        reader.extra.get(k) or reader.history.get(k) or reader.gestures.get(k, {}) for k in phones
    ]
    for i, key in enumerate(phones):
        if not i or not actions[i].get("reduced"):
            continue
        previous = actions[i - 1]
        base = previous.get("phone", phones[i - 1])
        if key in FRICATION and (base[0] in VOWELS or previous.get("syllabic")):
            actions[i - 1] = dict(previous, friction=FRICATION[key])
            actions[i] = dict(actions[i], attached=True)
        elif key == "ⁿ" and base == "l" and i + 1 < len(phones):
            actions[i - 1] = dict(previous, adjustment="̃")
            actions[i] = dict(actions[i], attached=True)
    return actions
