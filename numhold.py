"""Number-aware turn hold: don't end the caller's turn while they are giving a number.

Sits in front of any end-of-turn decision (silence timer, Pipecat Smart Turn,
LiveKit's turn detector). When that decision says "the caller has finished",
ask `number_in_progress(transcript_so_far)`. If it says hold, keep listening
until either the caller speaks again or `MAX_HOLD_S` of silence has passed.

It works on the transcript, so it needs no audio model and adds no latency to
turns that have nothing to do with numbers.
"""
import re
import unicodedata

MAX_HOLD_S = 2.0

# Lead-ins that announce a number, and how many digits that kind of number has.
# A tuple means any of these lengths is a complete answer.
CUES = [
    (r"(mobile|phone|contact|whatsapp|cell)( number| no)?|मोबाइल|फ़ोन|फोन|फ़ोन नंबर", (10, 11, 12)),
    (r"pin ?code|pin|पिन ?कोड|पिनकोड|पिन", (6,)),
    (r"otp|o t p|ओटीपी|one time password", (4, 6)),
    (r"aadhaar|aadhar|आधार", (12,)),
    (r"uan|u a n|pran|p r a n|prn|यूएएन|यूएन|प्रान", (12,)),
    (r"ifsc", (11,)),
    # Generic: "number", "id", "account" with no known length. Treat 10 digits as the
    # shortest plausible complete answer.
    (r"number|no|id|i d|account|tracking|application|reference|order|नंबर|नम्बर|आईडी|खाता|कोड|code", (10,)),
]
FILLER = r"(is|it's|its|hai|है|ka|का|ki|की|ke|के|my|mera|मेरा|meri|मेरी|the|was|:|-)"

DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "छे": "6", "चे": "6", "सात": "7", "आठ": "8", "नौ": "9",
}
# Hinglish: Hindi digits in Latin letters, and English digits in Devanagari. Many of these
# are ordinary words too ("do" is also "give", "एट" also "at"), so one of them on its own
# only counts right after a lead-in or the agent's question.
HINGLISH_DIGITS = {
    "shunya": "0", "sunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "chhah": "6", "cheh": "6", "chah": "6", "che": "6",
    "saat": "7", "aath": "8", "nau": "9",
    "वन": "1", "टू": "2", "थ्री": "3", "फोर": "4", "फाइव": "5", "फाईव": "5", "सिक्स": "6",
    "सेवन": "7", "एट": "8", "ऐट": "8", "नाइन": "9", "नाईन": "9",
}
DIGIT_WORDS.update(HINGLISH_DIGITS)
REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}
# Numbers read in groups: "ninety eight four zero", "eight crore forty seven ...".
TEENS = {"ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
         "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19"}
TENS = {"twenty": "2", "thirty": "3", "forty": "4", "fourty": "4", "fifty": "5", "sixty": "6",
        "seventy": "7", "eighty": "8", "ninety": "9"}
# English groups in Devanagari: "नाइंटी एट फोर ज़ीरो".
TEENS.update({"टेन": "10", "इलेवन": "11", "ट्वेल्व": "12", "थर्टीन": "13", "फोर्टीन": "14", "फॉर्टीन": "14",
              "फिफ्टीन": "15", "सिक्सटीन": "16", "सिक्स्टीन": "16", "सेवनटीन": "17", "सेवेंटीन": "17",
              "एटीन": "18", "एइटीन": "18", "नाइनटीन": "19", "नाइंटीन": "19", "नाइन्टीन": "19"})
TENS.update({"ट्वेंटी": "2", "ट्वेन्टी": "2", "थर्टी": "3", "फोर्टी": "4", "फॉर्टी": "4", "फिफ्टी": "5",
             "सिक्सटी": "6", "सिक्स्टी": "6", "सेवंटी": "7", "सेवेंटी": "7", "सेवनटी": "7", "सेवेन्टी": "7",
             "एटी": "8", "एट्टी": "8", "एइटी": "8", "नाइंटी": "9", "नाइन्टी": "9", "नाइनटी": "9", "नाईंटी": "9"})
# Hindi has its own word for every number from 10 to 99, so "अट्ठानवे" is already both
# digits of 98. One row per ten; "/" separates spellings that `_fold` doesn't bring together.
# "saath" (60) is left out in Latin letters: it is far more often "with", or 7 misspelled.
HINDI_GROUPS = """
दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस/उन्तीस
तीस इकतीस/इकत्तीस बत्तीस तैंतीस/तेंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस/उन्तालीस/उनचालीस
चालीस इकतालीस बयालीस/बियालीस तैंतालीस/तेतालीस चौवालीस/चवालीस पैंतालीस छियालीस/छयालीस सैंतालीस अड़तालीस उनचास/उनपचास
पचास इक्यावन बावन तिरपन/तिरेपन चौवन/चौअन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ/तिरेसठ चौंसठ पैंसठ छियासठ/छाछठ सड़सठ/सरसठ अड़सठ उनहत्तर
सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी/उन्यासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी
नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे
"""
LATIN_GROUPS = """
das/dus gyarah/gyara barah terah chaudah pandrah/pandra solah satrah atharah/athara unnis
bis ikkis bais teis chaubis pachis chabbis sattais atthais untis/unatis
tis ikattis/iktis battis taintis/tentis/tetis chauntis/chautis paintis chattis saintis adtis/artis untalis/unchalis
chalis iktalis bayalis taintalis/tetalis chauvalis/chavalis paintalis chiyalis saintalis adtalis/artalis unchas
pachas ikyavan bavan tirpan chauvan pachpan chappan sattavan atthavan unsath
- iksath basath tirsath chausath/chaunsath painsath chiyasath sadsath/sarsath adsath/arsath unhattar
sattar ikhattar bahattar tihattar chauhattar pachhattar chihattar satahattar/sathattar athhattar unasi/unyasi
assi ikyasi bayasi tirasi chaurasi pachasi chiyasi sattasi atthasi navasi
nabbe ikyanve banve tiranve chauranve pachanve/panchanve chiyanve sattanve atthanve ninyanve
"""


def _fold(word):
    """Bring the usual spellings of a Hindi number word together: "अट्ठानवे", "अठानबे" -> "अठानवे"."""
    if word[:1].isascii():
        for a, b in (("aa", "a"), ("ee", "i"), ("w", "v"), ("chh", "ch"), ("tth", "th"), ("tt", "th")):
            word = word.replace(a, b)
        word = re.sub(r"(.)\1", r"\1", word)
        return re.sub(r"an(a?[vb]e?|[vb]e)$", "anve", word)
    word = re.sub("[\u0901\u0902\u093c]|न\u094d(?=[क-णत-धप-भस])", "", word)  # पैंतीस / पैतीस, पन्द्रह / पंद्रह
    word = re.sub("ट\u094dठ|ठ\u094dठ", "ठ", word)
    word = re.sub("(.)\u094d\\1", r"\1", word)
    return re.sub("ानबे$", "ानवे", word).replace("ाई", "ाइ").replace("ेई", "ेइ")


GROUPS = {_fold(w): str(n) for table in (HINDI_GROUPS, LATIN_GROUPS)
          for n, words in enumerate(table.split(), 10) for w in words.split("/") if w != "-"}
# Scale words inside a number. They add no digits of their own, so counting skips them;
# a count that comes out short only makes the rule hold a little longer.
SCALE = {"hundred", "thousand", "lakh", "lac", "lakhs", "crore", "crores",
         "सौ", "हज़ार", "हजार", "लाख", "करोड़", "करोड",
         "sau", "hazar", "hazaar", "hajar", "karod"}
DEV = str.maketrans("०१२३४५६७८९", "0123456789")


def _tokens(text):
    text = text.lower().translate(DEV).replace("।", " ")
    # speech-to-text writes the nukta or leaves it out ("फ़ोर", "फोर"): read both the same way
    text = unicodedata.normalize("NFC", text).replace("\u093c", "")
    text = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text)
    return re.findall(r"[\wऀ-ॣ०-ॿ']+|[:\-]", text)


def _trailing_digits(tokens, scale=True):
    """Digits at the end of the transcript, and the index where they start."""
    digits, i, unit_next = "", len(tokens), False
    while i > 0:
        t = tokens[i - 1]
        unit = False
        if t.isdigit():
            digits = t + digits
        elif t in DIGIT_WORDS:
            digits = DIGIT_WORDS[t] + digits
            unit = digits[0] != "0"
        elif _group(t):
            digits = _group(t) + digits
        elif t in TENS:
            # "forty seven" is two digits; "forty" on its own is "40"
            digits = TENS[t] + ("" if unit_next else "0") + digits
        elif t in REPEAT and digits:
            digits = digits[0] * (REPEAT[t] - 1) + digits
        elif scale and t in SCALE and digits and i > 1 and _is_number_word(tokens[i - 2]):
            pass
        else:
            break
        unit_next = unit
        i -= 1
    return digits, i


def _group(t):
    """The two digits of a word like "eighteen" or "अट्ठानवे", or None."""
    return TEENS.get(t) or GROUPS.get(_fold(t))


def _is_number_word(t):
    return t.isdigit() or t in DIGIT_WORDS or t in TENS or _group(t) is not None


def _lone_hinglish(tokens, start, announced):
    """True if the "number" is a single word that is more likely an ordinary one."""
    run = tokens[start:]
    if run[-1] == "do":
        # "apna number do" asks for a number, even right after a lead-in; "what does one do"
        return len(run) == 1 or (len(run) == 2 and not announced)
    return len(run) == 1 and run[0] in HINGLISH_DIGITS and not announced


def _cue_before(tokens, end):
    """The expected lengths for the lead-in just before position `end`, if there is one."""
    j = end
    while j > 0 and re.fullmatch(FILLER, tokens[j - 1]):
        j -= 1
    tail = " ".join(tokens[max(0, j - 3):j])
    for pattern, lengths in CUES:
        if re.search(rf"(^|\s)({pattern})$", tail):
            return lengths
    return None


def _asked_for(question):
    """The expected lengths if the agent's last question asked for a number, else None."""
    q = " ".join(_tokens(question))
    for pattern, lengths in CUES:
        if re.search(rf"(^|\s)({pattern})(\s|$)", q):
            return lengths
    return None


def number_in_progress(text, asked=""):
    """(hold, reason) for the transcript the agent has at the moment the caller paused.

    `asked` is the agent's last question. On a real call the agent usually says
    "what's your mobile number?" and the caller answers with digits alone, so the
    lead-in that tells us how long the number should be is in the question.
    """
    tokens = _tokens(text)
    if not tokens:
        return False, ""
    digits, start = _trailing_digits(tokens)
    if not digits:
        lengths = _cue_before(tokens, len(tokens))
        return (True, "lead-in, no digits yet") if lengths else (False, "")
    lengths = _cue_before(tokens, start)
    if _lone_hinglish(tokens, start, lengths or (asked and _asked_for(asked))):
        return False, ""
    if lengths is None and asked:
        lengths = _asked_for(asked)
        if lengths and len(digits) < min(lengths):
            return True, f"{len(digits)} of {min(lengths)}+ digits (agent asked for it)"
    if lengths is None and start < len(tokens):
        # with no lead-in, "six hundred seven" may be an amount: count only the digits
        # after the last scale word, as before scale words were read
        plain, plain_start = _trailing_digits(tokens, scale=False)
        if plain_start != start:
            digits, start = plain, plain_start
            lengths = _cue_before(tokens, start)
    if lengths is None:
        if not (tokens[-1].isdigit() or tokens[-1] in DIGIT_WORDS):
            # "I am twenty": a number said as a word, with nothing announcing it, is
            # an age or an amount, not the start of a digit-by-digit number
            return False, ""
        # Digits with no lead-in: hold only while it is too short to be any common number.
        return (len(digits) < 4, "short digit run, no lead-in") if len(digits) < 4 else (False, "")
    if len(digits) < min(lengths):
        return True, f"{len(digits)} of {min(lengths)}+ digits"
    return False, ""


def digits_at_end(text):
    """The digits the transcript ends with: "मेरा नंबर अस्सी उनतीस साठ" -> "802960". "" if none.

    Give these to the LLM along with the words. Models read number pairs well but
    miscount them ("I heard six digits" after all ten).
    """
    return _trailing_digits(_tokens(text), scale=False)[0]


if __name__ == "__main__":
    for s in ["my phone number is", "my phone number is 98400", "my phone number is 9840012345",
              "pin code six zero zero", "pin code 600041", "otp is 4471", "मेरा मोबाइल नंबर नौ आठ चार",
              "mera number nau aath chaar", "मेरा नंबर नाइन एट फोर", "apna number do",
              "मेरा नंबर अट्ठानवे चालीस", "mera number attanve chalis", "नंबर नाइंटी एट फोर", "main pachis saal ka",
              "can you help me", "I want 2 tickets", "tracking id double nine five seven"]:
        print(f"{s!r:45} -> {number_in_progress(s)}")
