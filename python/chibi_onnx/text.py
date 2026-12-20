# Author: @nnn112358
"""chibi-yomi / chibi-tts の推論用テキスト処理（標準ライブラリのみ）。

以下の 2 ファイルから推論に必要な処理のみを抜粋・統合（Apache License 2.0, simulacra-inc）:
  - chibi-yomi: src/chibi_yomi/text.py（正規化、辞書置換、かな → 音素・ピッチ）
  - chibi-tts:  src/chibi_tts/text.py（文分割、母音無声化）
"""
import re
import unicodedata

# ---------------------------------------------------------------- 音素記号表・無声化
LOW, HIGH, FALL = 1, 2, 3
PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
PUNCTUATION = ("_", "?", "!")
VOWELS = ("a", "i", "u", "e", "o")
DEVOICED = ("A", "I", "U", "E", "O")
CONSONANTS = (
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v",
    "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy",
    "kw", "gw",
)
PHONES = VOWELS + DEVOICED + CONSONANTS
SYMBOLS = (PAD, BOS, EOS, SP, UNK) + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}

PHONE_SET = frozenset(PHONES)
VOWEL_SET = frozenset(VOWELS)
MORA_END = VOWEL_SET | frozenset(DEVOICED) | {"N", "cl"}
VOICELESS_ONSETS = frozenset(("k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw"))
FRICATIVES = frozenset(("s", "sh", "h", "f", "hy", "fy"))
FINAL = ("_", "?", "!", EOS)


def _group_moras(symbols: list[str], stress: list[int]) -> list[list]:
    """音素列を [頭子音列, 末尾 index, ピッチ, 直後の境界記号] のモーラ単位にまとめる。"""
    moras: list[list] = []
    onset: list[str] = []
    for i, sym in enumerate(symbols):
        if sym in (SP, *PUNCTUATION, EOS):
            if moras and moras[-1][3] in ("", SP):
                moras[-1][3] = sym
            continue
        if sym in MORA_END:
            moras.append([onset, i, stress[i], ""])
            onset = []
        elif sym in PHONE_SET:
            onset.append(sym)
    return moras


def devoice(symbols: list[str], stress: list[int]) -> tuple[str, ...]:
    """無声子音に挟まれた狭母音 i/u を規則（devoice-v2）で無声化（I/U）する。"""
    moras = _group_moras(symbols, stress)
    out = list(symbols)
    devoiced = [False] * len(moras)

    def is_candidate(mora: list) -> bool:
        onset, end = mora[0], mora[1]
        return out[end] in ("i", "u") and bool(onset) and onset[-1] in VOICELESS_ONSETS

    def can_devoice(k: int) -> bool:
        onset, end, pitch, after = moras[k]
        if after in FINAL or k + 1 == len(moras):
            return onset[-1] == "s" and out[end] == "u"
        nxt = moras[k + 1]
        return pitch != FALL and symbols[nxt[1]] != "cl" and bool(nxt[0]) and nxt[0][0] in VOICELESS_ONSETS

    k = 0
    while k < len(moras):
        if not is_candidate(moras[k]) or (k and devoiced[k - 1]) or not can_devoice(k):
            k += 1
            continue
        nxt = moras[k + 1] if k + 1 < len(moras) else None
        if (
            nxt is not None
            and moras[k][3] not in FINAL
            and nxt[0][0] in FRICATIVES
            and is_candidate(nxt)
            and can_devoice(k + 1)
        ):
            devoiced[k + 1] = True
            k += 2
            continue
        devoiced[k] = True
        k += 1

    for (_, end, _, _), flag in zip(moras, devoiced):
        if flag:
            out[end] = out[end].upper()
    return tuple(out)


# ---------------------------------------------------------------- 文の分割・終端補完
_JS_SPACE = "\t\n\x0b\x0c\r \xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_SPACE = re.compile(f"[{_JS_SPACE}]+")
_TEXT_END = re.compile(f"[{_JS_SPACE}]+$")
_CLAUSE_END = re.compile(r"(?<=[、，,；;：:])")
_ENDS = "。．！？!?…"
_OPENING = "「『（(【〈《“‘"
_CLOSING = "」』）)】〉》\"'”’"


def _is_decimal_point(chars: list[str], i: int) -> bool:
    return chars[i] == "．" and 0 < i < len(chars) - 1 and chars[i - 1].isdecimal() and chars[i + 1].isdecimal()


def sentences(text: str) -> list[str]:
    """テキストを句点・感嘆符・改行で文に分割する（括弧内の区切りは保持）。"""
    parts: list[str] = []
    for line in re.split(r"[\r\n]+", text):
        chars = list(_SPACE.sub(" ", line).strip(" "))
        current = ""
        depth = 0
        ended = False
        for i, ch in enumerate(chars):
            if ended and (ch in _CLOSING or ch in _ENDS):
                parts[-1] += ch
                continue
            ended = False
            current += ch
            if ch in _OPENING:
                depth += 1
            elif ch in _CLOSING and depth:
                depth -= 1
            elif ch in _ENDS and not depth and not _is_decimal_point(chars, i):
                parts.append(current)
                current = ""
                ended = True
        if current.strip(" "):
            parts.append(current)

    merged: list[str] = []
    for part in parts:
        if merged and not any(ch.isalnum() for ch in part):
            merged[-1] += part
        else:
            merged.append(part)
    return [part.strip(" ") for part in merged if any(ch.isalnum() for ch in part)]


def finished(text: str) -> str:
    """文末に区切り記号がなければ読了用の「。」を補う。"""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    has_mark = body.rstrip(_CLOSING)[-1:] in tuple(_ENDS + "、，,")
    return text if has_mark else body + "。"


def shorter(text: str) -> list[str]:
    """長すぎる文を読点等で分割する（読点がなければ中央で 2 分割）。"""
    pieces = [piece for piece in _CLAUSE_END.split(text) if piece]
    if len(pieces) > 1:
        return pieces
    if len(text) < 2:
        return []
    half = (len(text) + 1) // 2
    return [text[:half], text[half:]]


# ---------------------------------------------------------------- 正規化・英単語/単位置換
_LETTERS = re.compile(r"[A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ\u0300-\u036f]+")
_DIGITS = frozenset("0123456789")
UNITS = {
    "ft": "フィート", "yd": "ヤード", "oz": "オンス", "lb": "ポンド", "lbs": "ポンド", "kL": "キロリットル",
    "ms": "ミリ秒", "sec": "秒", "min": "分", "mph": "マイル毎時",
    "kV": "キロボルト", "mA": "ミリアンペア", "Wh": "ワットアワー", "mAh": "ミリアンペアアワー", "mH": "ミリヘンリー",
    "kPa": "キロパスカル", "MPa": "メガパスカル", "GPa": "ギガパスカル", "atm": "気圧", "bar": "バール",
    "kB": "キロバイト", "bps": "ビーピーエス", "kbps": "キロビーピーエス", "Mbps": "メガビーピーエス", "Gbps": "ギガビーピーエス",
    "kJ": "キロジュール", "MJ": "メガジュール", "cal": "カロリー",
    "eV": "エレクトロンボルト", "keV": "キロエレクトロンボルト", "MeV": "メガエレクトロンボルト",
    "GeV": "ギガエレクトロンボルト", "TeV": "テラエレクトロンボルト",
    "Da": "ダルトン", "kDa": "キロダルトン", "lx": "ルクス", "lm": "ルーメン", "px": "ピクセル", "pt": "ポイント",
    "Gy": "グレイ", "mGy": "ミリグレイ", "Sv": "シーベルト", "mSv": "ミリシーベルト", "Bq": "ベクレル",
    "kBq": "キロベクレル", "kN": "キロニュートン",
}


class NothingToRead(ValueError):
    """読み上げ可能なかなを含まない文（記号・絵文字のみ等）。"""


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _match_unit(text: str, start: int, end: int) -> tuple[int, str] | None:
    reading = UNITS.get(text[start:end])
    if reading is None or text[end : end + 1] in _DIGITS:
        return None
    if text[start - 1 : start] in _DIGITS:
        return start, reading
    if text[start - 1 : start] == " " and text[start - 2 : start - 1] in _DIGITS:
        return start - 1, reading
    return None


def _match_dictionary(text: str, runs: list[tuple[int, int]], words: dict[str, str], max_words: int) -> tuple[int, str] | None:
    for n in range(min(max_words, len(runs)), 0, -1):
        if any(text[runs[j][1] : runs[j + 1][0]].strip(" ") for j in range(n - 1)):
            continue
        key = " ".join(text[s:e] for s, e in runs[:n]).lower()
        if key in words:
            return n, words[key]
    return None


def substitute(text: str, words: dict[str, str]) -> str:
    """数字直後の単位と辞書登録済みの英単語・フレーズをかなへ置換する。"""
    runs = [m.span() for m in _LETTERS.finditer(text) if m.group().isascii()]
    max_words = max((key.count(" ") + 1 for key in words), default=1)
    out: list[str] = []
    pos = 0
    i = 0
    while i < len(runs):
        start, end = runs[i]
        unit = _match_unit(text, start, end)
        if unit is not None:
            out.extend((text[pos : unit[0]], unit[1]))
            pos = end
            i += 1
            continue
        found = _match_dictionary(text, runs[i:], words, max_words)
        if found is not None:
            out.extend((text[pos:start], found[1]))
            pos = runs[i + found[0] - 1][1]
            i += found[0]
            continue
        i += 1
    return "".join(out) + text[pos:]


# ---------------------------------------------------------------- かな → モーラ・音素・ピッチ
_SMALL = frozenset("ァィゥェォャュョヮ")
_ONE_MORA = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "k a", "キ": "k i", "ク": "k u", "ケ": "k e", "コ": "k o",
    "ガ": "g a", "ギ": "g i", "グ": "g u", "ゲ": "g e", "ゴ": "g o",
    "サ": "s a", "シ": "sh i", "ス": "s u", "セ": "s e", "ソ": "s o",
    "ザ": "z a", "ジ": "j i", "ズ": "z u", "ゼ": "z e", "ゾ": "z o",
    "タ": "t a", "チ": "ch i", "ツ": "ts u", "テ": "t e", "ト": "t o",
    "ダ": "d a", "ヂ": "j i", "ヅ": "z u", "デ": "d e", "ド": "d o",
    "ナ": "n a", "ニ": "n i", "ヌ": "n u", "ネ": "n e", "ノ": "n o",
    "ハ": "h a", "ヒ": "h i", "フ": "f u", "ヘ": "h e", "ホ": "h o",
    "バ": "b a", "ビ": "b i", "ブ": "b u", "ベ": "b e", "ボ": "b o",
    "パ": "p a", "ピ": "p i", "プ": "p u", "ペ": "p e", "ポ": "p o",
    "マ": "m a", "ミ": "m i", "ム": "m u", "メ": "m e", "モ": "m o",
    "ヤ": "y a", "ユ": "y u", "ヨ": "y o",
    "ラ": "r a", "リ": "r i", "ル": "r u", "レ": "r e", "ロ": "r o",
    "ワ": "w a", "ヰ": "i", "ヱ": "e", "ヲ": "o", "ン": "N", "ッ": "cl", "ヴ": "v u",
    "ヷ": "v a", "ヸ": "v i", "ヹ": "v e", "ヺ": "v o",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o", "ャ": "y a", "ュ": "y u", "ョ": "y o", "ヮ": "w a",
}
_TWO_MORA = {
    head + small: f"{cons} {vowel}"
    for head, cons in [
        ("キ", "ky"), ("ギ", "gy"), ("シ", "sh"), ("ジ", "j"), ("チ", "ch"), ("ニ", "ny"),
        ("ヒ", "hy"), ("ビ", "by"), ("ピ", "py"), ("ミ", "my"), ("リ", "ry"), ("ヂ", "j"),
    ]
    for small, vowel in [("ャ", "a"), ("ュ", "u"), ("ョ", "o"), ("ェ", "e")]
} | {
    "ファ": "f a", "フィ": "f i", "フェ": "f e", "フォ": "f o", "フュ": "fy u", "フャ": "fy a", "フョ": "fy o",
    "ティ": "t i", "ディ": "d i", "トゥ": "t u", "ドゥ": "d u", "テュ": "ty u", "デュ": "dy u",
    "テャ": "ty a", "テョ": "ty o", "デャ": "dy a", "デョ": "dy o",
    "ウィ": "w i", "ウェ": "w e", "ウォ": "w o",
    "ヴァ": "v a", "ヴィ": "v i", "ヴェ": "v e", "ヴォ": "v o",
    "ツァ": "ts a", "ツィ": "ts i", "ツェ": "ts e", "ツォ": "ts o",
    "スィ": "s i", "ズィ": "z i", "イェ": "y e",
    "クァ": "kw a", "クィ": "kw i", "クェ": "kw e", "クォ": "kw o", "クヮ": "kw a",
    "グァ": "gw a", "グィ": "gw i", "グェ": "gw e", "グォ": "gw o", "グヮ": "gw a",
}


def split_moras(kana: str) -> list[str]:
    """カタカナ文字列をモーラ単位に分割する。"""
    out: list[str] = []
    i = 0
    while i < len(kana):
        pair = kana[i : i + 2]
        if len(pair) == 2 and pair[1] in _SMALL and pair in _TWO_MORA:
            out.append(pair)
            i += 2
        else:
            out.append(kana[i])
            i += 1
    return out


def _kana_to_moras(kana: str) -> list[tuple[str, ...]]:
    """カタカナ文字列 → 各モーラの音素タプル列。"""
    out: list[tuple[str, ...]] = []
    i = 0
    while i < len(kana):
        pair = kana[i : i + 2]
        if len(pair) == 2 and pair[1] in _SMALL and pair in _TWO_MORA:
            out.append(tuple(_TWO_MORA[pair].split()))
            i += 2
            continue

        ch = kana[i]
        if ch == "ー":
            if out and out[-1] == ("N",):
                out.append(("N",))
            else:
                last = next((p for m in reversed(out) for p in reversed(m) if p in VOWELS), None)
                if last is None:
                    raise ValueError("直前に母音のない長音記号です")
                out.append((last,))
        elif ch in _ONE_MORA:
            out.append(tuple(_ONE_MORA[ch].split()))
        else:
            raise ValueError(f"かな以外の文字が含まれています: {ch}")
        i += 1
    return out


def _last_vowel(mora: tuple[str, ...]) -> str | None:
    return next((p for p in reversed(mora) if p in VOWELS), None)


def assemble(moras: list[str], falls: list[int], bounds: list[int], boundaries: list[str]) -> str:
    """モーラ列と下がり目・境界予測からアクセント記号付き読み文字列を組み立てる。"""
    out: list[str] = []
    for j, mora in enumerate(moras):
        out.append(mora)
        if falls[j]:
            out.append("'")
        if j + 1 < len(moras) and bounds[j]:
            out.append(boundaries[bounds[j]])
    return "".join(out)


def _split_phrases(tokens: str) -> list[tuple[str, str]]:
    phrases: list[tuple[str, str]] = []
    current = ""
    for ch in tokens:
        if ch in "/_":
            phrases.append((current, ch))
            current = ""
        elif ch != "？":
            current += ch
    phrases.append((current, ""))
    return phrases


def _trailing_punctuation(text: str) -> str:
    trailing = ""
    for ch in reversed(text.strip()):
        if ch.isalnum() or ch == "_":
            break
        trailing = ch + trailing
    if "?" in trailing:
        return "?"
    if "!" in trailing:
        return "!"
    return "_" if trailing.strip() else ""


def layer1(text: str, tokens: str, long_vowels: list[bool]) -> tuple[list[str], list[int]]:
    """元テキスト・アクセント付き読み・長音フラグ → (音素記号列, 東京式ピッチ列)。"""
    moras: list[tuple[str, ...]] = []
    high: list[bool] = []
    breaks: list[str | None] = []
    falls_at_end: list[bool] = []

    for phrase, sep in _split_phrases(tokens):
        plain = phrase.replace("'", "")
        if not plain:
            continue
        these = _kana_to_moras(plain)
        n = len(these)
        accent_pos = phrase.find("'")
        nucleus = len(_kana_to_moras(phrase[:accent_pos])) if accent_pos > 0 else n
        if nucleus >= n:
            nucleus = 0

        for j in range(n):
            high.append(j == 0 if nucleus == 1 else j > 0 and (nucleus == 0 or j < nucleus))
            breaks.append(None)
            falls_at_end.append(False)
        moras.extend(these)
        if phrase.endswith("'"):
            falls_at_end[-1] = True
        if sep:
            breaks[-1] = sep

    if not moras:
        raise NothingToRead("nothing to read")
    if len(long_vowels) != len(moras):
        raise ValueError(f"長音フラグ数({len(long_vowels)})とモーラ数({len(moras)})が一致しません")
    breaks[-1] = None

    spoken: list[tuple[str, ...]] = []
    for j, mora in enumerate(moras):
        if spoken:
            before = _last_vowel(spoken[-1])
            if len(mora) == 1 and (before, mora[0]) in (("o", "u"), ("e", "i")) and long_vowels[j]:
                mora = (before,)
        spoken.append(mora)

    symbols = [BOS]
    pitch = [0]
    for j, mora in enumerate(spoken):
        is_last = breaks[j] is not None or j + 1 == len(spoken)
        level = LOW if not high[j] else (FALL if not is_last and not high[j + 1] else HIGH)
        if falls_at_end[j]:
            level = FALL
        for phone in mora:
            symbols.append(phone)
            pitch.append(level)
        if breaks[j]:
            symbols.append(SP if breaks[j] == "/" else "_")
            pitch.append(0)

    final = _trailing_punctuation(text)
    if final:
        symbols.append(final)
        pitch.append(0)
    symbols.append(EOS)
    pitch.append(0)
    return symbols, pitch
