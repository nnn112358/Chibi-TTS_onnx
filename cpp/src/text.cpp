// Author: @nnn112358
// Chibi-TTS_ncnn の同名ファイルのコピー。onnxruntime 版でもそのまま使う。
// 文字処理。chibi_text.py（chibi-tts / chibi-yomi からの抜き出し）を C++ に写したもの。表は make_tables.py が作る。
#include "chibi/chibi.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

#include "tables.h"

namespace chibi {
namespace {

template <size_t N> bool in(const Range (&table)[N], char32_t c) {
    auto it = std::upper_bound(table, table + N, c, [](char32_t v, const Range &r) { return v < r.a; });
    return it != table && c <= it[-1].b;
}
template <size_t N> bool in(const char32_t (&set)[N], char32_t c) { return c && std::find(set, set + N - 1, c) != set + N - 1; }
bool digit(char32_t c) { return c >= '0' && c <= '9'; }
bool alnum(const std::u32string &s) { return std::any_of(s.begin(), s.end(), [](char32_t c) { return in(ALNUM, c); }); }

std::u32string strip(const std::u32string &s) {      // 半角の空白だけ
    size_t a = s.find_first_not_of(U' ');
    return a == s.npos ? U"" : s.substr(a, s.find_last_not_of(U' ') - a + 1);
}

int combining(char32_t c) {
    if (c < 0x300) return 0;
    for (const Pair &p : COMBINING)
        if (c >= p.a && c <= p.b) return p.c;
    return 0;
}

char32_t compose(char32_t a, char32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176) return 0xAC00 + ((a - 0x1100) * 21 + b - 0x1161) * 28;      // ハングル
    if (a >= 0xAC00 && a < 0xD7A4 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3) return a + b - 0x11A7;
    auto it = std::lower_bound(std::begin(COMPOSE), std::end(COMPOSE), std::make_pair((uint32_t)a, (uint32_t)b),
                               [](const Pair &p, const std::pair<uint32_t, uint32_t> &k) { return std::make_pair(p.a, p.b) < k; });
    return it != std::end(COMPOSE) && it->a == a && it->b == b ? it->c : 0;
}

const Phones *kana(char32_t a, char32_t b) {
    auto it = std::lower_bound(std::begin(KANA), std::end(KANA), std::make_pair((uint32_t)a, (uint32_t)b),
                               [](const Phones &p, const std::pair<uint32_t, uint32_t> &k) { return std::make_pair(p.a, p.b) < k; });
    return it != std::end(KANA) && it->a == a && it->b == b ? it : nullptr;
}
const Phones *kana_pair(const std::u32string &s, size_t i) { return i + 1 < s.size() && in(SMALL, s[i + 1]) ? kana(s[i], s[i + 1]) : nullptr; }

struct Mora { uint8_t p, q; };      // 音素 1 つか 2 つ（q = 0 は 1 つ）
int vowel(Mora m) { return is_vowel(m.q) ? m.q : is_vowel(m.p) ? m.p : 0; }

std::vector<Mora> moras_of(const std::u32string &text) {
    std::vector<Mora> out;
    for (size_t i = 0; i < text.size(); i++) {
        if (const Phones *k = kana_pair(text, i)) {
            out.push_back({k->p, k->q});
            i++;
        } else if (text[i] == U'ー') {      // 前の母音を繰り返す（ンー は ン をもう 1 つ）
            if (!out.empty() && out.back().p == SYM_NN && !out.back().q) {
                out.push_back({SYM_NN, 0});
                continue;
            }
            int last = 0;
            for (size_t j = out.size(); j-- > 0 && !last;) last = vowel(out[j]);
            if (!last) throw std::invalid_argument("ー の前に母音が無い");
            out.push_back({(uint8_t)last, 0});
        } else if (const Phones *k = kana(text[i], 0)) {
            out.push_back({k->p, k->q});
        } else {
            throw std::invalid_argument("かなではない: " + encode(text.substr(i, 1)));
        }
    }
    return out;
}

}  // namespace

const char *symbol_name(int id) { return SYMBOLS[id]; }
bool is_phone(int id) { return id >= SYM_FIRST_PHONE; }
bool is_vowel(int id) { return id >= SYM_FIRST_VOWEL && id <= SYM_LAST_VOWEL; }
bool is_edge(int id) { return id == SYM_BOS || id == SYM_EOS; }

std::u32string decode(const std::string &s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i];
        int n = c < 0x80 ? 1 : c >> 5 == 6 ? 2 : c >> 4 == 14 ? 3 : c >> 3 == 30 ? 4 : 0;
        char32_t v = n == 1 ? c : n ? c & (0xFF >> (n + 1)) : 0;
        bool ok = n && i + n <= s.size();
        for (int j = 1; ok && j < n; j++) {
            ok = (s[i + j] & 0xC0) == 0x80;
            v = v << 6 | (s[i + j] & 0x3F);
        }
        out += ok ? v : U'\uFFFD';
        i += ok ? n : 1;
    }
    return out;
}

std::string encode(const std::u32string &text) {
    std::string out;
    for (char32_t c : text) {
        if (c < 0x80) {
            out += (char)c;
            continue;
        }
        int n = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
        out += (char)((0xF80 >> n & 0xFF) | c >> 6 * n);
        while (n--) out += (char)(0x80 | (c >> 6 * n & 0x3F));
    }
    return out;
}

std::u32string normalize(const std::u32string &text) {
    std::u32string d;
    for (char32_t c : text) {
        if (c >= 0xAC00 && c < 0xD7A4) {
            int s = c - 0xAC00;
            d += (char32_t)(0x1100 + s / 588);
            d += (char32_t)(0x1161 + s % 588 / 28);
            if (s % 28) d += (char32_t)(0x11A7 + s % 28);
            continue;
        }
        auto it = std::lower_bound(std::begin(KD), std::end(KD), c, [](const Decomposition &x, char32_t v) { return x.c < v; });
        if (it != std::end(KD) && it->c == c)
            for (uint32_t i = 0; i < it->n; i++) d += (char32_t)KD_POOL[it->at + i];
        else
            d += c;
    }
    for (size_t i = 0; i < d.size();) {      // 結合文字の並べ替え
        size_t j = i;
        while (j < d.size() && combining(d[j])) j++;
        std::stable_sort(d.begin() + i, d.begin() + j, [](char32_t a, char32_t b) { return combining(a) < combining(b); });
        i = j + 1;
    }
    std::u32string out;
    size_t starter = std::u32string::npos;
    int last = 0;
    for (char32_t c : d) {
        int k = combining(c);
        if (starter != out.npos && (last < k || out.size() == starter + 1)) {
            if (char32_t made = compose(out[starter], c)) {
                out[starter] = made;
                continue;
            }
        }
        if (!k) starter = out.size();
        last = k;
        out += c;
    }
    return out;
}

std::u32string finished(const std::u32string &text) {
    size_t n = text.size();
    while (n && in(JS_SPACE, text[n - 1])) n--;
    if (!n) return text;
    size_t m = n;
    while (m && in(CLOSING, text[m - 1])) m--;
    char32_t c = m ? text[m - 1] : 0;
    return in(ENDS, c) || c == U'、' || c == U'，' || c == U',' ? text : text.substr(0, n) + U"。";
}

std::vector<std::u32string> sentences(const std::u32string &text) {
    std::vector<std::u32string> parts, merged;
    for (size_t a = 0; a <= text.size();) {
        size_t b = std::min(text.find_first_of(U"\r\n", a), text.size());
        std::u32string line;
        for (size_t i = a; i < b; i++) {
            if (!in(JS_SPACE, text[i])) line += text[i];
            else if (i == a || !in(JS_SPACE, text[i - 1])) line += U' ';
        }
        line = strip(line);
        std::u32string current;
        int depth = 0;
        bool ended = false;
        for (size_t i = 0; i < line.size(); i++) {
            char32_t c = line[i];
            if (ended && (in(CLOSING, c) || in(ENDS, c))) {
                parts.back() += c;
                continue;
            }
            ended = false;
            current += c;
            bool point = c == U'．' && i > 0 && i + 1 < line.size() && in(DECIMAL, line[i - 1]) && in(DECIMAL, line[i + 1]);
            if (in(OPENING, c)) {
                depth++;
            } else if (in(CLOSING, c) && depth) {
                depth--;
            } else if (in(ENDS, c) && !depth && !point) {
                parts.push_back(current);
                current.clear();
                ended = true;
            }
        }
        if (!strip(current).empty()) parts.push_back(current);
        a = b + 1;
    }
    for (auto &p : parts) {
        if (!merged.empty() && !alnum(p)) merged.back() += p;
        else merged.push_back(p);
    }
    std::vector<std::u32string> out;
    for (auto &p : merged)
        if (alnum(p)) out.push_back(strip(p));
    return out;
}

std::vector<std::u32string> shorter(const std::u32string &text) {
    std::vector<std::u32string> out(1);
    for (size_t i = 0; i < text.size(); i++) {
        out.back() += text[i];
        if (in(CLAUSE, text[i]) && i + 1 < text.size()) out.emplace_back();
    }
    if (out.size() > 1) return out;
    if (text.size() < 2) return {};
    size_t half = (text.size() + 1) / 2;
    return {text.substr(0, half), text.substr(half)};
}

std::vector<std::u32string> split_moras(const std::u32string &text) {
    std::vector<std::u32string> out;
    for (size_t i = 0; i < text.size(); i += out.back().size()) out.push_back(text.substr(i, kana_pair(text, i) ? 2 : 1));
    return out;
}

void Words::load(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("開けない: " + path);
    data_.assign(std::istreambuf_iterator<char>(f), {});
    data_.erase(std::remove(data_.begin(), data_.end(), '\r'), data_.end());
    for (size_t a = data_.find('\n') + 1; a < data_.size();) {      // 1 行目は見出し
        size_t tab = data_.find('\t', a), end = data_.find('\n', a);
        if (end == data_.npos) end = data_.size(), data_ += '\n';
        longest_ = std::max(longest_, 1 + (int)std::count(data_.begin() + a, data_.begin() + tab, ' '));
        data_[tab] = data_[end] = 0;
        at_.push_back(a);
        a = end + 1;
    }
    std::sort(at_.begin(), at_.end(), [&](uint32_t a, uint32_t b) { return std::strcmp(&data_[a], &data_[b]) < 0; });
}

const char *Words::find(const std::string &key) const {
    auto it = std::lower_bound(at_.begin(), at_.end(), key, [&](uint32_t a, const std::string &k) { return std::strcmp(&data_[a], k.c_str()) < 0; });
    return it != at_.end() && key == &data_[*it] ? &data_[*it] + key.size() + 1 : nullptr;
}

std::u32string Words::substitute(const std::u32string &text) const {
    std::vector<std::pair<size_t, size_t>> runs;      // ASCII だけの文字の並び
    for (size_t i = 0; i < text.size(); i++) {
        if (!in(LETTER, text[i])) continue;
        size_t j = i;
        bool ascii = true;
        for (; j < text.size() && in(LETTER, text[j]); j++) ascii &= text[j] < 0x80;
        if (ascii) runs.push_back({i, j});
        i = j;
    }
    std::u32string out;
    size_t pos = 0;
    for (size_t i = 0; i < runs.size();) {
        auto [a, b] = runs[i];
        const Unit *unit = nullptr;      // 数字のすぐ後（空白 1 つまで可）の単位
        size_t start = a;
        if (b >= text.size() || !digit(text[b])) {
            std::string name = encode(text.substr(a, b - a));
            for (const Unit &u : UNITS)
                if (name == u.name) unit = &u;
        }
        if (unit) {
            if (a > 0 && digit(text[a - 1])) start = a;
            else if (a > 1 && text[a - 1] == U' ' && digit(text[a - 2])) start = a - 1;
            else unit = nullptr;
        }
        if (unit) {
            out += text.substr(pos, start - pos) + unit->reading;
            pos = b;
            i++;
            continue;
        }
        size_t taken = 0;
        for (size_t n = std::min<size_t>(longest_, runs.size() - i); n && !taken; n--) {
            std::string key;
            bool joined = true;
            for (size_t j = i; j < i + n; j++) {
                if (j > i) {
                    joined &= strip(text.substr(runs[j - 1].second, runs[j].first - runs[j - 1].second)).empty();
                    key += ' ';
                }
                for (size_t k = runs[j].first; k < runs[j].second; k++) key += (char)(text[k] >= 'A' && text[k] <= 'Z' ? text[k] + 32 : text[k]);
            }
            const char *reading = joined ? find(key) : nullptr;
            if (!reading) continue;
            out += text.substr(pos, a - pos) + decode(reading);
            pos = runs[i + n - 1].second;
            taken = n;
        }
        i += std::max<size_t>(taken, 1);
    }
    return out + text.substr(pos);
}

Layer1 layer1(const std::u32string &text, const std::u32string &reading, const std::vector<bool> &long_vowel) {
    struct Item { Mora mora; bool high, falls; char32_t after; };
    std::vector<Item> items;
    std::u32string phrase;
    for (size_t i = 0; i <= reading.size(); i++) {
        char32_t c = i < reading.size() ? reading[i] : 0;
        if (c && c != U'/' && c != U'_') {
            if (c != U'？') phrase += c;
            continue;
        }
        std::u32string plain = phrase;
        plain.erase(std::remove(plain.begin(), plain.end(), U'\''), plain.end());
        if (!plain.empty()) {
            auto these = moras_of(plain);
            size_t n = these.size(), at = phrase.find(U'\'');
            size_t nucleus = at != phrase.npos && at > 0 ? moras_of(phrase.substr(0, at)).size() : n;
            if (nucleus >= n) nucleus = 0;
            for (size_t j = 0; j < n; j++) items.push_back({these[j], nucleus == 1 ? j == 0 : j > 0 && (nucleus == 0 || j < nucleus), false, 0});
            items.back().falls = phrase.back() == U'\'';
            items.back().after = c;
        }
        phrase.clear();
    }
    if (items.empty()) throw NothingToRead("読むかなが無い");
    if (items.size() != long_vowel.size()) throw std::invalid_argument("長音の数とモーラの数が違う");
    items.back().after = 0;
    Layer1 out{{SYM_BOS}, {0}};
    auto push = [&](int symbol, int pitch) {
        out.symbols.push_back(symbol);
        out.pitch.push_back(pitch);
    };
    for (size_t j = 0; j < items.size(); j++) {
        Item &x = items[j];
        if (j && long_vowel[j] && !x.mora.q) {      // オウ・エイ を長音で言う
            int before = vowel(items[j - 1].mora);
            if ((before == SYM_O_ && x.mora.p == SYM_U_) || (before == SYM_E_ && x.mora.p == SYM_I_)) x.mora.p = before;
        }
        bool last = x.after || j + 1 == items.size();
        int pitch = x.falls ? 3 : !x.high ? 1 : !last && !items[j + 1].high ? 3 : 2;
        push(x.mora.p, pitch);
        if (x.mora.q) push(x.mora.q, pitch);
        if (x.after) push(x.after == U'/' ? SYM_SP : SYM_PAUSE, 0);
    }
    size_t end = text.size();
    while (end && in(PY_SPACE, text[end - 1])) end--;
    size_t begin = 0;
    while (begin < end && in(PY_SPACE, text[begin])) begin++;
    bool question = false, exclaim = false, other = false;      // 最後の語より後ろの記号
    for (size_t i = end; i > begin && !in(ALNUM, text[i - 1]) && text[i - 1] != U'_'; i--) {
        question |= text[i - 1] == U'?';
        exclaim |= text[i - 1] == U'!';
        other |= !in(PY_SPACE, text[i - 1]);
    }
    if (other) push(question ? SYM_QUESTION : exclaim ? SYM_EXCLAIM : SYM_PAUSE, 0);
    push(SYM_EOS, 0);
    return out;
}

std::vector<uint8_t> devoice(const Layer1 &x) {
    auto has = [](uint64_t set, int id) { return set >> id & 1; };
    struct M { int first = 0, last = 0, end = 0, pitch = 0, after = 0; };      // 頭の子音（最初と最後）、モーラを閉じる記号の位置
    std::vector<M> moras;
    std::vector<uint8_t> out = x.symbols;
    M open;
    for (size_t i = 0; i < out.size(); i++) {
        int s = out[i];
        if (s == SYM_SP || s == SYM_PAUSE || s == SYM_QUESTION || s == SYM_EXCLAIM || s == SYM_EOS) {
            if (!moras.empty() && (!moras.back().after || moras.back().after == SYM_SP)) moras.back().after = s;
        } else if ((s >= SYM_FIRST_VOWEL && s <= SYM_LAST_DEVOICED) || s == SYM_NN || s == SYM_CL) {
            open.end = i;
            open.pitch = x.pitch[i];
            moras.push_back(open);
            open = M();
        } else if (is_phone(s)) {
            if (!open.first) open.first = s;
            open.last = s;
        }
    }
    auto final = [](const M &m) { return m.after && m.after != SYM_SP; };
    auto candidate = [&](const M &m) { return (out[m.end] == SYM_I_ || out[m.end] == SYM_U_) && m.last && has(VOICELESS, m.last); };
    auto can_go = [&](size_t k) {
        const M &m = moras[k];
        if (final(m) || k + 1 == moras.size()) return m.last == SYM_S_ && out[m.end] == SYM_U_;
        const M &next = moras[k + 1];
        return m.pitch != 3 && x.symbols[next.end] != SYM_CL && next.first && has(VOICELESS, next.first);
    };
    std::vector<bool> done(moras.size());
    for (size_t k = 0; k < moras.size(); k++) {
        if (!candidate(moras[k]) || (k && done[k - 1]) || !can_go(k)) continue;
        if (k + 1 < moras.size() && !final(moras[k]) && has(FRICATIVE, moras[k + 1].first) && candidate(moras[k + 1]) && can_go(k + 1)) k++;
        done[k] = true;
    }
    for (size_t k = 0; k < moras.size(); k++)
        if (done[k]) out[moras[k].end] += SYM_FIRST_DEVOICED - SYM_FIRST_VOWEL;
    return out;
}

}  // namespace chibi
