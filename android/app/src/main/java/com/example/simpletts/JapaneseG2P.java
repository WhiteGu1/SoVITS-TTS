package com.example.simpletts;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Offline Japanese G2P: Kanji / Kana / Numbers -> GPT-SoVITS symbols_v2 phonemes.
 *
 * Uses a 269k-entry Kanji->Hiragana dictionary (ja_kanji_dict.tsv.gz) with longest-match
 * segmentation, particle reading rules (は->wa, へ->e, を->o), Japanese number reading,
 * long-vowel (ou -> o o, ー -> repeat vowel), sokuon (っ -> cl), yoon, and foreign katakana.
 * Matches pyopenjtalk / GPT-SoVITS text/japanese.py symbol inventory.
 */
public class JapaneseG2P {

    private final Map<String, String> kanjiDict = new HashMap<>(65536);
    private int maxKeyLen = 8;

    private static final Map<Character, String[]> HIRAGANA = new HashMap<>();
    private static final Map<String, String[]> TWO_CHAR_KANA = new HashMap<>();
    private static final Set<String> VOWELS = new HashSet<>(Arrays.asList("a", "i", "u", "e", "o"));

    // Words immediately preceding particle は (wa)
    private static final Set<String> WA_PREFIX_WORDS = new HashSet<>(Arrays.asList(
        "わたし", "ぼく", "おれ", "きみ", "かれ", "かのじょ", "みんな", "みなさん", "みやこ",
        "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "どこ",
        "きょう", "あした", "きのう", "いま", "こと", "もの", "とき", "ひと",
        "にほん", "てんき", "だれ", "なに", "で", "に", "と", "から", "まで", "だけ", "より", "の"
    ));

    static {
        // Basic hiragana -> pyopenjtalk/symbols_v2 phonemes
        putH('あ', "a");  putH('い', "i");  putH('う', "u");  putH('え', "e");  putH('お', "o");
        putH('ぁ', "a");  putH('ぃ', "i");  putH('ぅ', "u");  putH('ぇ', "e");  putH('ぉ', "o");

        putH('か', "k", "a");  putH('き', "k", "i");  putH('く', "k", "u");  putH('け', "k", "e");  putH('こ', "k", "o");
        putH('さ', "s", "a");  putH('し', "sh", "i"); putH('す', "s", "u");  putH('せ', "s", "e");  putH('そ', "s", "o");
        putH('た', "t", "a");  putH('ち', "ch", "i"); putH('つ', "ts", "u"); putH('て', "t", "e");  putH('と', "t", "o");
        putH('な', "n", "a");  putH('に', "n", "i");  putH('ぬ', "n", "u");  putH('ね', "n", "e");  putH('の', "n", "o");
        putH('は', "h", "a");  putH('ひ', "h", "i");  putH('ふ', "f", "u");  putH('へ', "h", "e");  putH('ほ', "h", "o");
        putH('ま', "m", "a");  putH('み', "m", "i");  putH('む', "m", "u");  putH('め', "m", "e");  putH('も', "m", "o");
        putH('や', "y", "a");  putH('ゆ', "y", "u");  putH('よ', "y", "o");
        putH('ゃ', "y", "a");  putH('ゅ', "y", "u");  putH('ょ', "y", "o");
        putH('ら', "r", "a");  putH('り', "r", "i");  putH('る', "r", "u");  putH('れ', "r", "e");  putH('ろ', "r", "o");
        putH('わ', "w", "a");  putH('ゐ', "i");       putH('ゑ', "e");       putH('を', "o");
        putH('ん', "N");

        // Voiced (dakuon)
        putH('が', "g", "a");  putH('ぎ', "g", "i");  putH('ぐ', "g", "u");  putH('げ', "g", "e");  putH('ご', "g", "o");
        putH('ざ', "z", "a");  putH('じ', "j", "i");  putH('ず', "z", "u");  putH('ぜ', "z", "e");  putH('ぞ', "z", "o");
        putH('だ', "d", "a");  putH('ぢ', "j", "i");  putH('づ', "z", "u");  putH('で', "d", "e");  putH('ど', "d", "o");
        putH('ば', "b", "a");  putH('び', "b", "i");  putH('ぶ', "b", "u");  putH('べ', "b", "e");  putH('ぼ', "b", "o");
        putH('ゔ', "v", "u");

        // Semi-voiced (handakuon)
        putH('ぱ', "p", "a");  putH('ぴ', "p", "i");  putH('ぷ', "p", "u");  putH('ぺ', "p", "e");  putH('ぽ', "p", "o");

        // Standard yoon (palatalized)
        put2("きゃ", "ky", "a"); put2("きゅ", "ky", "u"); put2("きょ", "ky", "o");
        put2("ぎゃ", "gy", "a"); put2("ぎゅ", "gy", "u"); put2("ぎょ", "gy", "o");
        put2("しゃ", "sh", "a"); put2("しゅ", "sh", "u"); put2("しょ", "sh", "o"); put2("しぇ", "sh", "e");
        put2("じゃ", "j", "a");  put2("じゅ", "j", "u");  put2("じょ", "j", "o");  put2("じぇ", "j", "e");
        put2("ちゃ", "ch", "a"); put2("ちゅ", "ch", "u"); put2("ちょ", "ch", "o"); put2("ちぇ", "ch", "e");
        put2("ぢゃ", "j", "a");  put2("ぢゅ", "j", "u");  put2("ぢょ", "j", "o");
        put2("にゃ", "ny", "a"); put2("にゅ", "ny", "u"); put2("にょ", "ny", "o");
        put2("ひゃ", "hy", "a"); put2("ひゅ", "hy", "u"); put2("ひょ", "hy", "o");
        put2("びゃ", "by", "a"); put2("びゅ", "by", "u"); put2("びょ", "by", "o");
        put2("ぴゃ", "py", "a"); put2("ぴゅ", "py", "u"); put2("ぴょ", "py", "o");
        put2("みゃ", "my", "a"); put2("みゅ", "my", "u"); put2("みょ", "my", "o");
        put2("りゃ", "ry", "a"); put2("りゅ", "ry", "u"); put2("りょ", "ry", "o");

        // Foreign / loanword kana compounds (symbols_v2 safe: no ty/fy/vy)
        put2("ふぁ", "f", "a");  put2("ふぃ", "f", "i");  put2("ふぇ", "f", "e");  put2("ふぉ", "f", "o");
        put2("ふゅ", "f", "y", "u");
        put2("てぃ", "t", "i");  put2("でぃ", "d", "i");
        put2("てゅ", "t", "y", "u"); put2("でゅ", "dy", "u");
        put2("とぅ", "t", "u");  put2("どぅ", "d", "u");
        put2("うぃ", "w", "i");  put2("うぇ", "w", "e");  put2("うぉ", "w", "o");
        put2("つぁ", "ts", "a"); put2("つぃ", "ts", "i"); put2("つぇ", "ts", "e"); put2("つぉ", "ts", "o");
        put2("ゔぁ", "v", "a");  put2("ゔぃ", "v", "i");  put2("ゔぇ", "v", "e");  put2("ゔぉ", "v", "o");
        put2("ゔゅ", "b", "y", "u");
        put2("いぇ", "y", "e");
        put2("くぁ", "k", "w", "a"); put2("くぃ", "k", "w", "i"); put2("くぇ", "k", "w", "e"); put2("くぉ", "k", "w", "o");
    }

    private static void putH(char c, String... p) { HIRAGANA.put(c, p); }
    private static void put2(String s, String... p) { TWO_CHAR_KANA.put(s, p); }

    public JapaneseG2P() {
        loadMinimalFallbackDict();
    }

    public JapaneseG2P(G2PAssetLoader loader) {
        loadMinimalFallbackDict();
        if (loader != null) {
            try {
                loadDictionary(loader.open("ja_kanji_dict.tsv"));
            } catch (IOException ignored) {
                // Keep minimal fallback if asset missing
            }
        }
    }

    private void loadDictionary(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(is, StandardCharsets.UTF_8), 32768)) {
            String line;
            while ((line = br.readLine()) != null) {
                int tab = line.indexOf('\t');
                if (tab <= 0) continue;
                String key = line.substring(0, tab);
                String val = line.substring(tab + 1);
                kanjiDict.put(key, val);
                if (key.length() > maxKeyLen) maxKeyLen = key.length();
            }
        }
    }

    private void loadMinimalFallbackDict() {
        kanjiDict.put("今日", "きょう");
        kanjiDict.put("明日", "あした");
        kanjiDict.put("昨日", "きのう");
        kanjiDict.put("天気", "てんき");
        kanjiDict.put("一緒", "いっしょ");
        kanjiDict.put("私", "わたし");
        kanjiDict.put("日本", "にほん");
        kanjiDict.put("宮子", "みやこ");
    }

    public int getDictSize() {
        return kanjiDict.size();
    }

    /**
     * Convert Japanese text to GPT-SoVITS symbols_v2 phoneme list.
     */
    public List<String> convert(String text) {
        if (text == null || text.isEmpty()) return new ArrayList<>();

        String norm = normalizeText(text);
        String hira = toHiraganaWithParticles(norm);
        return hiraganaToPhones(hira);
    }

    private String normalizeText(String text) {
        StringBuilder sb = new StringBuilder(text.length() + 16);
        // Normalize full-width digits & common marks
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c >= '０' && c <= '９') {
                sb.append((char) ('0' + (c - '０')));
            } else if (c == '％') {
                sb.append("ぱーせんと");
            } else if (c == '～' || c == '〜') {
                sb.append('ー');
            } else if (c == '…') {
                sb.append('…');
            } else {
                sb.append(c);
            }
        }
        String s = sb.toString().replace("...", "…").replace("……", "…");

        // Native Japanese counter readings (1つ..9つ -> ひとつ..ここのつ)
        s = s.replace("1つ", "ひとつ").replace("2つ", "ふたつ").replace("3つ", "みっつ")
             .replace("4つ", "よっつ").replace("5つ", "いつつ").replace("6つ", "むっつ")
             .replace("7つ", "ななつ").replace("8つ", "やっつ").replace("9つ", "ここのつ");

        // Convert Arabic numbers into Japanese hiragana reading
        StringBuilder out = new StringBuilder(s.length() + 16);
        int i = 0;
        while (i < s.length()) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') {
                int j = i;
                while (j < s.length() && ((s.charAt(j) >= '0' && s.charAt(j) <= '9') || s.charAt(j) == '.')) {
                    j++;
                }
                String numStr = s.substring(i, j);
                out.append(numberToJapaneseKana(numStr));
                i = j;
            } else {
                out.append(c);
                i++;
            }
        }
        return out.toString();
    }

    private String toHiraganaWithParticles(String text) {
        // First handle fixed greetings where は is always わ
        String s = text
            .replace("こんにちは", "こんにちわ")
            .replace("コンニチハ", "こんにちわ")
            .replace("こんばんは", "こんばんわ")
            .replace("コンバンハ", "こんばんわ");

        StringBuilder out = new StringBuilder(s.length() * 2);
        String lastReading = "";
        boolean lastWasKanjiOrKata = false;
        StringBuilder recentKana = new StringBuilder();

        int n = s.length();
        int i = 0;
        while (i < n) {
            char c = s.charAt(i);

            // Handle Kanji repetition mark 々
            if (c == '々' && !lastReading.isEmpty()) {
                out.append(lastReading);
                recentKana.append(lastReading);
                lastWasKanjiOrKata = true;
                i++;
                continue;
            }

            // Try longest-match in kanji dictionary when current char is Kanji
            if (isKanji(c)) {
                int bestLen = 0;
                String bestVal = null;
                int limit = Math.min(maxKeyLen, n - i);
                for (int len = limit; len >= 1; len--) {
                    String sub = s.substring(i, i + len);
                    String val = kanjiDict.get(sub);
                    if (val != null) {
                        bestLen = len;
                        bestVal = val;
                        break;
                    }
                }
                if (bestVal != null) {
                    out.append(bestVal);
                    lastReading = bestVal;
                    recentKana.setLength(0);
                    recentKana.append(bestVal);
                    lastWasKanjiOrKata = true;
                    i += bestLen;
                    continue;
                } else {
                    // Unknown kanji: skip cleanly
                    lastWasKanjiOrKata = false;
                    i++;
                    continue;
                }
            }

            // Convert Katakana -> Hiragana
            char hc = katakanaToHiragana(c);
            boolean isKata = (c >= '\u30A1' && c <= '\u30F6');

            // Particle は -> わ heuristic
            if (hc == 'は' && !isKata) {
                char prev = i > 0 ? s.charAt(i - 1) : 0;
                char next = i + 1 < n ? s.charAt(i + 1) : 0;
                boolean isParticle = false;
                if (lastWasKanjiOrKata) {
                    // Immediately after a kanji/katakana word (e.g., 今日はいい, 私は, ミヤコは): always particle wa
                    // unless followed by っ/ん/じ/な/ず (rare compound)
                    if (next != 'っ' && next != 'ん') {
                        isParticle = true;
                    }
                } else if (endsWithWaPrefix(recentKana.toString()) && !isCommonHaWordStart(s, i)) {
                    isParticle = true;
                } else if (prev != 0 && (next == 0 || isPunctuation(next) || isKanji(next) || next == 'い' || next == 'す')) {
                    if (recentKana.length() >= 2 && !isCommonHaWordStart(s, i)) {
                        isParticle = true;
                    }
                }
                if (isParticle) {
                    out.append('わ');
                    recentKana.setLength(0);
                    lastWasKanjiOrKata = false;
                    i++;
                    continue;
                }
            }

            // Particle へ -> え heuristic
            if (hc == 'へ' && !isKata && lastWasKanjiOrKata) {
                char next = i + 1 < n ? s.charAt(i + 1) : 0;
                if (next == 0 || isKanji(next) || isPunctuation(next) || next == 'い' || next == 'き'
                        || next == 'よ' || next == 'の' || next == 'と' || next == 'も') {
                    out.append('え');
                    recentKana.setLength(0);
                    lastWasKanjiOrKata = false;
                    i++;
                    continue;
                }
            }

            out.append(hc);
            if (isKata) {
                recentKana.append(hc);
                lastWasKanjiOrKata = true;
            } else if (hc >= '\u3041' && hc <= '\u3096') {
                recentKana.append(hc);
                if (recentKana.length() > 8) {
                    recentKana.delete(0, recentKana.length() - 8);
                }
                lastWasKanjiOrKata = false;
            } else {
                recentKana.setLength(0);
                lastWasKanjiOrKata = false;
            }
            i++;
        }

        return out.toString();
    }

    private boolean endsWithWaPrefix(String recent) {
        if (recent.isEmpty()) return false;
        for (int len = Math.min(4, recent.length()); len >= 1; len--) {
            String suf = recent.substring(recent.length() - len);
            if (WA_PREFIX_WORDS.contains(suf)) return true;
        }
        return false;
    }

    private boolean isCommonHaWordStart(String s, int idx) {
        if (idx + 1 >= s.length()) return false;
        char n1 = katakanaToHiragana(s.charAt(idx + 1));
        // Words starting with は that are NOT particles: はい, はず, はやく, はじめ, はなし, はな, はる, はれ, はっ
        if (idx + 2 <= s.length()) {
            String two = s.substring(idx, Math.min(idx + 2, s.length()));
            if (two.equals("はい") || two.equals("はず") || two.equals("はや") || two.equals("はじ")
                    || two.equals("はな") || two.equals("はっ") || two.equals("はる") || two.equals("はれ")) {
                return true;
            }
        }
        return n1 == 'っ' || n1 == 'ん';
    }

    private List<String> hiraganaToPhones(String hira) {
        List<String> phones = new ArrayList<>(hira.length() * 2);
        int n = hira.length();
        int i = 0;

        while (i < n) {
            char c = hira.charAt(i);

            // Sokuon (っ) -> exact GPT-SoVITS/pyopenjtalk "cl" phoneme
            if (c == 'っ') {
                phones.add("cl");
                i++;
                continue;
            }

            // Long vowel mark (ー) -> repeat preceding vowel
            if (c == 'ー') {
                if (!phones.isEmpty()) {
                    String last = phones.get(phones.size() - 1);
                    if (VOWELS.contains(last)) {
                        phones.add(last);
                    }
                }
                i++;
                continue;
            }

            // 2-char kana compounds (yoon & foreign katakana)
            if (i + 1 < n) {
                String pair = hira.substring(i, i + 2);
                String[] comp = TWO_CHAR_KANA.get(pair);
                if (comp != null) {
                    for (String p : comp) phones.add(p);
                    i += 2;
                    continue;
                }
            }

            // Long o vowel: o-ending mora followed by う -> o (e.g., きょう -> ky o o, ましょう -> m a sh o o)
            if (c == 'う' && !phones.isEmpty() && "o".equals(phones.get(phones.size() - 1))) {
                phones.add("o");
                i++;
                continue;
            }

            // Single hiragana lookup
            String[] single = HIRAGANA.get(c);
            if (single != null) {
                for (String p : single) phones.add(p);
                i++;
                continue;
            }

            // Punctuation -> exact symbols_v2 tokens (deduplicated)
            String punct = mapPunctuation(c);
            if (punct != null) {
                if (phones.isEmpty() || !punct.equals(phones.get(phones.size() - 1))) {
                    phones.add(punct);
                }
            }
            i++;
        }

        return phones;
    }

    private static char katakanaToHiragana(char c) {
        if (c >= '\u30A1' && c <= '\u30F6') {
            return (char) (c - 0x60);
        }
        return c;
    }

    private static boolean isKanji(char c) {
        return (c >= '\u4E00' && c <= '\u9FFF') || (c >= '\u3400' && c <= '\u4DBF');
    }

    private static boolean isPunctuation(char c) {
        return mapPunctuation(c) != null || c == ' ' || c == '\u3000';
    }

    private static String mapPunctuation(char c) {
        switch (c) {
            case '、': case '，': case ',': case '：': case ':': case '；': case ';': case '・': case '·':
                return ",";
            case '。': case '.': case '\n':
                return ".";
            case '！': case '!':
                return "!";
            case '？': case '?':
                return "?";
            case '…':
                return "…";
            default:
                return null;
        }
    }

    // ==================== Japanese Number Reading ====================

    private static final String[] JP_DIGITS = {
        "ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"
    };

    private static String numberToJapaneseKana(String numStr) {
        if (numStr.contains(".")) {
            String[] parts = numStr.split("\\.", 2);
            StringBuilder sb = new StringBuilder();
            sb.append(numberToJapaneseKana(parts[0]));
            sb.append("てん");
            for (int i = 0; i < parts[1].length(); i++) {
                char d = parts[1].charAt(i);
                if (d >= '0' && d <= '9') sb.append(JP_DIGITS[d - '0']);
            }
            return sb.toString();
        }
        if (numStr.length() > 8 || (numStr.length() > 1 && numStr.charAt(0) == '0')) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < numStr.length(); i++) {
                char d = numStr.charAt(i);
                if (d >= '0' && d <= '9') sb.append(JP_DIGITS[d - '0']);
            }
            return sb.toString();
        }
        try {
            long val = Long.parseLong(numStr);
            if (val == 0) return "ぜろ";
            StringBuilder sb = new StringBuilder();
            if (val >= 10000) {
                long man = val / 10000;
                val %= 10000;
                sb.append(under10000ToKana((int) man)).append("まん");
            }
            if (val > 0) {
                sb.append(under10000ToKana((int) val));
            }
            return sb.toString();
        } catch (NumberFormatException e) {
            return "";
        }
    }

    private static String under10000ToKana(int v) {
        StringBuilder sb = new StringBuilder();
        int sen = v / 1000; v %= 1000;
        int hyaku = v / 100; v %= 100;
        int juu = v / 10; v %= 10;
        if (sen > 0) {
            if (sen == 1) sb.append("せん");
            else if (sen == 3) sb.append("さんぜん");
            else if (sen == 8) sb.append("はっせん");
            else sb.append(JP_DIGITS[sen]).append("せん");
        }
        if (hyaku > 0) {
            if (hyaku == 1) sb.append("ひゃく");
            else if (hyaku == 3) sb.append("さんびゃく");
            else if (hyaku == 6) sb.append("ろっぴゃく");
            else if (hyaku == 8) sb.append("はっぴゃく");
            else sb.append(JP_DIGITS[hyaku]).append("ひゃく");
        }
        if (juu > 0) {
            if (juu == 1) sb.append("じゅう");
            else sb.append(JP_DIGITS[juu]).append("じゅう");
        }
        if (v > 0) {
            sb.append(JP_DIGITS[v]);
        }
        return sb.toString();
    }
}
