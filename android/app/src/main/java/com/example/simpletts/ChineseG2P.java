package com.example.simpletts;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Offline Chinese G2P: Hanzi / Numbers -> Pinyin (with Tone Sandhi) -> GPT-SoVITS symbols_v2 phonemes.
 *
 * Uses exact GPT-SoVITS opencpop-strict.txt + pypinyin char (26k) & phrase (45k) dictionaries
 * bundled in assets/g2p/. Completely independent of Android ICU Transliterator quirks.
 * Implements tone sandhi for 不, 一, and consecutive 3rd tones, plus Arabic number normalization.
 */
public class ChineseG2P {

    private final Map<Character, String> charPinyin = new HashMap<>(32768);
    private final Map<String, String[]> phrasePinyin = new HashMap<>(65536);
    private final Map<String, String[]> opencpop = new HashMap<>(512);
    private int maxPhraseLen = 6;

    public ChineseG2P() {
        // Empty fallback constructor
    }

    public ChineseG2P(G2PAssetLoader loader) {
        if (loader != null) {
            try {
                loadOpencpop(loader.open("opencpop_strict.tsv"));
            } catch (IOException ignored) {}
            try {
                loadCharDict(loader.open("zh_char_pinyin.tsv"));
            } catch (IOException ignored) {}
            try {
                loadPhraseDict(loader.open("zh_phrase_pinyin.tsv"));
            } catch (IOException ignored) {}
        }
    }

    private void loadOpencpop(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                int tab = line.indexOf('\t');
                if (tab <= 0) continue;
                String py = line.substring(0, tab).trim();
                String[] syms = line.substring(tab + 1).trim().split(" ");
                if (syms.length == 2) {
                    opencpop.put(py, syms);
                }
            }
        }
    }

    private void loadCharDict(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(is, StandardCharsets.UTF_8), 16384)) {
            String line;
            while ((line = br.readLine()) != null) {
                int tab = line.indexOf('\t');
                if (tab != 1) continue;
                char ch = line.charAt(0);
                String py = line.substring(2).trim();
                if (!py.isEmpty()) {
                    charPinyin.put(ch, py);
                }
            }
        }
    }

    private void loadPhraseDict(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(is, StandardCharsets.UTF_8), 32768)) {
            String line;
            while ((line = br.readLine()) != null) {
                int tab = line.indexOf('\t');
                if (tab <= 1) continue;
                String word = line.substring(0, tab);
                String[] pys = line.substring(tab + 1).trim().split(" ");
                if (pys.length == word.length()) {
                    phrasePinyin.put(word, pys);
                    if (word.length() > maxPhraseLen) maxPhraseLen = word.length();
                }
            }
        }
    }

    public int getCharDictSize() { return charPinyin.size(); }
    public int getPhraseDictSize() { return phrasePinyin.size(); }

    /**
     * Convert Chinese text to GPT-SoVITS symbols_v2 phoneme list.
     */
    public List<String> convert(String text) {
        if (text == null || text.isEmpty()) return new ArrayList<>();

        String norm = normalizeChinese(text);

        // Tokenize into syllables (char + pinyin) or punctuation markers
        List<Character> chars = new ArrayList<>(norm.length());
        List<String> pinyins = new ArrayList<>(norm.length());

        int n = norm.length();
        int i = 0;
        while (i < n) {
            char c = norm.charAt(i);
            if (isHanzi(c)) {
                // Longest-match phrase lookup
                String[] matchedPys = null;
                int matchedLen = 0;
                int limit = Math.min(maxPhraseLen, n - i);
                for (int len = limit; len >= 2; len--) {
                    String sub = norm.substring(i, i + len);
                    String[] pys = phrasePinyin.get(sub);
                    if (pys != null) {
                        matchedPys = pys;
                        matchedLen = len;
                        break;
                    }
                }
                if (matchedPys != null) {
                    for (int k = 0; k < matchedLen; k++) {
                        chars.add(norm.charAt(i + k));
                        pinyins.add(matchedPys[k]);
                    }
                    i += matchedLen;
                } else {
                    String py = charPinyin.get(c);
                    if (py != null) {
                        chars.add(c);
                        pinyins.add(py);
                    }
                    i++;
                }
            } else {
                String punct = mapPunctuation(c);
                if (punct != null) {
                    if (pinyins.isEmpty() || !punct.equals(pinyins.get(pinyins.size() - 1))) {
                        chars.add(c);
                        pinyins.add(punct);
                    }
                }
                i++;
            }
        }

        // Apply Mandarin tone sandhi (不, 一, consecutive 3rd tones)
        applyToneSandhi(chars, pinyins);

        // Map pinyin -> opencpop-strict [initial, final + tone]
        List<String> phones = new ArrayList<>(pinyins.size() * 2);
        for (String item : pinyins) {
            if (isPunctToken(item)) {
                phones.add(item);
                continue;
            }
            appendPinyinPhones(item, phones);
        }

        return phones;
    }

    private void applyToneSandhi(List<Character> chars, List<String> pinyins) {
        int n = pinyins.size();
        // 1. 不 (bu4 -> bu2 before tone 4) and 一 (yi1 -> yi2 before tone 4; yi4 before tone 1/2/3)
        for (int i = 0; i < n - 1; i++) {
            String cur = pinyins.get(i);
            String nxt = pinyins.get(i + 1);
            if (isPunctToken(cur) || isPunctToken(nxt)) continue;

            char ch = chars.get(i);
            int nextTone = getTone(nxt);
            if (ch == '不' && "bu4".equals(cur) && nextTone == 4) {
                pinyins.set(i, "bu2");
            } else if (ch == '一' && "yi1".equals(cur)) {
                // Skip ordinal (第一) or pure digit sequences
                boolean isOrdinal = (i > 0 && chars.get(i - 1) == '第');
                boolean isDigitSeq = (i > 0 && isChineseDigit(chars.get(i - 1)))
                        || (i + 1 < n && isChineseDigit(chars.get(i + 1)));
                if (!isOrdinal && !isDigitSeq) {
                    if (nextTone == 4) {
                        pinyins.set(i, "yi2");
                    } else if (nextTone >= 1 && nextTone <= 3) {
                        pinyins.set(i, "yi4");
                    }
                }
            }
        }

        // 2. Consecutive 3rd-tone sandhi (right-to-left pairwise inside clauses)
        int i = 0;
        while (i < n) {
            if (isPunctToken(pinyins.get(i)) || getTone(pinyins.get(i)) != 3) {
                i++;
                continue;
            }
            int start = i;
            while (i < n && !isPunctToken(pinyins.get(i)) && getTone(pinyins.get(i)) == 3) {
                i++;
            }
            int runLen = i - start;
            if (runLen >= 2) {
                // Change all 3rd tones in the run except the last one to tone 2
                for (int k = start; k < i - 1; k++) {
                    String py = pinyins.get(k);
                    pinyins.set(k, py.substring(0, py.length() - 1) + "2");
                }
            }
        }
    }

    private void appendPinyinPhones(String pyTone, List<String> phones) {
        if (pyTone == null || pyTone.length() < 2) return;
        char last = pyTone.charAt(pyTone.length() - 1);
        String tone;
        String base;
        if (last >= '1' && last <= '5') {
            tone = String.valueOf(last);
            base = pyTone.substring(0, pyTone.length() - 1);
        } else {
            tone = "5";
            base = pyTone;
        }

        String[] mapped = opencpop.get(base);
        if (mapped == null && base.contains("v")) {
            mapped = opencpop.get(base.replace('v', 'u'));
        }
        if (mapped != null) {
            phones.add(mapped[0]);
            phones.add(mapped[1] + tone);
        }
    }

    private static int getTone(String py) {
        if (py == null || py.isEmpty()) return 5;
        char last = py.charAt(py.length() - 1);
        return (last >= '1' && last <= '5') ? (last - '0') : 5;
    }

    private static boolean isHanzi(char c) {
        return (c >= '\u4E00' && c <= '\u9FFF')
            || (c >= '\u3400' && c <= '\u4DBF')
            || (c >= '\uF900' && c <= '\uFAFF');
    }

    private static boolean isChineseDigit(char c) {
        return "零〇一二三四五六七八九十百千万亿".indexOf(c) >= 0;
    }

    private static boolean isPunctToken(String s) {
        return s.length() == 1 && ",.!?…-".indexOf(s.charAt(0)) >= 0;
    }

    private static String mapPunctuation(char c) {
        switch (c) {
            case '，': case '、': case '：': case '；': case '·': case ',': case ':': case ';': case '/':
                return ",";
            case '。': case '.': case '\n': case '$':
                return ".";
            case '！': case '!':
                return "!";
            case '？': case '?':
                return "?";
            case '—': case '-':
                return "-";
            case '…': case '~': case '～':
                return "…";
            default:
                return null;
        }
    }

    // ==================== Chinese Text & Number Normalization ====================

    private static final String[] ZH_DIGITS = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};

    private String normalizeChinese(String text) {
        String s = text
            .replace("嗯", "恩")
            .replace("呣", "母")
            .replace("...", "…")
            .replace("……", "…");

        // Full-width digits -> ASCII digits
        StringBuilder fw = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '０' && c <= '９') fw.append((char) ('0' + (c - '０')));
            else if (c == '％') fw.append('%');
            else fw.append(c);
        }
        s = fw.toString();

        // Convert numbers, percentages, decimals, years
        StringBuilder out = new StringBuilder(s.length() + 16);
        int n = s.length();
        int i = 0;
        while (i < n) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') {
                int j = i;
                while (j < n && ((s.charAt(j) >= '0' && s.charAt(j) <= '9') || s.charAt(j) == '.')) {
                    j++;
                }
                String num = s.substring(i, j);
                // Check trailing '%'
                if (j < n && s.charAt(j) == '%') {
                    out.append("百分之").append(numberToChinese(num, false));
                    i = j + 1;
                    continue;
                }
                // Check year like 2026年
                boolean isYear = (num.length() == 4 && !num.contains(".") && j < n && s.charAt(j) == '年');
                out.append(numberToChinese(num, isYear));
                i = j;
            } else {
                out.append(c);
                i++;
            }
        }
        return out.toString();
    }

    private static String numberToChinese(String numStr, boolean digitByDigit) {
        if (numStr.contains(".")) {
            String[] parts = numStr.split("\\.", 2);
            StringBuilder sb = new StringBuilder();
            sb.append(numberToChinese(parts[0], false)).append("点");
            for (int i = 0; i < parts[1].length(); i++) {
                char d = parts[1].charAt(i);
                if (d >= '0' && d <= '9') sb.append(ZH_DIGITS[d - '0']);
            }
            return sb.toString();
        }
        if (digitByDigit || numStr.length() > 9 || (numStr.length() > 1 && numStr.charAt(0) == '0')) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < numStr.length(); i++) {
                char d = numStr.charAt(i);
                if (d >= '0' && d <= '9') sb.append(ZH_DIGITS[d - '0']);
            }
            return sb.toString();
        }
        try {
            long val = Long.parseLong(numStr);
            if (val == 0) return "零";
            return longToChinese(val);
        } catch (NumberFormatException e) {
            return "";
        }
    }

    private static String longToChinese(long val) {
        StringBuilder sb = new StringBuilder();
        long yi = val / 100000000L;
        long wan = (val % 100000000L) / 10000L;
        long rest = val % 10000L;

        if (yi > 0) {
            sb.append(sectionToChinese((int) yi, false)).append("亿");
        }
        if (wan > 0) {
            if (yi > 0 && wan < 1000) sb.append("零");
            sb.append(sectionToChinese((int) wan, yi == 0)).append("万");
        }
        if (rest > 0) {
            if ((yi > 0 || wan > 0) && rest < 1000) sb.append("零");
            sb.append(sectionToChinese((int) rest, yi == 0 && wan == 0));
        }
        return sb.toString();
    }

    private static String sectionToChinese(int v, boolean omitLeadingOneForTen) {
        int qian = v / 1000; v %= 1000;
        int bai = v / 100; v %= 100;
        int shi = v / 10; v %= 10;
        StringBuilder sb = new StringBuilder();
        boolean needZero = false;

        if (qian > 0) {
            sb.append(ZH_DIGITS[qian]).append("千");
        }
        if (bai > 0) {
            sb.append(ZH_DIGITS[bai]).append("百");
        } else if (qian > 0 && (shi > 0 || v > 0)) {
            needZero = true;
        }
        if (shi > 0) {
            if (needZero) { sb.append("零"); needZero = false; }
            if (shi == 1 && qian == 0 && bai == 0 && omitLeadingOneForTen) {
                sb.append("十");
            } else {
                sb.append(ZH_DIGITS[shi]).append("十");
            }
        } else if (bai > 0 && v > 0) {
            needZero = true;
        }
        if (v > 0) {
            if (needZero) sb.append("零");
            sb.append(ZH_DIGITS[v]);
        }
        return sb.toString();
    }
}
