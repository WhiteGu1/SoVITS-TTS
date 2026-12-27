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
 * Unified multilingual text frontend for GPT-SoVITS Android.
 *
 * Responsibilities:
 *  1. Split long input paragraphs into natural sentences (<= 55 chars) for low-latency streaming
 *     and stable T2S autoregressive decoding.
 *  2. Segment mixed-language sentences into Japanese, Chinese, and English runs.
 *  3. Apply official GPT-SoVITS boundary rules:
 *     - Ensure sentence ends with punctuation ('.' / '。' / '!' / '?')
 *     - Prepend '.' when total phonemes < 6 (short-text stability)
 *  4. Map phonemes to symbols_v2 IDs using true UNK (86) fallback, never '.' (3).
 */
public class TextFrontend {

    private final JapaneseG2P jaG2P;
    private final ChineseG2P zhG2P;
    private final EnglishG2P enG2P;
    private final Map<String, Integer> symbolToId = new HashMap<>(1024);
    private int unkId = 86;
    private int periodId = 3;

    private static final String SENTENCE_ENDS = "。！？!?\n";
    private static final String CLAUSE_BREAKS = "，、；,;：:";
    private static final String ALL_TERMINALS = "，。？！,.?!~:：—…";
    // Japanese (native training lang) safely merges short sentences up to ~29 chars (87 units) in 1 pass -> 0ms period gap!
    private static final int MAX_JA_CHUNK_UNITS = 87;
    private static final int MERGE_JA_SENTENCE_UNITS = 87;
    // Chinese/mixed zero-shot keeps <= 21 CJK chars (63 units) per chunk for 100% tail stability
    private static final int MAX_ZH_CHUNK_UNITS = 63;
    private static final int MERGE_ZH_SENTENCE_UNITS = 54;

    public TextFrontend(G2PAssetLoader loader) {
        loadSymbolsFromAsset(loader);
        this.jaG2P = new JapaneseG2P(loader);
        this.zhG2P = new ChineseG2P(loader);
        this.enG2P = new EnglishG2P(loader);
    }

    /** Optional override if model directory provides its own symbols_v2.json */
    public void overrideSymbols(Map<String, Integer> externalSymbols) {
        if (externalSymbols != null && !externalSymbols.isEmpty()) {
            symbolToId.clear();
            symbolToId.putAll(externalSymbols);
            unkId = symbolToId.containsKey("UNK") ? symbolToId.get("UNK") : 86;
            periodId = symbolToId.containsKey(".") ? symbolToId.get(".") : 3;
        }
    }

    public int getSymbolCount() { return symbolToId.size(); }
    public JapaneseG2P getJapaneseG2P() { return jaG2P; }
    public ChineseG2P getChineseG2P() { return zhG2P; }
    public EnglishG2P getEnglishG2P() { return enG2P; }

    private void loadSymbolsFromAsset(G2PAssetLoader loader) {
        if (loader == null) return;
        try (InputStream is = loader.open("symbols_v2.json");
             BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
            StringBuilder sb = new StringBuilder();
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
            parseFlatJsonIntMap(sb.toString(), symbolToId);
            if (symbolToId.containsKey("UNK")) unkId = symbolToId.get("UNK");
            if (symbolToId.containsKey(".")) periodId = symbolToId.get(".");
        } catch (IOException ignored) {}
    }

    /** Minimal dependency-free parser for flat {"sym": 123, ...} JSON map */
    public static void parseFlatJsonIntMap(String json, Map<String, Integer> target) {
        int i = 0;
        int n = json.length();
        while (i < n) {
            int kStart = json.indexOf('"', i);
            if (kStart < 0) break;
            StringBuilder key = new StringBuilder();
            int p = kStart + 1;
            while (p < n) {
                char ch = json.charAt(p);
                if (ch == '\\' && p + 1 < n) {
                    char esc = json.charAt(p + 1);
                    if (esc == 'u' && p + 5 < n) {
                        int cp = Integer.parseInt(json.substring(p + 2, p + 6), 16);
                        key.append((char) cp);
                        p += 6;
                    } else {
                        key.append(esc);
                        p += 2;
                    }
                } else if (ch == '"') {
                    p++;
                    break;
                } else {
                    key.append(ch);
                    p++;
                }
            }
            int colon = json.indexOf(':', p);
            if (colon < 0) break;
            int vStart = colon + 1;
            while (vStart < n && (json.charAt(vStart) == ' ' || json.charAt(vStart) == '\n'
                    || json.charAt(vStart) == '\r' || json.charAt(vStart) == '\t')) {
                vStart++;
            }
            int vEnd = vStart;
            while (vEnd < n && ((json.charAt(vEnd) >= '0' && json.charAt(vEnd) <= '9') || json.charAt(vEnd) == '-')) {
                vEnd++;
            }
            if (vEnd > vStart) {
                try {
                    target.put(key.toString(), Integer.parseInt(json.substring(vStart, vEnd)));
                } catch (NumberFormatException ignored) {}
            }
            i = vEnd;
        }
    }

    /**
     * Split long text into balanced sentences suitable for GPT-SoVITS T2S decoding.
     */
    public List<String> splitSentences(String rawText) {
        List<String> result = new ArrayList<>();
        if (rawText == null) return result;
        String text = rawText.replace("\r\n", "\n").replace('\r', '\n').trim();
        if (text.isEmpty()) return result;

        // Pass 1: split on hard sentence boundaries
        List<String> rawChunks = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '\n') {
                String seg = cur.toString().trim();
                if (!seg.isEmpty()) rawChunks.add(seg);
                cur.setLength(0);
                continue;
            }
            cur.append(c);
            if (SENTENCE_ENDS.indexOf(c) >= 0) {
                // Consume consecutive closing punctuation
                while (i + 1 < text.length() && SENTENCE_ENDS.indexOf(text.charAt(i + 1)) >= 0
                        && text.charAt(i + 1) != '\n') {
                    i++;
                    cur.append(text.charAt(i));
                }
                String seg = cur.toString().trim();
                if (!seg.isEmpty()) rawChunks.add(seg);
                cur.setLength(0);
            }
        }
        String tail = cur.toString().trim();
        if (!tail.isEmpty()) rawChunks.add(tail);

        // Pass 2: break overly long sentences on clause punctuation or whitespace
        boolean isJa = "ja".equals(detectDominantCjkLanguage(text));
        int maxUnits = isJa ? MAX_JA_CHUNK_UNITS : MAX_ZH_CHUNK_UNITS;
        int mergeLimit = isJa ? MERGE_JA_SENTENCE_UNITS : MERGE_ZH_SENTENCE_UNITS;

        List<String> sizedChunks = new ArrayList<>();
        for (String chunk : rawChunks) {
            if (effectiveUnits(chunk) <= maxUnits) {
                sizedChunks.add(chunk);
            } else {
                splitLongSentence(chunk, maxUnits, sizedChunks);
            }
        }

        // Pass 3: merge adjacent short sentences across periods so we don't pay 2x prompt prefill or stall at '。'
        for (String seg : sizedChunks) {
            if (!result.isEmpty()) {
                String prev = result.get(result.size() - 1);
                int prevU = effectiveUnits(prev);
                int segU = effectiveUnits(seg);
                boolean tinyFrag = segU < 12 && (prevU + segU <= maxUnits + 12);
                boolean shortPairMerge = (prevU + segU <= mergeLimit);
                if (tinyFrag || shortPairMerge) {
                    result.set(result.size() - 1, prev + seg);
                    continue;
                }
            }
            result.add(seg);
        }

        return result;
    }

    private static int charUnits(char c) {
        if ((c >= '\u3040' && c <= '\u30FF') || (c >= '\u3400' && c <= '\u9FFF') || (c >= '\uFF00' && c <= '\uFFEF')) {
            return 3;
        }
        // Uppercase acronyms (GPT, TTS, AI) & digits expand to 2-3 phonemes per char
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '%') {
            return 3;
        }
        return 1;
    }

    private static int effectiveUnits(String s) {
        int u = 0;
        for (int i = 0; i < s.length(); i++) {
            u += charUnits(s.charAt(i));
        }
        return u;
    }

    private void splitLongSentence(String sentence, int maxUnits, List<String> out) {
        int start = 0;
        int n = sentence.length();
        while (start < n) {
            String tail = sentence.substring(start);
            if (effectiveUnits(tail) <= maxUnits) {
                String rem = tail.trim();
                if (!rem.isEmpty()) out.add(rem);
                break;
            }
            int units = 0;
            int searchEnd = start;
            while (searchEnd < n && units < maxUnits) {
                units += charUnits(sentence.charAt(searchEnd));
                searchEnd++;
            }
            // Prefer balanced front-loaded splits (>= 40% of window) so Chunk 0 is never a tiny 1s stub
            int preferredMinIdx = start + Math.max(3, ((searchEnd - start) * 2) / 5);
            int fallbackMinIdx = start + Math.max(2, (searchEnd - start) / 4);
            int bestSplit = -1;
            for (int p = searchEnd - 1; p >= preferredMinIdx; p--) {
                if (CLAUSE_BREAKS.indexOf(sentence.charAt(p)) >= 0) {
                    bestSplit = p + 1;
                    break;
                }
            }
            // Look slightly ahead (up to +15 units) before falling back to an overly short front stub
            if (bestSplit < 0) {
                int aheadUnits = 0;
                for (int p = searchEnd; p < n && aheadUnits <= 15; p++) {
                    aheadUnits += charUnits(sentence.charAt(p));
                    if (CLAUSE_BREAKS.indexOf(sentence.charAt(p)) >= 0) {
                        bestSplit = p + 1;
                        break;
                    }
                }
            }
            if (bestSplit < 0) {
                for (int p = searchEnd - 1; p >= fallbackMinIdx; p--) {
                    if (CLAUSE_BREAKS.indexOf(sentence.charAt(p)) >= 0) {
                        bestSplit = p + 1;
                        break;
                    }
                }
            }
            // Fallback to space (for English)
            if (bestSplit < 0) {
                for (int p = searchEnd - 1; p >= fallbackMinIdx; p--) {
                    if (sentence.charAt(p) == ' ') {
                        bestSplit = p + 1;
                        break;
                    }
                }
            }
            if (bestSplit < 0) bestSplit = searchEnd;

            String part = sentence.substring(start, bestSplit).trim();
            if (!part.isEmpty()) out.add(part);
            start = bestSplit;
        }
    }

    /**
     * Detect whether CJK characters in a sentence should be read as Japanese ("ja") or Chinese ("zh").
     */
    public String detectDominantCjkLanguage(String sentence) {
        boolean hasKana = false;
        boolean hasHanzi = false;
        boolean hasLatin = false;
        for (int i = 0; i < sentence.length(); i++) {
            char c = sentence.charAt(i);
            if ((c >= '\u3040' && c <= '\u309F') || (c >= '\u30A0' && c <= '\u30FF')) {
                hasKana = true;
            } else if ((c >= '\u4E00' && c <= '\u9FFF') || (c >= '\u3400' && c <= '\u4DBF')) {
                hasHanzi = true;
            } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
                hasLatin = true;
            }
        }
        if (hasKana) return "ja";
        if (hasHanzi) return "zh";
        if (hasLatin) return "en";
        return "ja";
    }

    /**
     * Convert a single sentence to GPT-SoVITS phoneme strings (supporting mixed JP/ZH/EN).
     */
    public List<String> sentenceToPhones(String sentence, String langHint) {
        if (sentence == null) return new ArrayList<>();
        String s = sentence.trim();
        if (s.isEmpty()) return new ArrayList<>();

        String cjkLang = ("ja".equals(langHint) || "zh".equals(langHint) || "en".equals(langHint))
            ? langHint
            : detectDominantCjkLanguage(s);

        // Normalize intra-word English hyphens (e.g. GPT-SoVITS -> GPT SoVITS) so '-' doesn't inject a hard pause token mid-word
        StringBuilder normSb = new StringBuilder(s.length());
        for (int idx = 0; idx < s.length(); idx++) {
            char ch = s.charAt(idx);
            if (ch == '-' && idx > 0 && idx + 1 < s.length()
                    && isAsciiLetter(s.charAt(idx - 1)) && isAsciiLetter(s.charAt(idx + 1))) {
                normSb.append(' ');
            } else {
                normSb.append(ch);
            }
        }
        s = normSb.toString();

        // Strip trailing clause-break comma/semicolon on split sub-chunks so every T2S call ends with true terminal punctuation
        while (!s.isEmpty() && CLAUSE_BREAKS.indexOf(s.charAt(s.length() - 1)) >= 0) {
            s = s.substring(0, s.length() - 1).trim();
        }
        if (s.isEmpty()) return new ArrayList<>();

        // Ensure trailing punctuation (matching inference_webui.py!)
        char lastChar = s.charAt(s.length() - 1);
        if (ALL_TERMINALS.indexOf(lastChar) < 0) {
            s = s + ("en".equals(cjkLang) ? "." : "。");
        }

        // Segment into runs: Latin/English runs vs CJK/Kana/Punct runs
        List<String> allPhones = new ArrayList<>();
        int n = s.length();
        int i = 0;
        while (i < n) {
            char c = s.charAt(i);
            if (isAsciiLetter(c)) {
                int j = i;
                while (j < n && (isAsciiLetter(s.charAt(j)) || s.charAt(j) == '\'' || s.charAt(j) == ' ')) {
                    // Stop if space is followed by non-Latin
                    if (s.charAt(j) == ' ') {
                        int k = j + 1;
                        while (k < n && s.charAt(k) == ' ') k++;
                        if (k >= n || !isAsciiLetter(s.charAt(k))) break;
                    }
                    j++;
                }
                String enRun = s.substring(i, j).trim();
                List<String> enPh = enG2P.convert(enRun);
                allPhones.addAll(enPh);
                i = j;
            } else {
                int j = i;
                while (j < n && !isAsciiLetter(s.charAt(j))) {
                    j++;
                }
                String nonEnRun = s.substring(i, j);
                if (!nonEnRun.trim().isEmpty()) {
                    if ("zh".equals(cjkLang)) {
                        allPhones.addAll(zhG2P.convert(nonEnRun));
                    } else if ("en".equals(cjkLang)) {
                        allPhones.addAll(enG2P.convert(nonEnRun));
                    } else {
                        allPhones.addAll(jaG2P.convert(nonEnRun));
                    }
                }
                i = j;
            }
        }

        // Clean consecutive identical punctuation
        List<String> rawCleaned = new ArrayList<>(allPhones.size() + 2);
        for (String ph : allPhones) {
            if (ph == null || ph.isEmpty()) continue;
            if (!rawCleaned.isEmpty() && isPunctSymbol(ph) && ph.equals(rawCleaned.get(rawCleaned.size() - 1))) {
                continue;
            }
            rawCleaned.add(ph);
        }

        // Convert any internal sentence-ending punctuation ('.', '!', '?', '…') from merged short sentences
        // into intra-sentence pause ',' so GPT never emits premature EOS at a mid-chunk period!
        for (int idx = 1; idx < rawCleaned.size() - 1; idx++) {
            if (isTerminalPunctSymbol(rawCleaned.get(idx))) {
                rawCleaned.set(idx, ",");
            }
        }
        List<String> cleaned = new ArrayList<>(rawCleaned.size() + 2);
        for (int idx = 0; idx < rawCleaned.size(); idx++) {
            String ph = rawCleaned.get(idx);
            if (!cleaned.isEmpty() && idx < rawCleaned.size() - 1
                    && isPunctSymbol(ph) && isPunctSymbol(cleaned.get(cleaned.size() - 1))) {
                continue;
            }
            cleaned.add(ph);
        }

        // Official GPT-SoVITS short-text stability rule: prepend "." if < 6 phonemes
        if (!cleaned.isEmpty() && cleaned.size() < 6 && !".".equals(cleaned.get(0))) {
            cleaned.add(0, ".");
        }

        return cleaned;
    }

    /**
     * Convert a single sentence directly to symbols_v2 phoneme ID array (long[]).
     */
    public long[] sentenceToPhoneIds(String sentence, String langHint) {
        List<String> phones = sentenceToPhones(sentence, langHint);
        if (phones.isEmpty()) return new long[0];

        long[] ids = new long[phones.size()];
        for (int i = 0; i < phones.size(); i++) {
            Integer id = symbolToId.get(phones.get(i));
            ids[i] = (id != null) ? id : unkId;
        }
        return ids;
    }

    private static boolean isAsciiLetter(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }

    private static boolean isPunctSymbol(String s) {
        return s.length() == 1 && ",.!?…-".indexOf(s.charAt(0)) >= 0;
    }

    private static boolean isTerminalPunctSymbol(String s) {
        return s.length() == 1 && ".!?…".indexOf(s.charAt(0)) >= 0;
    }
}
