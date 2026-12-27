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
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Offline English G2P: English words & acronyms -> GPT-SoVITS ARPAbet symbols_v2 phonemes.
 * Uses CMU Pronouncing Dictionary (124k words) from assets/g2p/en_cmudict.tsv.gz,
 * with morphological suffix stripping, acronym spelling, and letter-to-phoneme fallback.
 */
public class EnglishG2P {

    private final Map<String, String[]> cmuDict = new HashMap<>(131072);

    private static final Set<String> FORCE_ACRONYMS = new HashSet<>(Arrays.asList(
        "AI", "IT", "PC", "UI", "UX", "OK", "ID", "IP", "OS", "TV", "VR", "AR",
        "CPU", "GPU", "NPU", "API", "SDK", "APK", "TTS", "ASR", "USB", "PDF",
        "WAV", "GPT", "VIP", "URL", "HTTP", "HTTPS", "HTML", "JSON", "ADB"
    ));

    private static final Map<Character, String[]> LETTER_NAMES = new HashMap<>();
    static {
        LETTER_NAMES.put('a', new String[]{"EY1"});
        LETTER_NAMES.put('b', new String[]{"B", "IY1"});
        LETTER_NAMES.put('c', new String[]{"S", "IY1"});
        LETTER_NAMES.put('d', new String[]{"D", "IY1"});
        LETTER_NAMES.put('e', new String[]{"IY1"});
        LETTER_NAMES.put('f', new String[]{"EH1", "F"});
        LETTER_NAMES.put('g', new String[]{"JH", "IY1"});
        LETTER_NAMES.put('h', new String[]{"EY1", "CH"});
        LETTER_NAMES.put('i', new String[]{"AY1"});
        LETTER_NAMES.put('j', new String[]{"JH", "EY1"});
        LETTER_NAMES.put('k', new String[]{"K", "EY1"});
        LETTER_NAMES.put('l', new String[]{"EH1", "L"});
        LETTER_NAMES.put('m', new String[]{"EH1", "M"});
        LETTER_NAMES.put('n', new String[]{"EH1", "N"});
        LETTER_NAMES.put('o', new String[]{"OW1"});
        LETTER_NAMES.put('p', new String[]{"P", "IY1"});
        LETTER_NAMES.put('q', new String[]{"K", "Y", "UW1"});
        LETTER_NAMES.put('r', new String[]{"AA1", "R"});
        LETTER_NAMES.put('s', new String[]{"EH1", "S"});
        LETTER_NAMES.put('t', new String[]{"T", "IY1"});
        LETTER_NAMES.put('u', new String[]{"Y", "UW1"});
        LETTER_NAMES.put('v', new String[]{"V", "IY1"});
        LETTER_NAMES.put('w', new String[]{"D", "AH1", "B", "AH0", "L", "Y", "UW0"});
        LETTER_NAMES.put('x', new String[]{"EH1", "K", "S"});
        LETTER_NAMES.put('y', new String[]{"W", "AY1"});
        LETTER_NAMES.put('z', new String[]{"Z", "IY1"});
    }

    public EnglishG2P() {}

    public EnglishG2P(G2PAssetLoader loader) {
        if (loader != null) {
            try {
                loadCmuDict(loader.open("en_cmudict.tsv"));
            } catch (IOException ignored) {}
        }
    }

    private void loadCmuDict(InputStream is) throws IOException {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(is, StandardCharsets.UTF_8), 32768)) {
            String line;
            while ((line = br.readLine()) != null) {
                int tab = line.indexOf('\t');
                if (tab <= 0) continue;
                String word = line.substring(0, tab);
                String[] phones = line.substring(tab + 1).split(" ");
                cmuDict.put(word, phones);
            }
        }
    }

    public int getDictSize() { return cmuDict.size(); }

    public List<String> convert(String text) {
        List<String> phones = new ArrayList<>();
        if (text == null || text.isEmpty()) return phones;

        int n = text.length();
        int i = 0;
        while (i < n) {
            char c = text.charAt(i);
            if (isAsciiLetter(c)) {
                int j = i;
                while (j < n && (isAsciiLetter(text.charAt(j)) || text.charAt(j) == '\'')) {
                    j++;
                }
                String rawWord = text.substring(i, j);
                convertWord(rawWord, phones);
                i = j;
            } else if (c >= '0' && c <= '9') {
                int j = i;
                while (j < n && text.charAt(j) >= '0' && text.charAt(j) <= '9') j++;
                convertNumber(text.substring(i, j), phones);
                i = j;
            } else if (c == ',' || c == ';' || c == ':') {
                phones.add(",");
                i++;
            } else if (c == '.') {
                phones.add(".");
                i++;
            } else if (c == '!') {
                phones.add("!");
                i++;
            } else if (c == '?') {
                phones.add("?");
                i++;
            } else {
                i++;
            }
        }
        return phones;
    }

    private void convertWord(String rawWord, List<String> phones) {
        String lower = rawWord.toLowerCase(Locale.ROOT);
        // Strip leading/trailing apostrophes
        while (lower.startsWith("'")) lower = lower.substring(1);
        while (lower.endsWith("'")) lower = lower.substring(0, lower.length() - 1);
        if (lower.isEmpty()) return;

        // Short all-uppercase acronyms (e.g. AI, TTS, API, USB, APK, CPU, GPU)
        boolean allUpper = rawWord.length() >= 2 && rawWord.length() <= 5 && rawWord.equals(rawWord.toUpperCase(Locale.ROOT))
            && !rawWord.contains("'");
        if (FORCE_ACRONYMS.contains(rawWord) || (allUpper && !cmuDict.containsKey(lower))) {
            for (int k = 0; k < lower.length(); k++) {
                String[] lp = LETTER_NAMES.get(lower.charAt(k));
                if (lp != null) phones.addAll(Arrays.asList(lp));
            }
            return;
        }

        // Direct CMUdict hit
        String[] direct = cmuDict.get(lower);
        if (direct != null) {
            phones.addAll(Arrays.asList(direct));
            return;
        }

        // Common suffix stripping fallback
        if (lower.endsWith("'s") && lower.length() > 2) {
            String[] stem = cmuDict.get(lower.substring(0, lower.length() - 2));
            if (stem != null) {
                phones.addAll(Arrays.asList(stem));
                phones.add("Z");
                return;
            }
        }
        if (lower.endsWith("s") && lower.length() > 3) {
            String[] stem = cmuDict.get(lower.substring(0, lower.length() - 1));
            if (stem != null) {
                phones.addAll(Arrays.asList(stem));
                phones.add("Z");
                return;
            }
        }
        if (lower.endsWith("ing") && lower.length() > 4) {
            String[] stem = cmuDict.get(lower.substring(0, lower.length() - 3));
            if (stem != null) {
                phones.addAll(Arrays.asList(stem));
                phones.add("IH0");
                phones.add("NG");
                return;
            }
        }
        if (lower.endsWith("ed") && lower.length() > 3) {
            String[] stem = cmuDict.get(lower.substring(0, lower.length() - 2));
            if (stem != null) {
                phones.addAll(Arrays.asList(stem));
                phones.add("D");
                return;
            }
        }

        // Simple rule-based grapheme-to-phoneme fallback for OOV words
        fallbackSpellWord(lower, phones);
    }

    private void fallbackSpellWord(String w, List<String> phones) {
        int n = w.length();
        int i = 0;
        while (i < n) {
            if (i + 1 < n) {
                String d = w.substring(i, i + 2);
                if (d.equals("sh")) { phones.add("SH"); i += 2; continue; }
                if (d.equals("ch")) { phones.add("CH"); i += 2; continue; }
                if (d.equals("th")) { phones.add("TH"); i += 2; continue; }
                if (d.equals("ph")) { phones.add("F"); i += 2; continue; }
                if (d.equals("ng")) { phones.add("NG"); i += 2; continue; }
                if (d.equals("oo")) { phones.add("UW1"); i += 2; continue; }
                if (d.equals("ee") || d.equals("ea")) { phones.add("IY1"); i += 2; continue; }
                if (d.equals("ai") || d.equals("ay")) { phones.add("EY1"); i += 2; continue; }
                if (d.equals("ou") || d.equals("ow")) { phones.add("AW1"); i += 2; continue; }
            }
            char c = w.charAt(i);
            switch (c) {
                case 'a': phones.add("AE1"); break;
                case 'e': if (i < n - 1) phones.add("EH1"); break;
                case 'i': phones.add("IH1"); break;
                case 'o': phones.add("AA1"); break;
                case 'u': phones.add("AH1"); break;
                case 'b': phones.add("B"); break;
                case 'c': phones.add("K"); break;
                case 'd': phones.add("D"); break;
                case 'f': phones.add("F"); break;
                case 'g': phones.add("G"); break;
                case 'h': phones.add("HH"); break;
                case 'j': phones.add("JH"); break;
                case 'k': phones.add("K"); break;
                case 'l': phones.add("L"); break;
                case 'm': phones.add("M"); break;
                case 'n': phones.add("N"); break;
                case 'p': phones.add("P"); break;
                case 'q': phones.add("K"); break;
                case 'r': phones.add("R"); break;
                case 's': phones.add("S"); break;
                case 't': phones.add("T"); break;
                case 'v': phones.add("V"); break;
                case 'w': phones.add("W"); break;
                case 'x': phones.add("K"); phones.add("S"); break;
                case 'y': phones.add("Y"); break;
                case 'z': phones.add("Z"); break;
                default: break;
            }
            i++;
        }
    }

    private static final String[] EN_DIGITS = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"
    };

    private void convertNumber(String digits, List<String> phones) {
        for (int i = 0; i < digits.length(); i++) {
            int d = digits.charAt(i) - '0';
            if (d >= 0 && d <= 9) {
                convertWord(EN_DIGITS[d], phones);
            }
        }
    }

    private static boolean isAsciiLetter(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
}
