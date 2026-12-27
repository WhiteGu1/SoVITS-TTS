package com.example.simpletts;

import java.io.IOException;
import java.io.InputStream;

/**
 * Simple abstraction for opening G2P dictionary assets so the exact same Java G2P
 * classes run both on Android (via AssetManager) and in standalone JVM verification tests.
 */
public interface G2PAssetLoader {
    InputStream open(String assetName) throws IOException;
}
