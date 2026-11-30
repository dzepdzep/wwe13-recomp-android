package com.toni.wwe13;

/** Build switches. EXTRAS: mods (2K14 porter, game file mods, creations), custom music, save sync and the testing
 * options. Off in the public release build; build_apk.sh EXTRAS=1 turns it on. K14: the game library has 2K14's renderer
 * (built with WWE13_K14_READER), so the launcher offers it; build_apk.sh K14=1. */
final class Features {
    static final boolean EXTRAS = false;
    static final boolean K14 = false;
    private Features() {}
}
