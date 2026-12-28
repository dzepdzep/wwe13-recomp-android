# Changelog

Every release of WWE '13 Recomp for Android. The APKs are on the [Releases](../../releases) page. To update, use the
launcher's UPDATES page or install the new APK over the old one; your game files and saves stay.

## Next version (not released yet)
- **Mods: new moves play in matches.** Moves a mod adds (converted ones, like the Hardys') no longer freeze the match, connect, and are on by
  default. With a DLC installed the game used to ignore them.
- **Mods: new moves show in the move-set preview** with a DLC installed (it was an empty ring), and two mods whose new moves share a number no longer
  break each other.
- **WWE 2K14 superstars get their own moves** that WWE '13 does not have. Port your 2K14 disc once more to add them.
- **Update notice:** "Update available" now shows on every page of the launcher. Before, only the PLAY page had it, and
  "Check for updates now" on the UPDATES page showed nothing at all when there was an update.
- The launcher also checks when you come back to it and when the game starts directly, and once a day in the background
  with an Android notification (if you allow notifications). It says so when it cannot reach GitHub.

## v1.0.8 (2026-12-25)
- **Xbox 360 creations and saves:** import your CAWs, arenas and other creations (.cas / .car / .enc / .pt) and a full
  Xbox 360 save (SAVES → "Import an Xbox 360 save…") in every build. The launcher asks before it replaces anything.
- **Crash fix:** creations with an empty name (common in packs copied off an Xbox 360) no longer crash the game; they
  are shown under their file name.
- **Crash fix:** Backstage Brawl, and the match after it, could crash: one of the game's memory areas had been made too
  small. It has its full size again, and spare memory is used if it still fills up.
- **Freeze fix:** the 30-man Royal Rumble could stay on the loading screen forever when a random entrant's model file was
  missing. Another model stands in for it now.
- **Crash fix:** a match script asking about a wrestler who is not there (Royal Rumble) could crash the game.
- **GRAPHICS → Crowd:** full, three quarters, half or a quarter of the crowd.
- **GRAPHICS → Ring shadows with 3 or more wrestlers** (off by default): the original game draws wrestler shadows on the
  ring only with two wrestlers; this adds them for 3 to 6.
- **PlayStation button icons:** the launcher option now finds Xbox buttons in every in-game prompt by itself, not only
  the ones on our list.
- **First trigger press:** LT / RT pulled before any stick was moved is no longer lost once per game start (reversals, the roster pages).
- **Rare crash or freeze:** a safety check on the game's memory could damage it when two parts of the game used it at the same moment (seen as a crash seconds after the start). Fixed.
- **DRAG touch button:** holds LT while your finger is on it, to grab and drag opponents (RUN stays a tap on / off).
- **GRAPHICS → Depth of field:** turn the background blur off for a sharper picture.
- **GRAPHICS → Vintage look:** turn the sepia / film grain on the retro arenas off (2K14 renderer).
- **GAME → Entrance music:** Louder or Much louder turns the crowd and the commentators down during entrances (off by
  default).
- **2K14 renderer:** many internal addresses still pointed at WWE 2K14's code instead of WWE '13's; they are fixed,
  so more of the renderer's own crowd, particle, shadow and arena-screen handling now applies to WWE '13.

## v1.0.7.2 (2026-12-03)
Fixes for the lower resolutions with the 2K14 renderer.
- **480p:** the picture fills the screen again (it was a 4:3 box with black bars on both sides).
- **480p, 576p and 1080p:** the pause menu and the match HUD are the right size (they were drawn at the wrong size
  from the top-left corner).
- 720p (the default) is unchanged.

## v1.0.7.1 (2026-12-03, hotfix)
- **Main menu:** the dark band behind the menu items is drawn again with the 2K14 renderer (it was see-through in
  v1.0.7).

## v1.0.7 (2026-12-02)
- **New renderer, on by default:** the game is drawn with the renderer from Jarrod's WWE 2K14 recomp (BSD-3, credited
  in `game/k14rdr`). On the Retroid Pocket Flip 2, matches run at about 60 FPS (they were 37-48). Switch back under
  GRAPHICS → 2K14 renderer.
- **Fixed with the new renderer:**
  - The arena crowd and lights going black a few minutes into a match.
  - Wrong or stale superstar pictures on the select screen.
  - Nearly empty stands.
  - Superstars drawn as chrome.
  - Undertaker's coat missing.
  - Missing movies.
- **Crash fixes:** Royal Rumble and Create-a-Moveset.
- **PlayStation icons:** the in-match prompts (reversal, signature / finisher, pin, right stick) follow the button
  icon setting.
- **FPS counter:** counts the frames that reach the screen.
- Known issue (fixed in v1.0.7.1): the main menu's dark band was see-through with the new renderer.

## v1.0.6 (2026-11-25)
- **Attitude Era:** retro Shawn Michaels (Rise of D-X) no longer shows up black with coloured stripes. The fix works
  for any wrestler whose attire the game builds while loading.
- **Snapdragon 865 / 870 / 888 (Adreno 6xx, e.g. Retroid Pocket Flip 2):** the included Turnip driver draws the
  picture correctly (it was black or garbled) and runs about twice as fast as the phone's own driver. It can still
  crash after a minute or two on these chips, so they default to the phone's own driver; Turnip is marked "may crash"
  under GRAPHICS → Graphics driver.
- Nothing changes on other devices.

## v1.0.5 (2026-11-25)
- **CPU kick-outs** (launcher, GAME page): Normal / Fewer after big moves / Much fewer after big moves and finishers.
  Difficulty, reversals and your own kick-outs stay the same.

## v1.0.4 (2026-11-25)
- New launcher in the WWE '13 style: PLAY, GRAPHICS, GAME, CONTROLS, MUSIC, SAVES and UPDATES pages.
- PlayStation icons: the controller pictures on the superstar select screen are PlayStation-style too.

## v1.0.3 (2026-11-25)
- PlayStation button icons also show in the pause menu, match HUD and results screen.

## v1.0.2 (2026-11-25)
- **PlayStation button icons** (launcher setting): ✕ ○ □ △, L1/R1, L2/R2, L3/R3, Share and Options instead of the
  Xbox icons. Our own artwork, swapped in while the game loads; no game files are changed.
- **Updates inside the launcher:** it checks for new releases and can download and install them for you.

## v1.0.1 (2026-11-25)
- **Touch controls** made for WWE '13: a movement stick, RUN, CLIMB / TAG, GRAPPLE, STRIKE, WHIP / PIN, FINISHER,
  REVERSAL, LIMB / ITEM, a small right stick, a taunt d-pad, BACK and PAUSE. HIDE / SHOW hides them; hold it or use
  Edit touch layout to move and resize buttons. Settings: Automatic / Always on / Off, size, opacity, vibration.
- Fixed "Cannot open disc image" with Samsung's file picker (Galaxy Fold and others).
- Only the newest 20 automatic save backups are kept; the launcher lists the newest 3.

## v1.0.0 (2026-11-24)
- First release: WWE '13 running natively on Android, built on
  [PromethenDev/wwe13-recomp](https://github.com/PromethenDev/wwe13-recomp).
- 60 FPS on an AYN Odin 2 Portal (Snapdragon 8 Gen 2).
- Exhibition matches (tag, ladder, steel cage, Hell in a Cell, Royal Rumble), Attitude Era, WWE Universe.
- Creations: Create-a-Superstar, entrances, Special Moves, Create-a-Story, Create-an-Arena.
- Custom entrance music (MP3 / FLAC / OGG / WAV) from the launcher.
