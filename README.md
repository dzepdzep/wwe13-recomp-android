# WWE '13 Recomp for Android

An Android port of the **WWE '13 static recompilation** ([PromethenDev/wwe13-recomp](https://github.com/PromethenDev/wwe13-recomp)).
The Xbox 360 game code is translated ahead of time to native ARM64 code, so this is not an emulator. It runs at 60 FPS on
a Snapdragon 8 Gen 2 handheld (AYN Odin 2 Portal), and since v1.0.7, with the renderer from Jarrod's
[WWE 2K14 recomp](https://github.com/Jarrodfeng/wwe2k14-recomp), at about 60 FPS in matches on a Snapdragon 865 handheld
(Retroid Pocket Flip 2).

**No game files are included.** You need your own copy of the Xbox 360 version of WWE '13.

What changed in each release: [CHANGELOG.md](CHANGELOG.md).

## What works
- All main modes tested: exhibition matches (one-on-one, tag, ladder, steel cage, Hell in a Cell, Royal Rumble), Attitude
  Era, WWE Universe.
- Creations: Create-a-Superstar, entrances, Special Moves, Create-a-Story, Create-an-Arena.
- **Custom entrance music:** add your own MP3, FLAC, OGG or WAV files in the launcher, then pick them in the game under
  Creations → Entrance → Finalize → Music → User Playlist.
- Title update 2.0.1.0 and the DLC packs (if you own them).
- Controllers (Bluetooth or built-in handheld controls).
- **2K14 renderer** (v1.0.7, on by default; launcher GRAPHICS page): the game is drawn with the Vulkan renderer from
  Jarrod's WWE 2K14 recomp, ported into this project (`game/k14rdr`). Matches on the Retroid Pocket Flip 2 run at about
  60 FPS instead of 37–48. Turn it off in GRAPHICS to go back to the original renderer. v1.0.7.1 fixes the main menu's
  dark band behind the items (it was see-through with this renderer). v1.0.7.2 fixes the lower resolutions with this
  renderer: at 480p the picture fills the screen (it was a 4:3 box with black bars), and at 480p, 576p and 1080p the
  pause menu and match HUD are the right size (they were drawn at the wrong size from the top-left corner).
- **Xbox 360 creations and saves** (v1.0.8): import CAWs, arenas and other creations, or your whole Xbox 360 save
  (SAVES → Import an Xbox 360 save…). Creations with an empty name no longer crash the game.
- **GRAPHICS switches** (v1.0.8): Depth of field (off = no background blur, a sharper picture), Vintage look (off =
  the retro arenas without sepia / film grain; 2K14 renderer), Crowd (full, three quarters, half, quarter) and Ring
  shadows with 3 or more wrestlers (off by default: the original game has none).
- **Entrance music** (v1.0.8, launcher, GAME page): Normal / Louder / Much louder. The crowd and the commentators are
  turned down during entrances.
- **CPU kick-outs** (launcher, GAME page): Normal / Fewer / Much fewer after big moves and finishers. Only the CPU's
  kick-outs from your pins change; difficulty, reversals and your own kick-outs stay the same.
- **Attitude Era fix:** retro Shawn Michaels (and other wrestlers whose attires the game builds while loading) no
  longer show up black with coloured stripes.
- **Snapdragon 865 / 870 / 888 (Adreno 6xx, e.g. Retroid Pocket Flip 2):** these now default to the phone's own
  driver. Turnip renders correctly there now and is about twice as fast, but it can still crash after a minute or two,
  so it is marked "may crash" in GRAPHICS → Graphics driver.
- A launcher in the style of WWE '13 (PLAY, GRAPHICS, GAME, CONTROLS, MUSIC, SAVES, UPDATES pages).
- **PlayStation button icons** (launcher setting): ✕ ○ □ △, L1/R1, L2/R2… instead of the Xbox icons. Our own artwork,
  swapped in as the game loads (menus, pause menu, match HUD and the select screen's controller pictures); no game
  files are changed.
- **Updates inside the launcher:** it checks this page for a new release and installs it for you (Android asks you
  to allow installs from the app the first time).
- **Touch controls** made for WWE '13: GRAPPLE, STRIKE, WHIP / PIN, FINISHER, REVERSAL, RUN (tap to switch on or off), DRAG (holds LT),
  CLIMB / TAG, LIMB / ITEM, a taunt d-pad and a small right stick. They hide while a controller is connected (launcher
  settings: Automatic / Always on / Off, button size, opacity, vibration, Edit touch layout). HIDE / SHOW in the
  top-right corner hides the buttons and brings them back; hold it to move and resize them.

## Requirements
- An Android device with a Snapdragon (Adreno) GPU, Android 13 or newer, 64-bit. Tested on the AYN Odin 2 Portal.
- About 9 GB of free space for the installed game (plus room for your disc image while installing).
- Your own WWE '13 **Xbox 360 disc image** (`.iso`) and **title update 2.0.1.0**. DLC is optional.

## Install
1. Download the APK from [Releases](../../releases) and install it.
2. Open **WWE '13**. In the launcher, tap **Install from my disc image (.iso)…** and pick your image. The game is copied
   into the app, so you can delete the image afterwards.
3. Tap **Add title update or DLC…** and pick the title update (and any DLC you own).
4. Tap **Play**.

## Building from source
This is for developers; the build is not simple. You need a Linux host with clang/LLVM 18–20, CMake, Ninja, Java 17,
the Android SDK (platform 35, build-tools 35.0.0) and NDK r27.

1. `tools/fetch_thirdparty.sh` fills `sdk/thirdparty/` (ReXGlue SDK v0.10.1 submodules and libadrenotools).
2. Build the SDK for the host (`sdk/`, the `rexglue` codegen tool), then run the codegen on your own `default.xex` with
   `game/wwe13_config.toml` (see `game/tools/host_rexglue.sh`). This writes `game/generated/`; generated code is not
   in this repo because it is made from the game.
3. Build the SDK and `game/` for Android arm64 with `android/android-arm64-j.cmake` (set `ANDROID_NDK` and
   `ANDROID_NDK_HOST`), and the launcher library in `android/launcher-native/`.
4. Make the APK: `ANDROID_SDK=… EXTRA_LIBS="librexruntime.so librexgpu-xenos.so" android/apk/build_apk.sh libmain.so out.apk`.
   `EXTRAS=1` builds the development version with the unfinished features (mods, save sync, training mode). `K14=1` shows
   the launcher's 2K14 renderer switch (release builds use it).

## Layout
- `game/` – the WWE '13 project: game hooks and fixes (`src/`), config, tools.
- `sdk/` – a fork of the ReXGlue SDK with the Android port (Vulkan on Adreno, audio, input, custom music).
- `android/` – the launcher app (Java), the APK build script, the native launcher library and toolchain files.
- `tools/` – helper scripts.

## Credits
This port stands on the work of many people. Thank you!

- **[PromethenDev/wwe13-recomp](https://github.com/PromethenDev/wwe13-recomp)** (BSD-3-Clause) – the WWE '13 recompilation
  this port is built on: the game project, fixes and the launcher core (`game/launcher2`).
- **[ReXGlue SDK](https://github.com/rexglue/rexglue-sdk)** by Tom Clay and contributors (BSD-3-Clause) – the Xbox 360
  recompilation toolkit and runtime (`sdk/` is a fork of v0.10.1).
- **[Xenia](https://xenia.jp)** by Ben Vanik and the Xenia project contributors (BSD-3-Clause) – ReXGlue's runtime is based
  in part on Xenia.
- **[Jarrodfeng/wwe2k14-recomp](https://github.com/Jarrodfeng/wwe2k14-recomp)** by Jarrod (BSD-3-Clause) – the 2K14
  renderer that draws the game since v1.0.7 (`game/k14rdr`, from tag android-v0.4.4, licence in
  `game/k14rdr/LICENSE-wwe2k14-recomp`): its Vulkan renderer, reader, owner-mode timing, present stack and Android
  performance pieces. Its D3D layer and SDK work (Half 2, no-ring command path, Android port pieces) were ported too.
  Thank you, Jarrod.
- **[HollywoodAkeem/rexglue-sdk-yukes](https://github.com/HollywoodAkeem/rexglue-sdk-yukes)** – the ReXGlue fork with the
  Yuke's engine fixes that wwe13-recomp was built with.
- **[libadrenotools](https://github.com/bylaws/libadrenotools)** by Billy Laws (BSD-2-Clause) – custom GPU driver loading.
- **[Mesa / Turnip](https://mesa3d.org)** (MIT) – the open-source Adreno Vulkan driver bundled in the APK.
- **[dr_libs](https://github.com/mackron/dr_libs)** by David Reid (MIT-0 / public domain) and
  **[stb_vorbis](https://github.com/nothings/stb)** by Sean Barrett (MIT / public domain) – custom music decoding.
- **[FFmpeg](https://ffmpeg.org)** (LGPL-2.1; source used: [wmarti/FFmpeg](https://github.com/wmarti/FFmpeg),
  branch `xenia-ffmpeg-canary-full`) – XMA audio decoding, built into `librexruntime.so`.
- **[SDL3](https://libsdl.org)** (zlib), **[Vulkan headers/loader, glslang, SPIRV-Tools](https://github.com/KhronosGroup)**,
  **[fmt](https://github.com/fmtlib/fmt)**, **[spdlog](https://github.com/gabime/spdlog)**, **[miniz](https://github.com/richgel999/miniz)**,
  **[xxHash](https://github.com/Cyan4973/xxHash)**, **[toml++](https://github.com/marzer/tomlplusplus)** and the other libraries
  in `sdk/thirdparty/` – each under its own licence.

## Legal
This project contains no game code or assets from WWE '13. It is not affiliated with or endorsed by WWE, 2K, THQ, Yuke's
or Microsoft. WWE '13 and all related names and logos are trademarks of their owners. Use only game files you own.
The recompiled code in the APK is generated from the game's executable and only works with your own copy of the game.
