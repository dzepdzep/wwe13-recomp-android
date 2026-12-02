# k14rdr: 2K14's renderer, ported to WWE '13

Source: Jarrodfeng/wwe2k14-recomp by Jarrod, tag android-v0.4.4 (BSD 3-Clause, see LICENSE-wwe2k14-recomp). Files are
copied under src/ with their original paths, so later fixes from upstream can be diffed in.

- Since v1.0.7 it draws the game by default: the launcher's GRAPHICS → "2K14 renderer" switch (`WWE13_RENDERER_2K14=1`)
  turns on owner mode, where this renderer reads the game's GPU work and presents each frame. Off = the SDK's original
  renderer.
- `k14rdr` (static lib): src/renderer, the Vulkan renderer core + effect SPIR-V.
- `k14live` (static lib): renderer_adapter, renderer_scene, renderer_game, renderer_host, scene_live, assets, case, scene/post SPIR-V
  (the .cpp list of 2K14's CMakeLists).
- Built with -DWWE13_K14RDR=ON and WWE13_K14_READER, linked into libmain.so as position-independent code.
- thirdparty/rexglue-sdk-src is a symlink to our SDK (their includes reach stb / xxHash that way).
- Address and offset maps for WWE '13: tools13/k14port (addr_map_v4.tsv, rest_map_v2.tsv, offsets_map.tsv).
