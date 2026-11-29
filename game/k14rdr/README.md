# k14rdr: 2K14's renderer, being ported to WWE '13

Source: Jarrodfeng/wwe2k14-recomp, tag android-v0.4.4 (BSD 3-Clause, see LICENSE-wwe2k14-recomp). Files are copied unchanged
under src/ with their original paths, so later fixes from upstream can be diffed in.

- `k14rdr` (static lib): src/renderer, the Vulkan renderer core + effect SPIR-V.
- `k14live` (static lib): renderer_adapter, renderer_scene, renderer_game, renderer_host, scene_live, assets, case, scene/post SPIR-V
  (the .cpp list of 2K14's CMakeLists).
- Built only with -DWWE13_K14RDR=ON (`ninja k14rdr k14live`); not linked into the game yet.
- thirdparty/rexglue-sdk-src is a symlink to our SDK (their includes reach stb / xxHash that way).
- Address and offset maps for WWE '13: tools13/k14port (addr_map_v4.tsv, rest_map_v2.tsv, offsets_map.tsv).
