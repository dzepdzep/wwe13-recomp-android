# 2K14's own renderer (Jarrodfeng/wwe2k14-recomp android-v0.4.4, src/renderer; BSD 3-Clause, LICENSE-wwe2k14-recomp),
# being ported to WWE '13. Step 3a: the renderer core only, built as its own static library and not linked into the game yet.
set(K14RDR_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_library(k14rdr STATIC
  ${K14RDR_SRC}/renderer/device.cpp
  ${K14RDR_SRC}/renderer/frame_pump.cpp
  ${K14RDR_SRC}/renderer/memory.cpp
  ${K14RDR_SRC}/renderer/problem.cpp
  ${K14RDR_SRC}/renderer/renderer.cpp
  ${K14RDR_SRC}/renderer/swapchain.cpp
  ${K14RDR_SRC}/renderer/vk_api.cpp
  ${K14RDR_SRC}/renderer/streamline.cpp
  ${K14RDR_SRC}/renderer/shaders/spv/fx_spv_data.cpp)
target_compile_options(k14rdr PRIVATE "-iquote${K14RDR_SRC}" -ferror-limit=0 -ffp-contract=off)
target_include_directories(k14rdr PRIVATE ${REXSDK_DIR}/thirdparty/vulkan-headers/include)

# Step 3b: the live adapter, scene classes and their assets (2K14 CMake list), compile check only.
add_library(k14live STATIC
  ${K14RDR_SRC}/renderer_adapter/capture.cpp
  ${K14RDR_SRC}/renderer_adapter/live.cpp
  ${K14RDR_SRC}/scene_live/arena_contrib.cpp
  ${K14RDR_SRC}/case/zip_writer.cpp
  ${K14RDR_SRC}/case/case_ring.cpp
  ${K14RDR_SRC}/case/case_writer.cpp
  ${K14RDR_SRC}/scene_live/wrestler_contrib.cpp
  ${K14RDR_SRC}/case/case_scene.cpp
  ${K14RDR_SRC}/renderer_scene/live_scene.cpp
  ${K14RDR_SRC}/renderer_scene/live_sinks.cpp
  ${K14RDR_SRC}/renderer_scene/record_io.cpp
  ${K14RDR_SRC}/renderer_scene/front_end.cpp
  ${K14RDR_SRC}/renderer_scene/char_effects.cpp
  ${K14RDR_SRC}/renderer_scene/shader_reload.cpp
  ${K14RDR_SRC}/renderer_scene/live_assets.cpp
  ${K14RDR_SRC}/renderer_scene/live_scene_draw.cpp
  ${K14RDR_SRC}/renderer_scene/post_from_record.cpp
  ${K14RDR_SRC}/renderer_scene/quads2d_draw.cpp
  ${K14RDR_SRC}/renderer_scene/quads2d_register.cpp
  ${K14RDR_SRC}/renderer_scene/record_frame.cpp
  ${K14RDR_SRC}/renderer_scene/record_frame_classes.cpp
  ${K14RDR_SRC}/renderer_scene/rf_arena.cpp
  ${K14RDR_SRC}/renderer_scene/rf_crowd.cpp
  ${K14RDR_SRC}/renderer_scene/live_crowd.cpp
  ${K14RDR_SRC}/renderer_scene/rf_models.cpp
  ${K14RDR_SRC}/renderer_scene/rf_wrestlers.cpp
  ${K14RDR_SRC}/renderer_scene/rf_c_core.cpp
  ${K14RDR_SRC}/renderer_scene/rf_arena_live.cpp
  ${K14RDR_SRC}/renderer_scene/rf_ring.cpp
  ${K14RDR_SRC}/renderer_scene/rf_props.cpp
  ${K14RDR_SRC}/renderer_scene/rf_screens.cpp
  ${K14RDR_SRC}/renderer_scene/live_flashes.cpp
  ${K14RDR_SRC}/renderer_scene/draw_lists.cpp
  ${K14RDR_SRC}/renderer_scene/live_maps.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_shadow.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_circles.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_props.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_e2_input.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_rim.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_chain.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_plane.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_rope.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_rope_input.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_prelight.cpp
  ${K14RDR_SRC}/renderer_scene/live_map_sweat.cpp
  ${K14RDR_SRC}/renderer_scene/frame_hooks.cpp
  ${K14RDR_SRC}/scene_live/crowd_contrib.cpp
  ${K14RDR_SRC}/scene_live/particle_contrib.cpp
  ${K14RDR_SRC}/scene_live/particle_reader.cpp
  ${K14RDR_SRC}/renderer_scene/live_particles.cpp
  ${K14RDR_SRC}/renderer_scene/crowd_ours.cpp
  ${K14RDR_SRC}/renderer_scene/crowd_cards_core.cpp
  ${K14RDR_SRC}/renderer_scene/crowd_cards.cpp
  ${K14RDR_SRC}/assets/crowd_body.cpp
  ${K14RDR_SRC}/renderer_scene/wrestler_ours.cpp
  ${K14RDR_SRC}/renderer_scene/caw_ours.cpp
  ${K14RDR_SRC}/assets/wrestler_roster.cpp
  ${K14RDR_SRC}/assets/arena_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/arena_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/arena_ours.cpp
  ${K14RDR_SRC}/renderer_scene/ui_file_index.cpp
  ${K14RDR_SRC}/renderer_scene/ui_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/ui_ours.cpp
  ${K14RDR_SRC}/renderer_scene/ui_quads.cpp
  ${K14RDR_SRC}/renderer_scene/ui_text_fonts.cpp
  ${K14RDR_SRC}/renderer_scene/ui_text_ours.cpp
  ${K14RDR_SRC}/assets/flash_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/flash_ours.cpp
  ${K14RDR_SRC}/assets/ring_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/ring_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/ring_ours.cpp
  ${K14RDR_SRC}/assets/prop_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/props_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/props_ours.cpp
  ${K14RDR_SRC}/renderer_scene/post_pass.cpp
  ${K14RDR_SRC}/renderer_scene/post_plan.cpp
  ${K14RDR_SRC}/renderer_scene/post_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/post_ours.cpp
  ${K14RDR_SRC}/assets/screen_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/screens_ours_core.cpp
  ${K14RDR_SRC}/renderer_scene/screens_ours.cpp
  ${K14RDR_SRC}/renderer_scene/movie_ours.cpp
  ${K14RDR_SRC}/assets/chcommon_proxy.cpp
  ${K14RDR_SRC}/renderer_scene/shadow_casters_core.cpp
  ${K14RDR_SRC}/renderer_scene/shadow_casters_ours.cpp
  ${K14RDR_SRC}/assets/crowd_prop_game_space.cpp
  ${K14RDR_SRC}/renderer_scene/crowd_props_ours.cpp
  ${K14RDR_SRC}/renderer_scene/rim_map_ours.cpp
  ${K14RDR_SRC}/renderer_scene/circle_shadows_ours.cpp
  ${K14RDR_SRC}/renderer_scene/plane_shadow_ours.cpp
  ${K14RDR_SRC}/renderer_scene/small_passes_ours.cpp
  ${K14RDR_SRC}/renderer_scene/rim_chain_ours.cpp
  ${K14RDR_SRC}/scene/spirv/scene_spirv_data_0.cpp
  ${K14RDR_SRC}/scene/spirv/scene_spirv_data_1.cpp
  ${K14RDR_SRC}/scene/spirv/scene_spirv_data_2.cpp
  ${K14RDR_SRC}/scene/spirv/scene_spirv_data_3.cpp
  ${K14RDR_SRC}/post/spirv/post_spirv_data.cpp)
target_compile_options(k14live PRIVATE "-iquote${K14RDR_SRC}" -ferror-limit=0 -ffp-contract=off)
target_include_directories(k14live PRIVATE ${REXSDK_DIR}/thirdparty/vulkan-headers/include ${REXSDK_DIR}/thirdparty)
target_link_libraries(k14live PRIVATE rex::runtime)
# Both libraries are linked into libmain.so (a shared library): their thread-locals and globals need PIC code (else ld.lld refuses
# the local-exec TLS relocations).
set_target_properties(k14rdr k14live PROPERTIES POSITION_INDEPENDENT_CODE ON)
