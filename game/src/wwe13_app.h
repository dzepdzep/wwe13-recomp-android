// wwe13 - app on the new ReXGlue SDK (Android port, slim).
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string_view>

#if defined(__ANDROID__)
#include <SDL3/SDL_messagebox.h>
#endif

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/rex_app.h>
#include <rex/ui/imgui_dialog.h>

#include "game_version_check.h"
#include "scene_aa.h"
#include "scene_resolution.h"
#include "shader_cache_seed.h"

#if defined(WWE13_K14_READER)
// 2K14's owner mode (--wwe2k14_rdr_owner): their renderer (the live reader, k14rdr) draws and presents to the window, the SDK's
// presentation is detached and its command processor only answers the game's fences and flips (gpu_no_draw). The glue below is
// 2K14's wwe2k14_app.h (android-v0.4.4) OnPreSetup / OnPostSetup owner blocks, stream build, without the 2K14-only extras.
#include <rex/ui/window.h>
#include "../k14rdr/src/android_surface_events.h"
#include "../k14rdr/src/renderer_game/owner_globals.h"
#include <functional>
#include <rex/ui/immediate_drawer.h>
namespace wwe13 {
void ApplyK14RendererChoice();                                       // d3d_layer_glue.cpp
std::unique_ptr<rex::ui::ImmediateDrawer> CreateK14OverlayDrawer();  // d3d_layer_glue.cpp
void InstallK14OverlayPaint(std::function<void(std::function<void()>)> post, rex::ui::Window* window, rex::ui::ImGuiDrawer* imgui);
}
#endif

namespace rex::ui { class ImGuiDialog; class ImGuiDrawer; }
namespace wwe13 {
rex::ui::ImGuiDialog* CreateModsHint(rex::ui::ImGuiDrawer* drawer);
void InitializeEdramTilesForSceneResolution();
void ApplyNativeRendererSettings();
void StartFrameStats();
}

class Wwe13App : public rex::ReXApp {
 public:
  using rex::ReXApp::ReXApp;

  static std::unique_ptr<rex::ui::WindowedApp> Create(rex::ui::WindowedAppContext& ctx) {
    return std::unique_ptr<Wwe13App>(new Wwe13App(ctx, "wwe13", PPCImageConfig));
  }


  void OnConfigurePaths(rex::PathConfig& paths) override {
    game_data_root_ = paths.game_data_root;
    user_data_root_ = paths.user_data_root;
    game_file_check_result_ = wwe13::CheckSupportedGameFiles(paths.game_data_root);
  }

  void OnPreSetup(rex::RuntimeConfig& config) override {
    (void)config;
#if defined(WWE13_K14_READER)
    wwe13::ApplyK14RendererChoice();  // the launcher's switch (WWE13_RENDERER_2K14=1) and owner mode's option set
    if (K14Owner()) {
      config.present_detached = true;
      rex::cvar::SetFlagByName("wwe2k14_rdr_capture", "true");
      rex::cvar::SetFlagByName("wwe2k14_rdr_live", "true");
      REXLOG_INFO("[rdr][owner] owner mode: 2K14's renderer presents; the SDK's presentation is detached");
    }
#endif
    wwe13::InitializeSceneResolutionOption();
    wwe13::InitializeEdramTilesForSceneResolution();
    wwe13::InitializeSceneAaOption();
    wwe13::SeedShaderCache(user_data_root_);
    const char* env = std::getenv("WWE13_DEPTH_F24_CONVERT");
    if (env == nullptr || std::strcmp(env, "0") != 0) {
      rex::cvar::SetFlagByName("depth_float24_convert_in_pixel_shader", "true");
    }
    wwe13::ApplyNativeRendererSettings();
    wwe13::StartFrameStats();
  }

  void OnPostSetup() override {
    wwe13::ApplyUiC0RemapSetting();  // 480p / 576p: the 2D remap (the GPU plugin's cvar exists only now)
#if defined(WWE13_K14_READER)
    OnPostSetupK14Owner();
#endif
  }

#if defined(WWE13_K14_READER)
  void OnPostSetupK14Owner() {
    if (!K14Owner()) return;
    if (window()) {
      // The window the new renderer presents to; on Android its ANativeWindow is replaced after the background, so the swapchain asks
      // for the current one (g_owner_window_source) and follows SDL's app-state events.
      wwe2k14::rdr_reader::g_owner_window = window()->GetNativeWindowHandle();
#if defined(__ANDROID__)
      wwe2k14::rdr_reader::g_owner_window_source = [](void* user) -> void* {
        return static_cast<rex::ui::Window*>(user)->GetNativeWindowHandle();
      };
      wwe2k14::rdr_reader::g_owner_window_source_user = window();
#endif
      wwe2k14::android_surface_events::Install();
      REXLOG_INFO("[rdr][owner] window {} handed to the new renderer", wwe2k14::rdr_reader::g_owner_window);
    } else {
      REXLOG_ERROR("[rdr][owner] no window: the new renderer has nothing to present to");
    }
    // The app's dialogs (FPS counter, prompts): painted on the UI thread once per game present, drawn by the new renderer.
    wwe13::InstallK14OverlayPaint([this](std::function<void()> f) { app_context().CallInUIThread(std::move(f)); }, window(),
                                  imgui_drawer());
    // The old path keeps answering the game's fences and flips but draws nothing. Here, not in OnPreSetup: the GPU plugin that
    // defines the switch is loaded after OnPreSetup. Left alone if set on the command line.
    if (rex::cvar::GetFlagSource("gpu_no_draw") == rex::cvar::Source::kDefault) {
      const bool set = rex::cvar::SetFlagByName("gpu_no_draw", "true");
      REXLOG_INFO("[rdr][owner] the old path draws nothing (gpu_no_draw {})", set ? "on" : "NOT FOUND: the old path still draws");
    }
  }

  // Owner mode: the SDK presenter is detached, so the app's dialogs need our own immediate drawer (2K14 overlay_drawer.h).
  std::unique_ptr<rex::ui::ImmediateDrawer> OnCreateImmediateDrawer() override {
    if (!K14Owner()) return nullptr;
    return wwe13::CreateK14OverlayDrawer();
  }
#endif

  void OnCreateDialogs(rex::ui::ImGuiDrawer* drawer) override { mods_hint_.reset(wwe13::CreateModsHint(drawer)); }

  void OnPreLaunchModule() override {
    if (game_file_check_result_ == wwe13::GameFileCheckResult::kSupported) return;
    wwe13::ShowUnsupportedGameFilesMessage(game_file_check_result_);
#if defined(__ANDROID__)
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "WWE '13",
                             "The game files are not a supported WWE '13 title update 2.0.1.0 set.",
                             nullptr);
#endif
  }

 private:
#if defined(WWE13_K14_READER)
  static bool K14Owner() { return rex::cvar::GetFlagByName("wwe2k14_rdr_owner") == "true"; }
#endif
  std::unique_ptr<rex::ui::ImGuiDialog> mods_hint_;
  std::filesystem::path game_data_root_;
  std::filesystem::path user_data_root_;
  wwe13::GameFileCheckResult game_file_check_result_ = wwe13::GameFileCheckResult::kSupported;
};
