// Internal scene-resolution player option.
#pragma once

namespace wwe13 {

// Samples WWE13_INTERNAL_RES and reports the selected option once during app startup.
void InitializeSceneResolutionOption();

// The 2D remap for 480p / 576p (wwe13_ui_c0_remap), again after setup: the GPU plugin that defines the cvar is loaded after
// OnPreSetup, so the set in InitializeSceneResolutionOption finds no cvar. Call from OnPostSetup.
void ApplyUiC0RemapSetting();

}  // namespace wwe13
