// PiPL resources for OnnxFX.aex: one per effect. Must match kSlots and the flags in ae_plugin.cpp.
#include "AEConfig.h"
#include "AE_EffectVers.h"

#ifndef AE_OS_WIN
	#include "AE_General.r"
#endif

resource 'PiPL' (16000) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Depth" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryDepth" },
#else
		CodeMacIntel64 { "EntryDepth" },
		CodeMacARM64 { "EntryDepth" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Depth" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16001) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Person Matte" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryMatte" },
#else
		CodeMacIntel64 { "EntryMatte" },
		CodeMacARM64 { "EntryMatte" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Person Matte" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16002) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Selfie Parts" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntrySelfie" },
#else
		CodeMacIntel64 { "EntrySelfie" },
		CodeMacARM64 { "EntrySelfie" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Selfie Parts" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16003) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Line Art" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryLineArt" },
#else
		CodeMacIntel64 { "EntryLineArt" },
		CodeMacARM64 { "EntryLineArt" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Line Art" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16004) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Object Matte" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryObject" },
#else
		CodeMacIntel64 { "EntryObject" },
		CodeMacARM64 { "EntryObject" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Object Matte" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16005) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Style" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryStyle" },
#else
		CodeMacIntel64 { "EntryStyle" },
		CodeMacARM64 { "EntryStyle" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Style" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16006) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Edges" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryEdges" },
#else
		CodeMacIntel64 { "EntryEdges" },
		CodeMacARM64 { "EntryEdges" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Edges" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16007) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Sky Matte" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntrySky" },
#else
		CodeMacIntel64 { "EntrySky" },
		CodeMacARM64 { "EntrySky" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Sky Matte" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16008) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Custom 1" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryCustom1" },
#else
		CodeMacIntel64 { "EntryCustom1" },
		CodeMacARM64 { "EntryCustom1" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Custom 1" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16009) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Custom 2" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryCustom2" },
#else
		CodeMacIntel64 { "EntryCustom2" },
		CodeMacARM64 { "EntryCustom2" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Custom 2" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16010) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Custom 3" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryCustom3" },
#else
		CodeMacIntel64 { "EntryCustom3" },
		CodeMacARM64 { "EntryCustom3" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Custom 3" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16011) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Custom 4" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryCustom4" },
#else
		CodeMacIntel64 { "EntryCustom4" },
		CodeMacARM64 { "EntryCustom4" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Custom 4" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16012) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Remove" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryRemove" },
#else
		CodeMacIntel64 { "EntryRemove" },
		CodeMacARM64 { "EntryRemove" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Remove" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16013) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Upscale" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryUpscale" },
#else
		CodeMacIntel64 { "EntryUpscale" },
		CodeMacARM64 { "EntryUpscale" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Upscale" },
		AE_Reserved_Info { 0 }
	}
};

resource 'PiPL' (16014) {
	{
		Kind { AEEffect },
		Name { "OnnxFX Track Matte" },
		Category { "OnnxFX" },
#ifdef AE_OS_WIN
		CodeWin64X86 { "EntryTrack" },
#else
		CodeMacIntel64 { "EntryTrack" },
		CodeMacARM64 { "EntryTrack" },
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { 34305 },	/* PF_VERSION(0, 1, 0, PF_Stage_RELEASE, 1), kVersion in ae_plugin.cpp */
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { 0x02000002 },	/* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
		AE_Effect_Global_OutFlags_2 { 0x08000000 },	/* SUPPORTS_THREADED_RENDERING */
		AE_Effect_Match_Name { "OnnxFX Track Matte" },
		AE_Reserved_Info { 0 }
	}
};
