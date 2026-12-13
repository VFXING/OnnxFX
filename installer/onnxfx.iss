; OnnxFX installer (Inno Setup 6). Built by scripts\package.ps1, which passes MyVersion, BundleDir and AdobeSrc.
; Two parts, each optional:
;   OpenFX:          OnnxFX.ofx.bundle in the standard OpenFX folder
;   After Effects /  the OnnxFX folder in Adobe's shared MediaCore plug-in folder, which both apps scan
;   Premiere Pro:    (read from the registry, as Adobe documents; default ...\Adobe\Common\Plug-ins\7.0\MediaCore)
; Other plug-ins in those folders are never touched.
; Effects the user added in %APPDATA%\OnnxFX\effects are left alone, also on uninstall.

#ifndef MyVersion
  #define MyVersion "0.0.0"
#endif
#ifndef BundleDir
  #define BundleDir "..\dist\OnnxFX.ofx.bundle"
#endif
#ifndef AdobeSrc
  #define AdobeSrc "..\dist\OnnxFX-Adobe\OnnxFX"
#endif

[Setup]
AppId={{6F1C3B52-9A4E-4D2B-8C1A-0E5F7B3D9A61}
AppName=OnnxFX
AppVersion={#MyVersion}
AppPublisher=OnnxFX contributors
AppPublisherURL=https://github.com/VFXING/OnnxFX
AppSupportURL=https://github.com/VFXING/OnnxFX/issues
LicenseFile=..\LICENSE
DefaultDirName={commoncf}\OFX\Plugins\OnnxFX.ofx.bundle
DisableDirPage=yes
DisableProgramGroupPage=yes
UsePreviousAppDir=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
; /CURRENTUSER /DIR=... /COMPONENTS=ofx installs the OpenFX part without admin, for testing or for hosts
; pointed at it with OFX_PLUGIN_PATH. The Adobe part always needs admin (it goes into Program Files).
PrivilegesRequiredOverridesAllowed=commandline
CloseApplications=yes
RestartApplications=no
Compression=lzma2/max
SolidCompression=yes
OutputBaseFilename=OnnxFX-{#MyVersion}-win64-setup
UninstallDisplayName=OnnxFX {#MyVersion}
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
FinishedLabel=OnnxFX is installed.%n%nRestart your apps. In DaVinci Resolve, Fusion and Natron the effects are under OpenFX, in the OnnxFX group. In After Effects they are under Effect > OnnxFX, and in Premiere Pro under Video Effects > Plugins > OnnxFX.%n%nTo add your own models, put a folder with a manifest.json in %APPDATA%\OnnxFX\effects. In After Effects and Premiere Pro they appear as OnnxFX Custom 1 to 4 (the manifest picks one with "adobe_slot"). See the project page for the format.

[Types]
Name: "full"; Description: "All hosts"
Name: "custom"; Description: "Choose hosts"; Flags: iscustom

[Components]
Name: "ofx"; Description: "OpenFX: DaVinci Resolve, Fusion, Natron and other OpenFX hosts"; Types: full custom
Name: "adobe"; Description: "Adobe After Effects and Premiere Pro"; Types: full custom

[InstallDelete]
; Replace the previous version's files completely (inside our own folders only).
Type: filesandordirs; Name: "{app}\Contents"; Components: ofx
Type: filesandordirs; Name: "{code:AdobeDir}"; Components: adobe

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Components: ofx; Flags: ignoreversion recursesubdirs createallsubdirs
; The Adobe part takes the effects and licence texts from the same source files as the bundle, so the
; installer stores the models once.
Source: "{#AdobeSrc}\OnnxFX.aex"; DestDir: "{code:AdobeDir}"; Components: adobe; Flags: ignoreversion
Source: "{#AdobeSrc}\*.bin"; DestDir: "{code:AdobeDir}"; Components: adobe; Flags: ignoreversion
Source: "{#BundleDir}\Contents\Resources\effects\*"; DestDir: "{code:AdobeDir}\effects"; Components: adobe; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#BundleDir}\Contents\Resources\licenses\*"; DestDir: "{code:AdobeDir}\licenses"; Components: adobe; Flags: ignoreversion recursesubdirs createallsubdirs

[UninstallDelete]
Type: dirifempty; Name: "{app}"
Type: dirifempty; Name: "{code:AdobeDir}"

[Code]
// Adobe's shared plug-in folder, scanned by After Effects and Premiere Pro.
// /ADOBEDIR=<folder> replaces it, for testing the installer without admin rights.
function AdobeDir(Param: String): String;
begin
  Result := ExpandConstant('{param:ADOBEDIR|}');
  if Result = '' then
    if not RegQueryStringValue(HKLM64, 'SOFTWARE\Adobe\Premiere Pro\CurrentVersion', 'Plug-InsDir', Result) or (Result = '') then
      Result := ExpandConstant('{commonpf64}\Adobe\Common\Plug-ins\7.0\MediaCore');
  Result := AddBackslash(Result) + 'OnnxFX';
end;
