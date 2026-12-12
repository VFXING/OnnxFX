; OnnxFX installer (Inno Setup 6). Built by scripts\package.ps1, which passes MyVersion and BundleDir.
; Installs only OnnxFX.ofx.bundle into the standard OpenFX folder; other plug-ins there are never touched.
; Effects the user added in %APPDATA%\OnnxFX\effects are left alone, also on uninstall.

#ifndef MyVersion
  #define MyVersion "0.0.0"
#endif
#ifndef BundleDir
  #define BundleDir "..\dist\OnnxFX.ofx.bundle"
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
; /CURRENTUSER /DIR=... installs without admin, for testing or for hosts pointed at it with OFX_PLUGIN_PATH.
PrivilegesRequiredOverridesAllowed=commandline
CloseApplications=yes
RestartApplications=no
Compression=lzma2/max
SolidCompression=yes
OutputBaseFilename=OnnxFX-{#MyVersion}-win64-setup
UninstallDisplayName=OnnxFX {#MyVersion} (OpenFX plug-in)
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
FinishedLabel=OnnxFX is installed.%n%nRestart DaVinci Resolve, Fusion or Natron. The effects are listed under OpenFX, in the OnnxFX group.%n%nTo add your own models, put a folder with a manifest.json in %APPDATA%\OnnxFX\effects. See the project page for the format.

[InstallDelete]
; Replace the previous version's files completely (inside our own bundle only).
Type: filesandordirs; Name: "{app}\Contents"

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[UninstallDelete]
Type: dirifempty; Name: "{app}"


