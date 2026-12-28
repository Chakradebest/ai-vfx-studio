; Inno Setup script: iscc /DVersion=0.2.0 [/DLight] packaging\windows.iss
; Installs for the current user, so no administrator rights are needed.
#ifndef Version
  #error Pass the version with /DVersion=
#endif
#ifdef Light
  #define AppTitle "VFX Studio Light"
  #define SetupFile "VFX-Studio-Light-Windows-Setup"
  #define SetupId "{{A2C1F6D4-8E57-4F0B-9B1E-5C7D2E90B6A3}"
#else
  #define AppTitle "VFX Studio"
  #define SetupFile "VFX-Studio-Windows-Setup"
  #define SetupId "{{6E0B7C52-3C0D-4B57-9A56-1D9B0B6C2F41}"
#endif

[Setup]
AppId={#SetupId}
AppName={#AppTitle}
AppVersion={#Version}
AppVerName={#AppTitle} {#Version}
AppPublisher=VFX Studio contributors
AppPublisherURL=https://github.com/Chakradebest/ai-vfx-studio
AppSupportURL=https://github.com/Chakradebest/ai-vfx-studio/issues
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppTitle}
DisableProgramGroupPage=yes
DisableDirPage=no
UninstallDisplayIcon={app}\{#AppTitle}.exe
SetupIconFile=..\assets\icon.ico
LicenseFile=..\LICENSE
OutputDir=..\out
OutputBaseFilename={#SetupFile}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"; Flags: unchecked

[InstallDelete]
; Files of an older version must not mix with the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\{#AppTitle}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppTitle}"; Filename: "{app}\{#AppTitle}.exe"
Name: "{autodesktop}\{#AppTitle}"; Filename: "{app}\{#AppTitle}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppTitle}.exe"; Description: "Open {#AppTitle}"; Flags: nowait postinstall skipifsilent
