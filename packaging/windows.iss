; Inno Setup script: iscc /DVersion=0.2.0 [/DLight] packaging\windows.iss
; Installs for the current user, so no administrator rights are needed.
#ifndef Version
  #error Pass the version with /DVersion=
#endif
#ifdef Light
  #define Name "VFX Studio Light"
  #define File "VFX-Studio-Light-Windows-Setup"
  #define Id "{{A2C1F6D4-8E57-4F0B-9B1E-5C7D2E90B6A3}"
#else
  #define Name "VFX Studio"
  #define File "VFX-Studio-Windows-Setup"
  #define Id "{{6E0B7C52-3C0D-4B57-9A56-1D9B0B6C2F41}"
#endif

[Setup]
AppId={#Id}
AppName={#Name}
AppVersion={#Version}
AppVerName={#Name} {#Version}
AppPublisher=VFX Studio contributors
AppPublisherURL=https://github.com/Chakradebest/ai-vfx-studio
AppSupportURL=https://github.com/Chakradebest/ai-vfx-studio/issues
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#Name}
DisableProgramGroupPage=yes
DisableDirPage=no
UninstallDisplayIcon={app}\{#Name}.exe
SetupIconFile=..\assets\icon.ico
LicenseFile=..\LICENSE
OutputDir=..\out
OutputBaseFilename={#File}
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
Source: "..\dist\{#Name}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\{#Name}.exe"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\{#Name}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Name}.exe"; Description: "Open {#Name}"; Flags: nowait postinstall skipifsilent
