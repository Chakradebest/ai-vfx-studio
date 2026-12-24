; Inno Setup script: iscc /DVersion=0.1.1 packaging\windows.iss
; Installs for the current user, so no administrator rights are needed.
#ifndef Version
  #error Pass the version with /DVersion=
#endif

[Setup]
AppId={{6E0B7C52-3C0D-4B57-9A56-1D9B0B6C2F41}
AppName=VFX Studio
AppVersion={#Version}
AppVerName=VFX Studio {#Version}
AppPublisher=VFX Studio contributors
AppPublisherURL=https://github.com/Chakradebest/ai-vfx-studio
AppSupportURL=https://github.com/Chakradebest/ai-vfx-studio/issues
PrivilegesRequired=lowest
DefaultDirName={autopf}\VFX Studio
DisableProgramGroupPage=yes
DisableDirPage=no
UninstallDisplayIcon={app}\VFX Studio.exe
SetupIconFile=..\assets\icon.ico
LicenseFile=..\LICENSE
OutputDir=..\out
OutputBaseFilename=VFX-Studio-Windows-Setup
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
Source: "..\dist\VFX Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\VFX Studio"; Filename: "{app}\VFX Studio.exe"
Name: "{autodesktop}\VFX Studio"; Filename: "{app}\VFX Studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VFX Studio.exe"; Description: "Open VFX Studio"; Flags: nowait postinstall skipifsilent
