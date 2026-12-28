#!/bin/sh
# Builds out/VFX-Studio-Linux-x64.deb from dist/VFX Studio. Usage: packaging/linux_deb.sh <version> [light]
set -e
if [ "$2" = light ]; then name="VFX Studio Light" id=vfx-studio-light file=VFX-Studio-Light-Linux-x64; else name="VFX Studio" id=vfx-studio file=VFX-Studio-Linux-x64; fi
cd "$(dirname "$0")/.."
root=build/deb
rm -rf "$root"
mkdir -p "$root/DEBIAN" "$root/opt" "$root/usr/bin" "$root/usr/share/applications" "$root/usr/share/icons/hicolor/512x512/apps" out
cp -a "dist/$name" "$root/opt/$id"
ln -s "/opt/$id/$name" "$root/usr/bin/$id"
cp assets/icon.png "$root/usr/share/icons/hicolor/512x512/apps/$id.png"
cat > "$root/usr/share/applications/$id.desktop" <<D
[Desktop Entry]
Type=Application
Name=$name
Comment=Camera tracking, masking and depth for Blender
Exec=$id %f
Icon=$id
Categories=AudioVideo;Video;Graphics;
Terminal=false
D
cat > "$root/DEBIAN/control" <<D
Package: $id
Version: $1
Architecture: amd64
Maintainer: VFX Studio contributors <174377594+Chakradebest@users.noreply.github.com>
Homepage: https://github.com/Chakradebest/ai-vfx-studio
Section: video
Priority: optional
Installed-Size: $(du -sk "$root/opt" | cut -f1)
Depends: libc6 (>= 2.35), libegl1, libgl1, libopengl0, libxkbcommon0, libxkbcommon-x11-0, libdbus-1-3, libfontconfig1, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-xinerama0
Recommends: libportaudio2
Description: Camera tracking, masking and depth for Blender
 Turns a video into a camera-tracked 3D scene for Blender, so that real
 objects in the footage can cover 3D objects. Works on this computer only.
D
find "$root" -type d -exec chmod 755 {} +
dpkg-deb --root-owner-group -Zxz -z3 --build "$root" "out/$file.deb"
