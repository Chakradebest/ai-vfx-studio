# Contributing

Read [docs/developer_guide/index.md](docs/developer_guide/index.md). Add a test with known ground truth for changes to tracking, solving or
export. State measured numbers, not impressions, for performance. Do not commit footage, models or generated clips. Check the license of
any new dependency and add it to `THIRD_PARTY_NOTICES.md` and `docs/dependencies.md`.

## Working from GitHub

GitHub is the main copy. A computer only needs a clone while you work, about 25 MB plus the installed libraries.

1. **Get the latest version:** `git clone https://github.com/Chakradebest/ai-vfx-studio.git`, or `git pull` in an existing clone.
2. **Install:** start `Start VFX Studio.cmd` or `./start-vfx-studio.sh`. Libraries come from uv's shared cache when they were downloaded before.
3. **Change and test:** see [the developer guide](docs/developer_guide/index.md). GitHub tests every push on Windows, macOS and Linux.
4. **Save:** commit and push. Never rewrite history that is already on GitHub.
5. **Clean up:** `uv run python scripts/clean.py` lists what can be made again, and removes it with `--apply`. It refuses while anything is not on GitHub.

No environment variables or secrets are needed. Optional variables: `VFX_STUDIO_HOME` (data folder), `VFX_STUDIO_MODELS` (AI models),
`VFX_STUDIO_FFMPEG`, `VFX_STUDIO_BLENDER`, `VFX_STUDIO_MPS=0`, `VFX_STUDIO_MUTE=1`. Git LFS is not used: the largest file is 4 MB.
