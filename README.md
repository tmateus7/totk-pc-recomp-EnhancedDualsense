# TotK Recomp — HD Rumble & DualSense Haptics (Experimental)

An experimental fork of [TotK Recomp](https://github.com/valentderah/totk-pc-recomp) (`0.5.4`) integrating [RenHDrum](https://github.com/trzz1214/RenHDrum) `v0.8.1` HD Rumble, audio-driven DualSense VCM haptics, game-reactive adaptive triggers, independent subsystem toggles, and controller speaker routing.

> [!NOTE]
> **Work in progress / AI-assisted.** These changes are pending and under active testing. Please do not report issues from this fork to upstream TotK Recomp or RenHDrum.
>
> **No game files are included.** You need your own legally obtained copy of *The Legend of Zelda: Tears of the Kingdom*.

## What this fork adds

### Authentic HD Rumble (RenHDrum v0.8.1)
Integrates `renhdrum.dll` / `librenhdrum-linux-x64.so` for native Switch HD Rumble translation and controller-specific haptics (`hd_rumble = 1` by default, with live fallback to built-in two-motor rumble):
- **Nintendo Switch Pro / Switch 2 Pro** (USB and Bluetooth, with Detailed 5 ms / Compatible modes)
- **Sony DualSense** (VCM HD Haptics / HD Haptics+, adaptive triggers, and controller speaker over USB and Bluetooth)
- **Xbox One S / Series** (impulse triggers)
- **Steam Controller (2026)** (`Grips · Experimental` HD Rumble)

### Enhanced Haptics (`haptics_mode`)
Switchable live in the in-game **Controls** menu (`F1`) or `totk.ini`:
- **`Vanilla` (`vanilla`):** Uses only the game's native Switch HD Rumble packets, with no custom adaptive triggers or VCM overlays.
- **`Extended Haptics` (`extended`, default):** Enables custom adaptive trigger profiles, audio-driven VCM haptic overlays, and controller speaker routing.

### Independent Subsystem Toggles
Even when `HD Rumble` and `Extended Haptics` are active, each DualSense subsystem can be toggled `On`/`Off` independently in the **Controls** menu and `totk.ini`:
- **Haptics (`haptics_body`):** Gates HD Rumble and enhanced voice-coil body haptics independently from triggers and speaker.
- **Adaptive triggers (`haptics_adaptive_triggers`):** Gates game-aware DualSense L2/R2 adaptive trigger resistance and impulse effects (with **Trigger strength** `25%`–`100%` via `hd_rumble_dualsense_trigger_strength` directly below).
- **Trigger vibration (`haptics_trigger_vibration`):** Gates rumble-driven trigger vibration and trigger kick (including shield impacts and arrow release) independently—works even when `Adaptive triggers` is `Off`.
- **Speaker (`haptics_speaker`):** Mutes or unmutes controller speaker routing cleanly without clearing your `speaker_routing` preference.

### Game-Reactive Adaptive Triggers & Audio-Driven VCM Haptics
- **Bow draw (R2)** and **Shield / Guard (L2)** resistance, shield impact edges, and Zonai Flame Emitter / Cannon charge & launch feedback, automatically relaxing triggers during menus and dialogue.
- **Audio mixer sound classification** (`WEAPON`, `HIT`, `PICKUP`, `UI`, `DEVICE`, `ALERT`) driving DualSense VCM haptics alongside native Switch HD Rumble packets—including a smooth continuous Fuse haptic bed with additive object impacts and tactile bush-sprint collisions.

### Controller Speaker Routing (`speaker_routing`)
Available when HD Rumble and Extended Haptics are active (switchable live):
- **`Game + Controller` (`both`, default):** Plays routed effects—such as Purah Pad, Zonai abilities (Ultrahand, Fuse, Recall, Ascend, Autobuild), and low-battery alerts—on both game audio and the controller speaker.
- **`Controller Only` (`controller`):** Sends routed effects exclusively to the controller speaker, automatically falling back to game audio if headphones are connected or speaker volume is `0`.
- **`Game Only` (`game`):** Keeps all audio on the main game output.
- Includes `RenHDrum` `0.8.1` speaker gain compensation with smooth soft-limiting, plus live **Controller speaker preset** (`Minimal` / `Standard` / `Extended`) and **Controller speaker volume** (`0`–`200%`).

### In-Game Controls Menu & Setup
- The **F1 Controls** menu adds live controls for `HD Rumble`, `Enhanced haptics`, independent subsystem toggles, `Controller speaker`, `Rumble type` (`Standard` / `HD Haptics` / `HD Haptics+`), active-controller `Advanced` settings, `Other controllers` for 2+ controller setups, and a live haptic test—localized across all 12 in-game menu languages.
- All controller and RenHDrum settings are persisted directly in `totk.ini` (no separate `renhdrum.ini` is generated).
- **TotK Setup (`--renhdrum`)** includes an optional **Download RenHDrum HD Rumble** checkbox to fetch pinned `RenHDrum v0.8.1` (`renhdrum.dll` on Windows, `librenhdrum-linux-x64.so` on Linux) from GitHub during installation (while keeping any existing library in your install folder).

## Known Issues (`enhanced-alpha-1`)

- **L Ability Wheel (`L` Wheel) haptics timing/sync:** Radial sector ticks can occasionally trigger slightly ahead of the visual highlight transition or feel out of sync with the UI cursor during fast wheel navigation (to be revisited in a future pass).

## Credits & Licenses

- **[TotK Recomp](https://github.com/valentderah/totk-pc-recomp)** — upstream static recompilation project (MIT)
- **[RenHDrum](https://github.com/trzz1214/RenHDrum)** v0.8.1 by Three-Dola — HD Rumble and DualSense haptics library (MIT OR Apache-2.0)
  - UI and TotK HD Haptics+ integration based on [RenHDrum TotK HD Haptics+ integration](https://github.com/trzz1214/RenHDrum/blob/main/docs/integration/totk-hd-haptics-plus-changes.md)

See [THIRD_PARTY_NOTICES.md](https://github.com/tmateus7/totk-pc-recomp-EnhancedDualsense/blob/feat/dualsense-enhanced-haptics/THIRD_PARTY_NOTICES.md) and [LICENSE](https://github.com/tmateus7/totk-pc-recomp-EnhancedDualsense/blob/feat/dualsense-enhanced-haptics/LICENSE) for full license details. TotK Recomp is an independent, non-commercial fan project, not affiliated with or endorsed by Nintendo.
