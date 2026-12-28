// Adapted from MacNativeGames games/totk/runtime/audio_mixer.c @ b75be8c (MIT, Copyright (c) 2026 MacNativeGames
// contributors): the mixing stage (voice decode and resampling, splitters, mixes, effects, sinks) and the IAudioDevice
// service. The CoreAudio output is replaced by SDL3 audio. Effect algorithms follow
// Ryujinx.Audio (MIT, Copyright (c) Ryujinx Team and Contributors).
//
// Per 5 ms frame the render thread (audren.c, renderer lock held) decodes every started voice (PCM8/16/24/32, float,
// DSP-ADPCM) along the sample path the voice clock consumes, resamples it linearly, runs the voice biquads, scales it
// into its destination mix, folds the submixes, runs the mix effects and writes the device sink's mix (stereo, or 5.1
// with TOTK_AUDIO_CHANNELS, output_channels) into a single-producer single-consumer ring. The SDL audio thread drains
// that ring without taking any lock: an empty ring
// plays silence and never blocks the render thread or the guest. TOTK_AUDIO=none (or TOTK_AUDIO_OFF) mixes without a
// device; TOTK_AUDIO_PREFILL_MS (0..500, default 20, 60 on Linux) is the queued audio the output waits for after start or underrun.
// The device's clock paces the render thread, as the audio hardware paces the Switch's DSP (audio_mixer_pace_ns): a
// frame is rendered when the ring holds less than the output target, max(prefill, two device periods), so the queue and
// the delay from the game to the speakers stay there and the host and device clocks cannot drift apart. LASRecomp and
// SavageWindRecomp pace their renderers by the SDL stream the same way. Without a device, while the renderer is
// stopped and while the device takes nothing (a stall), the render thread keeps real time on its own timer; what piled
// up meanwhile is skipped on the SDL thread once the device resumes (more than QUEUE_SLACK_MS above the target plus the
// device's request), as MacNativeGames' audio_mixer.c trims its ring after a device stall.
#include <ctype.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "cfg.h"
#include "audio_effects.h"
#include "audio_reverb.h"
#include "audio_cat.h"
#include "audren.h"
#include "host.h"
#include "input.h"
#include "ipc.h"
#include "sysinfo.h"
#include "totk_trigger.h"
#ifdef _WIN32
#include "renhdrum_recomp_bridge.h"
#endif

#define MAX_FRAME 1024
#define RING_FRAMES 16384            // output frames, about 340 ms at 48 kHz
#define OUT_MAX 6                    // output channels at most: 5.1
#define QUEUE_SLACK_MS 40            // queued audio above the target plus the device's request that ring_pull skips
#define STALL_MS 50                  // the device took nothing this long (at least 4 periods): the timer paces
#define SPLITTER_UNUSED 0xffffffffu
#define dm_guest_write_prepare(p, n) ((void)(p), (void)(n))   // guest memory is plain host memory on Windows

typedef struct { float vol[24]; int32_t dest; uint8_t used; AudrenBiquadFloat biquads[2]; float state[2][2]; } SplitDest;
typedef struct { int32_t ndest; int32_t *ids; } SplitInfo;
typedef struct {
    Reverb3d *reverb; Reverb3dParam param; int pending;
    float *delay, detector[6], compression[6], peak[6], minimum[6]; int position[6], delay_max, channels;
    AudioEffectDsp *dsp; unsigned type; uint8_t wire[160];
    float biquad_z[6][2], numerator[3], denominator[2]; uint8_t biquad_channels;
} EffectState;
typedef struct Mixer {
    float *buf; int nbuf, frame;
    int *offset;                                   // first mix buffer of each mix id
    SplitInfo *split; int nsplit; SplitDest *dest; int ndest;
    SDL_AudioStream *stream; _Atomic int device_ok; int audio_init, rate;  // stream: output_open's, then the output worker's alone
    SDL_AudioDeviceID open_id, failed_id;          // the device the stream plays on; the last one that failed to open
    PlatThread *worker; PlatEvent wake;            // output_worker, NULL until a device is chosen; wake: a cfg change
    _Atomic int worker_quit; unsigned watch_ver;   // watch_ver: the render thread's last cfg_version (output_watch)
    int channels;                                  // output channels, 2 or 6 (output_channels)
    float ring[RING_FRAMES * OUT_MAX];
    _Atomic uint64_t wr, rd, underruns, overruns, missing_frames, callback_frames, callback_nonzero, skipped_frames;
    _Atomic int playing; int ready;                // ready: the callback's own state
    int target, period;                            // output target and device period, frames (output_open)
    uint64_t stall_ns;
    _Atomic uint64_t pulled_ns;                    // kern_now_ns of the device's last request, 0 before the first
    _Atomic uint64_t flush_until; _Atomic unsigned stop_epoch; unsigned callback_epoch;
    EffectState *effect; int *effect_order; unsigned effect_reported;
    uint64_t *sink_address; uint32_t *sink_size, *sink_offset, *sink_old, *sink_written;
    unsigned reported;                             // one-time reports
    float voice_scratch[6][MAX_FRAME], filter_scratch[MAX_FRAME], output_scratch[MAX_FRAME * OUT_MAX];
    double level_sum, level_peak; uint64_t level_count, level_frames; int first_sound_logged;
    int prefill;                                   // render blocks
} Mixer;

static _Atomic float device_volume = 1.0f;

// TOTK_VOLUME: the player's volume in percent (0..100) on top of the game's own; a live setting (the
// menu), parsed again when cfg_version changes. Render thread only.
static float host_volume(void) {
    static float v = 1.0f;
    static unsigned seen = ~0u;
    unsigned ver = cfg_version();
    if (ver == seen) return v;
    seen = ver;
    double pct = cfg_double("TOTK_VOLUME");
    v = (float)((pct < 0 ? 0 : pct > 100 ? 100 : pct) / 100);
    return v;
}

// TOTK_VOLUME_MUSIC / _SFX / _VOICE: per-category volumes in percent on top of TOTK_VOLUME, live like it. Render thread
// only.
static float category_volume(int cat) {
    static const char *const names[4] = {NULL, "TOTK_VOLUME_MUSIC", "TOTK_VOLUME_SFX", "TOTK_VOLUME_VOICE"};
    static float v[4] = {1, 1, 1, 1};
    static unsigned seen = ~0u;
    unsigned ver = cfg_version();
    if (ver != seen) {
        seen = ver;
        for (int k = 1; k < 4; k++) {
            double pct = cfg_double(names[k]);
            v[k] = (float)((pct < 0 ? 0 : pct > 100 ? 100 : pct) / 100);
        }
    }
    return v[cat >= AUDIO_CAT_MUSIC && cat <= AUDIO_CAT_VOICE ? cat : AUDIO_CAT_SFX];
}

// What the voice plays (audio_cat.c): an ADPCM voice by its coefficient table, any voice by the newest loaded or decoded
// range holding its current wave buffer, else effects. Kept per voice until it moves to another buffer or table, so a
// table lookup runs once per wave buffer, not once per frame. The counts feed category_report.
static uint64_t cat_counts[4], cat_by_coef, cat_by_range, cat_ns;
static int voice_category(ServerVoice *v) {
    uint64_t addr = v->buffers[v->index].address, extra = v->in.extra_address;
    if (v->cat && v->cat_address == addr && v->cat_extra == extra) return v->cat;
    uint64_t t0 = kern_now_ns();
    int cat = AUDIO_CAT_UNKNOWN;
    if (v->in.sample_format == FMT_ADPCM) cat = audio_cat_lookup_coef(extra, v->in.extra_size);
    if (cat != AUDIO_CAT_UNKNOWN) cat_by_coef++;
    else if ((cat = audio_cat_lookup(addr)) != AUDIO_CAT_UNKNOWN) cat_by_range++;
    else cat = AUDIO_CAT_SFX;
    cat_counts[cat]++;
    v->cat = (uint8_t)cat;
    v->cat_address = addr;
    v->cat_extra = extra;
    cat_ns += kern_now_ns() - t0;
    return cat;
}

// While a category volume is set, once a minute: how the wave buffers played were classified and what it cost.
static void category_report(void) {
    static uint64_t next;
    uint64_t now = kern_now_ns();
    if (!next) next = now + 60000000000ull;
    if (now < next) return;
    next = now + 60000000000ull;
    uint64_t n = cat_counts[AUDIO_CAT_MUSIC] + cat_counts[AUDIO_CAT_SFX] + cat_counts[AUDIO_CAT_VOICE];
    rt_log("audio: categories over the last minute: %llu wave buffers, music %llu, sfx %llu, voice %llu; by coefficients "
           "%llu, by address %llu, unmatched (played as sfx) %llu; %.1f us classifying",
           (unsigned long long)n, (unsigned long long)cat_counts[AUDIO_CAT_MUSIC],
           (unsigned long long)cat_counts[AUDIO_CAT_SFX], (unsigned long long)cat_counts[AUDIO_CAT_VOICE],
           (unsigned long long)cat_by_coef, (unsigned long long)cat_by_range,
           (unsigned long long)(n - cat_by_coef - cat_by_range), cat_ns / 1000.0);
    audio_cat_log_tables();
    memset(cat_counts, 0, sizeof cat_counts);
    cat_by_coef = cat_by_range = cat_ns = 0;
}

#ifdef _WIN32
#define RH_SND_LOG_CAP 4096
typedef struct {
    uint32_t crc;
    uint64_t count;
    uint8_t cls;
} RhSndLogEntry;

static PlatMutex rh_log_lock = PLAT_MUTEX_INIT;
static RhSndLogEntry rh_log_entries[RH_SND_LOG_CAP];
static int rh_log_entry_n;
static uint64_t rh_log_pushed_frames;
static uint64_t rh_log_class_counts[16];
static int rh_log_env = -1;
static int rh_log_atexit_set;
static int rh_log_reported_any;
static int rh_log_snd_lines;
static _Atomic uint64_t g_blood_moon_ns;
static _Atomic uint64_t g_hazard_ns[7];
static _Atomic uint32_t g_hazard_live_mask;
static uint32_t g_haz_prev_live_mask;
static uint32_t g_haz_prev_oneshot_mask;
static _Atomic uint64_t g_low_hp_pulse_ns;

uint64_t audio_mixer_blood_moon_ns(void) { return atomic_load_explicit(&g_blood_moon_ns, memory_order_acquire); }

static int audio_hazard_rank(int h) {
    switch (h) {
    case AUDIO_HAZARD_GLOOM:  return 6;
    case AUDIO_HAZARD_FIRE:   return 5;
    case AUDIO_HAZARD_SHOCK:  return 4;
    case AUDIO_HAZARD_FREEZE: return 3;
    case AUDIO_HAZARD_HEAT:   return 2;
    case AUDIO_HAZARD_COLD:   return 1;
    default:                  return 0;
    }
}

static uint64_t audio_hazard_ttl_ns(int h) {
    switch (h) {
    case AUDIO_HAZARD_SHOCK:  return 400000000ull;  /* 400 ms: brief electric zap */
    case AUDIO_HAZARD_HEAT:   return 550000000ull;  /* 550 ms: trimmed thermal persistence */
    case AUDIO_HAZARD_COLD:   return 550000000ull;  /* 550 ms: trimmed thermal persistence */
    case AUDIO_HAZARD_FIRE:   return 650000000ull;  /* 650 ms: trimmed burn/flame persistence */
    case AUDIO_HAZARD_FREEZE: return 650000000ull;  /* 650 ms: trimmed ice/freeze persistence */
    case AUDIO_HAZARD_GLOOM:  return 950000000ull;  /* 950 ms: one crimson pulse cycle */
    default:                  return 0ull;
    }
}

/* Clear thermally opposite hazards and any non-live lower/older slots so stale freeze/cold/etc.
 * never flash after a higher or newer hazard (such as fire) ends. */
static void audio_hazard_supersede(int h, uint64_t ref_ns, uint32_t live_mask) {
    if (h == AUDIO_HAZARD_FIRE || h == AUDIO_HAZARD_HEAT) {
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_FREEZE], 0, memory_order_release);
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_COLD], 0, memory_order_release);
        if (h == AUDIO_HAZARD_FIRE && !(live_mask & (1u << AUDIO_HAZARD_HEAT))) {
            atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_HEAT], 0, memory_order_release);
        }
    } else if (h == AUDIO_HAZARD_FREEZE || h == AUDIO_HAZARD_COLD) {
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_FIRE], 0, memory_order_release);
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_HEAT], 0, memory_order_release);
        if (h == AUDIO_HAZARD_FREEZE && !(live_mask & (1u << AUDIO_HAZARD_COLD))) {
            atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_COLD], 0, memory_order_release);
        }
    }
    int rk = audio_hazard_rank(h);
    for (int other = AUDIO_HAZARD_GLOOM; other <= AUDIO_HAZARD_SHOCK; other++) {
        if (other == h || (live_mask & (1u << other))) continue;
        uint64_t ot = atomic_load_explicit(&g_hazard_ns[other], memory_order_acquire);
        if (ot != 0 && (audio_hazard_rank(other) < rk || ot <= ref_ns)) {
            atomic_store_explicit(&g_hazard_ns[other], 0, memory_order_release);
        }
    }
}

void audio_mixer_hazard_clear(int hazard) {
    if (hazard <= AUDIO_HAZARD_NONE || hazard > AUDIO_HAZARD_SHOCK) {
        for (int h = AUDIO_HAZARD_GLOOM; h <= AUDIO_HAZARD_SHOCK; h++) {
            atomic_store_explicit(&g_hazard_ns[h], 0, memory_order_release);
        }
        atomic_store_explicit(&g_hazard_live_mask, 0, memory_order_release);
        return;
    }
    atomic_store_explicit(&g_hazard_ns[hazard], 0, memory_order_release);
    atomic_fetch_and_explicit(&g_hazard_live_mask, ~(1u << hazard), memory_order_acq_rel);
    if (hazard == AUDIO_HAZARD_FIRE) {
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_HEAT], 0, memory_order_release);
    } else if (hazard == AUDIO_HAZARD_FREEZE) {
        atomic_store_explicit(&g_hazard_ns[AUDIO_HAZARD_COLD], 0, memory_order_release);
    }
}

void audio_mixer_hazard_telemetry(uint64_t now_ns, int *out_hazard, uint32_t *out_ttl_ms, uint64_t *out_low_hp_ns) {
    /* Priority order: Gloom > Fire/Burn > Electric/Shock > Freeze/Ice > Heat > Cold. */
    static const int prio_order[] = {
        AUDIO_HAZARD_GLOOM,
        AUDIO_HAZARD_FIRE,
        AUDIO_HAZARD_SHOCK,
        AUDIO_HAZARD_FREEZE,
        AUDIO_HAZARD_HEAT,
        AUDIO_HAZARD_COLD,
    };
    int haz = AUDIO_HAZARD_NONE;
    uint32_t rem_ms = 0;
    for (size_t i = 0; i < sizeof prio_order / sizeof *prio_order; i++) {
        int h = prio_order[i];
        uint64_t t = atomic_load_explicit(&g_hazard_ns[h], memory_order_acquire);
        uint64_t ttl = audio_hazard_ttl_ns(h);
        if (t != 0 && now_ns >= t && now_ns - t <= ttl) {
            haz = h;
            rem_ms = (uint32_t)((ttl - (now_ns - t)) / 1000000ull);
            audio_hazard_supersede(haz, t, atomic_load_explicit(&g_hazard_live_mask, memory_order_acquire));
            break;
        } else if (t != 0 && now_ns > t && now_ns - t > ttl) {
            atomic_compare_exchange_strong_explicit(&g_hazard_ns[h], &t, 0,
                                                    memory_order_acq_rel, memory_order_relaxed);
        }
    }
    if (out_hazard) *out_hazard = haz;
    if (out_ttl_ms) *out_ttl_ms = rem_ms;
    if (out_low_hp_ns) *out_low_hp_ns = atomic_load_explicit(&g_low_hp_pulse_ns, memory_order_acquire);
}

static const char *rh_class_name(int cls) {
    switch (cls) {
    case RENHDRUM_SND_DEVICE: return "DEVICE";
    case RENHDRUM_SND_WEAPON: return "WEAPON";
    case RENHDRUM_SND_HIT: return "HIT";
    case RENHDRUM_SND_PICKUP: return "PICKUP";
    case RENHDRUM_SND_UI: return "UI";
    case RENHDRUM_SND_ALERT: return "ALERT";
    case RENHDRUM_SND_ENV: return "ENV";
    case RENHDRUM_SND_INSTRUMENT: return "INSTRUMENT";
    case RENHDRUM_SND_RACE: return "RACE";
    case RENHDRUM_SND_DRIFT: return "DRIFT";
    default: return "NONE";
    }
}

static int rh_snd_log_enabled(void) {
    if (rh_log_env < 0) {
        const char *e = getenv("TOTK_RH_SND_LOG");
        rh_log_env = (e && !strcmp(e, "2")) ? 2 : (e && !strcmp(e, "1")) ? 1 : 0;
    }
    return rh_log_env;
}

static int rh_snd_entry_cmp(const void *a, const void *b) {
    const RhSndLogEntry *ea = a, *eb = b;
    if (eb->count > ea->count) return 1;
    if (eb->count < ea->count) return -1;
    if (ea->crc < eb->crc) return -1;
    if (ea->crc > eb->crc) return 1;
    return 0;
}

static void rh_snd_write_file(void) {
    if (!rh_snd_log_enabled()) return;
    static RhSndLogEntry snap[RH_SND_LOG_CAP];
    int n = 0;
    plat_mutex_lock(&rh_log_lock);
    n = rh_log_entry_n;
    if (n > 0) memcpy(snap, rh_log_entries, (size_t)n * sizeof snap[0]);
    plat_mutex_unlock(&rh_log_lock);

    qsort(snap, (size_t)n, sizeof snap[0], rh_snd_entry_cmp);

    char dir[PLAT_PATH_MAX * 3];
    char path[PLAT_PATH_MAX * 3 + 32];
    if (sysinfo_log_folder(dir, sizeof dir))
        snprintf(path, sizeof path, "%s/rh-sounds.txt", dir);
    else
        snprintf(path, sizeof path, "rh-sounds.txt");

    FILE *f = fopen(path, "w");
    if (!f) return;
    for (int i = 0; i < n; i++) {
        char name[256];
        if (rh_sound_name_of(snap[i].crc, name, sizeof name) <= 0 || !name[0])
            snprintf(name, sizeof name, "crc_%08x", snap[i].crc);
        fprintf(f, "%llu  %s  %s\n", (unsigned long long)snap[i].count, name, rh_class_name(snap[i].cls));
    }
    fclose(f);
}

static void rh_snd_log_report_locked(void) {
    rt_log("rh audio: pushed %llu frames, voices by class NONE=%llu DEVICE=%llu WEAPON=%llu HIT=%llu PICKUP=%llu "
           "UI=%llu ALERT=%llu ENV=%llu INSTRUMENT=%llu RACE=%llu DRIFT=%llu",
           (unsigned long long)rh_log_pushed_frames,
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_NONE],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_DEVICE],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_WEAPON],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_HIT],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_PICKUP],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_UI],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_ALERT],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_ENV],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_INSTRUMENT],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_RACE],
           (unsigned long long)rh_log_class_counts[RENHDRUM_SND_DRIFT]);
    rh_log_pushed_frames = 0;
    memset(rh_log_class_counts, 0, sizeof rh_log_class_counts);
    rh_log_reported_any = 1;
}

static void rh_snd_on_exit(void) {
    if (!rh_snd_log_enabled()) return;
    static _Atomic int flushed;
    if (atomic_exchange_explicit(&flushed, 1, memory_order_acq_rel)) return;
    plat_mutex_lock(&rh_log_lock);
    if (!rh_log_reported_any || rh_log_pushed_frames > 0) rh_snd_log_report_locked();
    plat_mutex_unlock(&rh_log_lock);
    rh_snd_write_file();
}

void audio_mixer_rh_flush(void) {
    rh_snd_on_exit();
}

static void rh_snd_record_play(uint32_t crc, const char *name, int cls, float near, int pad) {
    int mode = rh_snd_log_enabled();
    if (!mode) return;
    int emit_snd = 0;
    plat_mutex_lock(&rh_log_lock);
    if (!rh_log_atexit_set) {
        rh_log_atexit_set = 1;
        atexit(rh_snd_on_exit);
    }
    if (cls >= 0 && cls < 16) rh_log_class_counts[cls]++;
    if (crc != 0) {
        int found = 0;
        for (int i = 0; i < rh_log_entry_n; i++) {
            if (rh_log_entries[i].crc == crc) {
                rh_log_entries[i].count++;
                rh_log_entries[i].cls = (uint8_t)cls;
                found = 1;
                break;
            }
        }
        if (!found && rh_log_entry_n < RH_SND_LOG_CAP) {
            rh_log_entries[rh_log_entry_n++] = (RhSndLogEntry){.crc = crc, .count = 1, .cls = (uint8_t)cls};
        }
        if (mode >= 2 && rh_log_snd_lines < 20000) {
            rh_log_snd_lines++;
            emit_snd = 1;
        }
    }
    plat_mutex_unlock(&rh_log_lock);
    if (emit_snd) {
        char fallback[32];
        const char *display_name = (name && name[0]) ? name : (snprintf(fallback, sizeof fallback, "crc_%08x", crc), fallback);
        uint64_t now = kern_now_ns();
        uint64_t base = rt_guest_start_ns;
        uint64_t ms = (base && now >= base) ? (now - base) / 1000000ull : 0;
        rt_log("rh snd: %llu %s near=%.2f pad=%d", (unsigned long long)ms, display_name, near, pad);
    }
}

static void rh_audio_report_tick(void) {
    if (!rh_snd_log_enabled()) return;
    static uint64_t next;
    uint64_t now = kern_now_ns();
    if (!next) {
        plat_mutex_lock(&rh_log_lock);
        if (!rh_log_atexit_set) {
            rh_log_atexit_set = 1;
            atexit(rh_snd_on_exit);
        }
        plat_mutex_unlock(&rh_log_lock);
        next = now + 60000000000ull;
        return;
    }
    if (now < next) return;
    next = now + 60000000000ull;
    plat_mutex_lock(&rh_log_lock);
    rh_snd_log_report_locked();
    plat_mutex_unlock(&rh_log_lock);
    rh_snd_write_file();
}

static float vcm_clampf(float x, float lo, float hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

typedef struct {
    /* Live explosion PCM 2-band (35-130 Hz low, 130-450 Hz mid) stereo tracker */
    float exp_hp40_x[2], exp_hp40_y[2];
    float exp_lp120_1[2];
    float exp_hp120_x[2], exp_hp120_y[2];
    float exp_lp450_1[2];
    float exp_prev_low[2], exp_prev_mid[2];
    float exp_env_l[2], exp_env_h[2];
    float exp_near_env;
    float exp_hz_l, exp_hz_h;
    int exp_live;

    int exp_blast_active;
    float exp_blast_t, exp_blast_dur;
    float exp_blast_amp, exp_blast_l, exp_blast_r;
    uint64_t exp_blast_last_ns;

    int imp_active, imp_kind;
    float imp_t, imp_dur;
    float imp_al0, imp_fl0, imp_fl1, imp_tau_l;
    float imp_ah0, imp_fh0, imp_fh1, imp_tau_h;
    float imp_l, imp_r;
    uint64_t imp_last_ns[16];
    uint64_t foliage_guard_ns;

    int swing_pending;
    float swing_delay_t;
    float swing_near, swing_l, swing_r;
    uint64_t swing_last_ns;
    uint64_t hit_last_ns;
    int swing_hit_merged;

    /* Stage 2C: footsteps, landings, sound-driven shield surf & organic rain */
    int loco_active, loco_kind, loco_sub;
    float loco_t, loco_dur;
    float loco_al0, loco_fl0, loco_fl1, loco_tau_l;
    float loco_ah0, loco_fh0, loco_fh1, loco_tau_h;
    float loco_l, loco_r;
    uint64_t step_last_ns, land_last_ns, water_last_ns;
    int step_alt, step_last_side, last_ground_mat, water_last_deep;
    int water_alt, water_last_side;
    int prev_verb_land, land_fb_pending;
    uint64_t land_fb_due_ns;
    float water_pcm_env;

    float surf_env, surf_edge_env;
    int surf_mat, surf_live;

    float rain_env;
    uint32_t rain_rng;
    float rain_drop_a[2], rain_drop_f[2];
    int rain_live;

    /* Stage 2D: Ultrahand, Horse Riding, Paraglider, Freefall/Dive, Climbing, Purah Pad, Recall, Arrow Fuse */
    uint64_t uh_last_ns, horse_last_ns, horse_mount_ns, horse_spur_ns, glide_pop_ns, climb_last_ns, climb_state_ns, climb_audio_ns, climb_detach_ns, pad_last_ns, wheel_last_ns, wheel_confirm_ns, real_air_ns;
    uint64_t recall_tick_ns, arrow_fuse_ns, jump_last_ns, dash_last_ns, stamina_low_ns, sensor_last_ns, last_non_sensor_vcm_ns, ascend_last_ns, ascend_ended_ns, sprint_last_ns, uh_glue_last_ns, uh_hum_hold_ns, move_last_ns;
    uint32_t wheel_last_step_seq, wheel_last_confirm_seq;
    int horse_alt, climb_alt, climb_last_side, last_climb_mat, recall_alt, stamina_beat;
    int prev_gliding, prev_jumping, prev_sprinting, prev_climbing, prev_climb_dash, ascend_active, ascend_launched;
    float uh_hum_env, glide_wind_env, glide_gust_env, glide_pan_bias, glide_phase, ascend_phase;
    float dive_env, fall_phase, recall_base_ema, horse_mount_near, horse_last_score;
    float arrow_fuse_env, arrow_fuse_phase, climb_slip_env, climb_slip_phase;
    int uh_hum_live, uh_hum_sub, glide_wind_live, fall_live, arrow_fuse_sub, arrow_fuse_live, climb_slip_live;

    int vcm_pushed;
} CombatVcmSynth;

static CombatVcmSynth g_combat_vcm = {.exp_hz_l = 65.0f, .exp_hz_h = 220.0f, .last_ground_mat = AUDIO_MAT_MED,
                                      .last_climb_mat = AUDIO_MAT_MED, .rain_rng = 0x51a7b3c9u};

static _Atomic uint64_t g_surf_snd_ns;
static _Atomic int g_surf_snd_mat;
static _Atomic int g_surf_snd_edge;
static _Atomic int g_surf_snd_lvl_milli;

int audio_mixer_surf_telemetry(uint64_t now_ns, int *out_mat, int *out_edge, float *out_level) {
    uint64_t at = atomic_load_explicit(&g_surf_snd_ns, memory_order_acquire);
    if (!at || now_ns < at || now_ns - at > 150000000ull) {
        if (out_mat) *out_mat = AUDIO_MAT_DEFAULT;
        if (out_edge) *out_edge = 0;
        if (out_level) *out_level = 0.0f;
        return 0;
    }
    if (out_mat) *out_mat = atomic_load_explicit(&g_surf_snd_mat, memory_order_acquire);
    if (out_edge) *out_edge = atomic_load_explicit(&g_surf_snd_edge, memory_order_acquire);
    if (out_level) *out_level = (float)atomic_load_explicit(&g_surf_snd_lvl_milli, memory_order_acquire) / 1000.0f;
    return 1;
}

static const char *vcm_kind_name(int kind) {
    switch (kind) {
    case AUDIO_VCM_EXPLOSION: return "EXPLOSION";
    case AUDIO_VCM_SWING: return "SWING";
    case AUDIO_VCM_HIT: return "HIT";
    case AUDIO_VCM_GUARD: return "GUARD";
    case AUDIO_VCM_BREAK: return "BREAK";
    case AUDIO_VCM_HIT_LIGHT: return "HIT_LIGHT";
    case AUDIO_VCM_SURF_FAST: return "SURF_FAST";
    case AUDIO_VCM_SURF_EDGE: return "SURF_EDGE";
    case AUDIO_VCM_STEP_FAST: return "STEP_FAST";
    case AUDIO_VCM_STEP_SLOW: return "STEP_SLOW";
    case AUDIO_VCM_LAND: return "LAND";
    case AUDIO_VCM_RAIN: return "RAIN";
    case AUDIO_VCM_WATER: return "WATER";
    case AUDIO_VCM_STEP_NAKED: return "STEP_NAKED";
    case AUDIO_VCM_WATER_DEEP: return "WATER_DEEP";
    case AUDIO_VCM_UH_GRAB: return "UH_GRAB";
    case AUDIO_VCM_UH_HUM: return "UH_HUM";
    case AUDIO_VCM_UH_GLUE: return "UH_GLUE";
    case AUDIO_VCM_HORSE_STEP: return "HORSE_STEP";
    case AUDIO_VCM_HORSE_SPUR: return "HORSE_SPUR";
    case AUDIO_VCM_GLIDE_POP: return "GLIDE_POP";
    case AUDIO_VCM_GLIDE_WIND: return "GLIDE_WIND";
    case AUDIO_VCM_CLIMB_GRAB: return "CLIMB_GRAB";
    case AUDIO_VCM_DIVE_WIND: return "DIVE_WIND";
    case AUDIO_VCM_PAD_TOGGLE: return "PAD_TOGGLE";
    case AUDIO_VCM_RECALL_TICK: return "RECALL_TICK";
    case AUDIO_VCM_ARROW_FUSE: return "ARROW_FUSE";
    case AUDIO_VCM_STAMINA_LOW: return "STAMINA_LOW";
    case AUDIO_VCM_ABILITY_WHEEL: return "ABILITY_WHEEL";
    case AUDIO_VCM_SENSOR: return "SENSOR";
    case AUDIO_VCM_HAZARD_ENV: return "HAZARD_ENV";
    default: return "NONE";
    }
}

static const char *vcm_mat_name(int mat) {
    switch (mat) {
    case AUDIO_MAT_SOFT: return "soft";
    case AUDIO_MAT_MED: return "med";
    case AUDIO_MAT_HARD: return "hard";
    case AUDIO_MAT_WATER: return "water";
    default: return "def";
    }
}

static void combat_vcm_clear_exp_filters(CombatVcmSynth *s) {
    memset(s->exp_hp40_x, 0, sizeof s->exp_hp40_x);
    memset(s->exp_hp40_y, 0, sizeof s->exp_hp40_y);
    memset(s->exp_lp120_1, 0, sizeof s->exp_lp120_1);
    memset(s->exp_hp120_x, 0, sizeof s->exp_hp120_x);
    memset(s->exp_hp120_y, 0, sizeof s->exp_hp120_y);
    memset(s->exp_lp450_1, 0, sizeof s->exp_lp450_1);
    memset(s->exp_prev_low, 0, sizeof s->exp_prev_low);
    memset(s->exp_prev_mid, 0, sizeof s->exp_prev_mid);
    memset(s->exp_env_l, 0, sizeof s->exp_env_l);
    memset(s->exp_env_h, 0, sizeof s->exp_env_h);
    s->exp_hz_l = 65.0f;
    s->exp_hz_h = 220.0f;
    s->exp_near_env = 0.0f;
    s->exp_live = 0;
}

static void combat_vcm_reset(void) {
    combat_vcm_clear_exp_filters(&g_combat_vcm);
    g_combat_vcm.exp_blast_active = 0;
    g_combat_vcm.imp_active = 0;
    g_combat_vcm.imp_kind = AUDIO_VCM_NONE;
    g_combat_vcm.swing_pending = 0;
    g_combat_vcm.swing_hit_merged = 0;
    g_combat_vcm.loco_active = 0;
    g_combat_vcm.loco_kind = AUDIO_VCM_NONE;
    g_combat_vcm.loco_sub = 0;
    g_combat_vcm.water_pcm_env = 0.0f;
    g_combat_vcm.water_last_deep = 0;
    g_combat_vcm.water_last_side = 0;
    g_combat_vcm.climb_last_side = 0;
    g_combat_vcm.climb_state_ns = 0;
    g_combat_vcm.climb_audio_ns = 0;
    g_combat_vcm.last_climb_mat = AUDIO_MAT_MED;
    g_combat_vcm.prev_verb_land = 0;
    g_combat_vcm.prev_gliding = 0;
    g_combat_vcm.prev_jumping = 0;
    g_combat_vcm.prev_sprinting = 0;
    g_combat_vcm.prev_climbing = 0;
    g_combat_vcm.prev_climb_dash = 0;
    g_combat_vcm.land_fb_pending = 0;
    g_combat_vcm.surf_env = 0.0f;
    g_combat_vcm.surf_edge_env = 0.0f;
    g_combat_vcm.surf_live = 0;
    g_combat_vcm.rain_env = 0.0f;
    g_combat_vcm.rain_drop_a[0] = g_combat_vcm.rain_drop_a[1] = 0.0f;
    g_combat_vcm.rain_live = 0;
    g_combat_vcm.uh_hum_env = 0.0f;
    g_combat_vcm.glide_wind_env = 0.0f;
    g_combat_vcm.glide_gust_env = 0.0f;
    g_combat_vcm.glide_pan_bias = 0.0f;
    g_combat_vcm.dive_env = 0.0f;
    g_combat_vcm.recall_base_ema = 0.0f;
    g_combat_vcm.arrow_fuse_env = 0.0f;
    g_combat_vcm.arrow_fuse_sub = 0;
    g_combat_vcm.climb_slip_env = 0.0f;
    g_combat_vcm.uh_hum_live = 0;
    g_combat_vcm.uh_hum_sub = 0;
    g_combat_vcm.ascend_active = 0;
    g_combat_vcm.ascend_launched = 0;
    g_combat_vcm.sensor_last_ns = 0;
    g_combat_vcm.last_non_sensor_vcm_ns = 0;
    g_combat_vcm.ascend_last_ns = 0;
    g_combat_vcm.ascend_ended_ns = 0;
    g_combat_vcm.sprint_last_ns = 0;
    g_combat_vcm.uh_glue_last_ns = 0;
    g_combat_vcm.uh_hum_hold_ns = 0;
    g_combat_vcm.move_last_ns = 0;
    g_combat_vcm.ascend_phase = 0.0f;
    g_combat_vcm.glide_wind_live = 0;
    g_combat_vcm.fall_live = 0;
    g_combat_vcm.arrow_fuse_live = 0;
    g_combat_vcm.climb_slip_live = 0;
    g_combat_vcm.real_air_ns = 0;
    atomic_store_explicit(&g_surf_snd_ns, 0, memory_order_release);
    if (g_combat_vcm.vcm_pushed) {
        rh_audio_vcm_clear();
        g_combat_vcm.vcm_pushed = 0;
    }
}

static void combat_vcm_log_onset(int kind, uint32_t crc, float near, float rms, float l_bal, float r_bal,
                                 uint64_t dt_ms) {
    /* TEMP_RH_VCM_DBG: remove before final build/commit */
    static uint64_t dbg_last_ns;
    static int dbg_count;
    uint64_t now = kern_now_ns();
    if (dbg_count < 160 &&
        (kind == AUDIO_VCM_EXPLOSION || now < dbg_last_ns || now - dbg_last_ns >= 25000000ull)) {
        char nm[256] = "";
        if (crc != 0) rh_sound_name_of(crc, nm, sizeof nm);
        dbg_last_ns = now;
        dbg_count++;
        rt_log("[rh vcm dbg] onset name='%s' crc=%08x vcm=%s near=%.2f rms=%.3f pan=(%.2f,%.2f) dt=%llums",
               nm[0] ? nm : "?", crc, vcm_kind_name(kind), near, rms, l_bal, r_bal,
               (unsigned long long)dt_ms);
    }
}

static void combat_vcm_set_env(CombatVcmSynth *s, int kind, float dur,
                               float al0, float fl0, float fl1, float tau_l,
                               float ah0, float fh0, float fh1, float tau_h,
                               float l_bal, float r_bal) {
    s->imp_active = 1;
    s->imp_kind = kind;
    s->imp_t = 0.0f;
    s->imp_dur = dur;
    s->imp_al0 = al0;
    s->imp_fl0 = fl0; s->imp_fl1 = fl1; s->imp_tau_l = tau_l;
    s->imp_ah0 = ah0;
    s->imp_fh0 = fh0; s->imp_fh1 = fh1; s->imp_tau_h = tau_h;
    s->imp_l = l_bal;
    s->imp_r = r_bal;
}

static void combat_vcm_start_swing(CombatVcmSynth *s, float near, float l_bal, float r_bal) {
    float scale = vcm_clampf(0.55f + 0.45f * near, 0.55f, 1.0f);
    combat_vcm_set_env(s, AUDIO_VCM_SWING, 0.058f,
                       0.19f * scale, 135.0f, 92.0f, 0.034f,
                       0.28f * scale, 260.0f, 175.0f, 0.030f,
                       l_bal, r_bal);
}

static float vcm_distance_atten(float near, float floor_near, float full_near, float min_gain, float exponent) {
    float span = full_near - floor_near;
    float d = span > 1e-4f ? vcm_clampf((near - floor_near) / span, 0.0f, 1.0f) : 1.0f;
    return vcm_clampf(min_gain + (1.0f - min_gain) * powf(d, exponent), min_gain, 1.0f);
}

static void combat_vcm_arm_explosion(float near, float pan_l, float pan_r,
                                     uint64_t now_ns, uint32_t crc, float rms, uint64_t played) {
    CombatVcmSynth *s = &g_combat_vcm;
    float dist = vcm_distance_atten(near, 0.12f, 0.85f, 0.08f, 1.50f);
    float loud = 0.86f + 0.20f * vcm_clampf(rms * 3.5f, 0.0f, 1.0f);
    float amp = vcm_clampf(dist * loud, 0.08f, 1.0f);
    float bl = vcm_clampf(pan_l, 0.55f, 1.0f);
    float br = vcm_clampf(pan_r, 0.55f, 1.0f);
    if (s->exp_blast_active && s->exp_blast_last_ns != 0 && now_ns >= s->exp_blast_last_ns &&
        now_ns - s->exp_blast_last_ns < 80000000ull) {
        if (amp > s->exp_blast_amp) s->exp_blast_amp = amp;
        if (bl > s->exp_blast_l) s->exp_blast_l = bl;
        if (br > s->exp_blast_r) s->exp_blast_r = br;
        return;
    }
    s->exp_blast_active = 1;
    s->exp_blast_t = 0.0f;
    s->exp_blast_dur = 0.160f + 0.120f * dist;
    s->exp_blast_amp = amp;
    s->exp_blast_l = bl;
    s->exp_blast_r = br;
    s->exp_blast_last_ns = now_ns;
    combat_vcm_log_onset(AUDIO_VCM_EXPLOSION, crc, near, rms, bl, br, (played * 1000ull) / 48000ull);
}

static void combat_vcm_log_stage2c(const char *tag, int kind, int mat, float level, float l_bal, float r_bal) {
    /* TEMP_RH_VCM_DBG: remove before final build/commit */
    int slot = (kind == AUDIO_VCM_RAIN) ? 3 : (kind == AUDIO_VCM_LAND) ? 2 :
               (kind == AUDIO_VCM_SURF_FAST || kind == AUDIO_VCM_SURF_EDGE) ? 1 :
               (kind == AUDIO_VCM_WATER || kind == AUDIO_VCM_WATER_DEEP || mat == AUDIO_MAT_WATER) ? 4 : 0;
    uint64_t gap = (slot == 4) ? 60000000ull : (slot == 1 || slot == 3) ? 350000000ull : 120000000ull;
    static uint64_t dbg_2c_ns[5];
    static int dbg_2c_n[5];
    uint64_t now = kern_now_ns();
    if (dbg_2c_n[slot] < 40 && (now < dbg_2c_ns[slot] || now - dbg_2c_ns[slot] >= gap)) {
        dbg_2c_ns[slot] = now;
        dbg_2c_n[slot]++;
        rt_log("[rh vcm dbg] 2c %s vcm=%s mat=%s lvl=%.2f lr=(%.2f,%.2f)",
               tag, vcm_kind_name(kind), vcm_mat_name(mat), level, l_bal, r_bal);
    }
}

static void combat_vcm_log_stage2d(const char *tag, int kind, int mat, float level, float l_bal, float r_bal) {
    /* TEMP_RH_VCM_DBG: remove before final build/commit */
    int slot = (kind == AUDIO_VCM_UH_GRAB || kind == AUDIO_VCM_UH_HUM || kind == AUDIO_VCM_UH_GLUE) ? 0
             : (kind == AUDIO_VCM_HORSE_STEP || kind == AUDIO_VCM_HORSE_SPUR) ? 1
             : (kind == AUDIO_VCM_GLIDE_POP || kind == AUDIO_VCM_GLIDE_WIND) ? 2
             : (kind == AUDIO_VCM_CLIMB_GRAB) ? 3 : 4;
    uint64_t gap = (kind == AUDIO_VCM_ABILITY_WHEEL && tag && !strcmp(tag, "wheel_confirm"))
                       ? 0ull
                       : (kind == AUDIO_VCM_UH_HUM || kind == AUDIO_VCM_GLIDE_WIND || kind == AUDIO_VCM_DIVE_WIND)
                           ? 280000000ull
                           : 70000000ull;
    static uint64_t dbg_2d_ns[5];
    static int dbg_2d_n[5];
    uint64_t now = kern_now_ns();
    int cap = (slot == 4) ? 120 : 45;
    if (dbg_2d_n[slot] < cap && (now < dbg_2d_ns[slot] || now - dbg_2d_ns[slot] >= gap)) {
        dbg_2d_ns[slot] = now;
        dbg_2d_n[slot]++;
        rt_log("[rh vcm dbg] 2d %s vcm=%s mat=%s lvl=%.2f lr=(%.2f,%.2f)",
               tag, vcm_kind_name(kind), vcm_mat_name(mat), level, l_bal, r_bal);
    }
}

/* Shared acoustic volume/proximity scaling: progressive loudness & spatial curve with soft ceiling. */
static float vcm_acoustic_scale(float rms, float peak, float near, int is_player_owned) {
    float env = 0.65f * fmaxf(rms, 0.0f) + 0.35f * fmaxf(peak, 0.0f);
    float n = vcm_clampf(near, 0.0f, 1.25f);
    float prox = is_player_owned
        ? vcm_distance_atten(n, 0.10f, 0.78f, 0.42f, 1.00f)
        : vcm_distance_atten(n, 0.18f, 1.00f, 0.07f, 1.65f);
    float norm_e = env / (is_player_owned ? 0.11f : 0.13f);
    float loud = norm_e / (1.0f + 0.80f * norm_e);
    float loud_curve = is_player_owned
        ? (0.62f + 0.48f * powf(vcm_clampf(loud, 0.0f, 1.15f), 0.72f))
        : (0.54f + 0.46f * powf(vcm_clampf(loud, 0.0f, 1.15f), 0.78f));
    float raw = prox * loud_curve * (is_player_owned ? 1.00f : 0.68f);
    float ceil = is_player_owned ? 1.15f : 0.58f;
    float s = ceil * tanhf(raw / ceil);
    return vcm_clampf(s, is_player_owned ? 0.26f : 0.045f, ceil);
}

static void combat_vcm_trigger_2d(int kind, int mat, int sub, float near, float rms, float peak,
                                  int is_player_owned, uint64_t now_ns) {
    CombatVcmSynth *s = &g_combat_vcm;
    if (kind != AUDIO_VCM_ABILITY_WHEEL && s->wheel_confirm_ns != 0 &&
        now_ns >= s->wheel_confirm_ns && (now_ns - s->wheel_confirm_ns) < 140000000ull) {
        return;
    }
    float rboost = vcm_clampf(rms * 5.0f, 0.0f, 0.40f);
    float near_scale = vcm_clampf(0.45f + 0.55f * near, 0.45f, 1.0f);
    float ac_scale = vcm_acoustic_scale(rms, peak, near, is_player_owned);
    if (kind == AUDIO_VCM_UH_GRAB) {
        /* sub == 6: silent Ultrahand grab/aim/release or Ascend invalid-area/reticle sounds. */
        if (sub == 6) return;
        if (sub == 0 && s->loco_active && s->loco_kind == AUDIO_VCM_UH_GLUE) return;
        if (sub == 5 && !s->ascend_launched) return;
        /* Deduplicate multiple Ascend launch onset voices into one clean launch beat per ascent.
         * If a previous ascent already emerged/ended >= 1.5s ago without a return/end cue, allow a fresh launch. */
        if (sub == 3 && s->ascend_launched && s->ascend_ended_ns != 0 && now_ns >= s->ascend_ended_ns &&
            now_ns - s->ascend_ended_ns >= 1500000000ull) {
            s->ascend_launched = 0;
        }
        if (sub == 3 && (s->ascend_launched ||
                         (s->ascend_last_ns != 0 && now_ns >= s->ascend_last_ns &&
                          now_ns - s->ascend_last_ns < 600000000ull))) {
            return;
        }
        int ascend_phase_switch = (sub == 3 || sub == 4 || sub == 5) &&
                                  (s->loco_kind != AUDIO_VCM_UH_GRAB || s->loco_sub != sub);
        if (!ascend_phase_switch && s->uh_last_ns != 0 && now_ns >= s->uh_last_ns &&
            now_ns - s->uh_last_ns < 80000000ull) {
            return;
        }
        s->uh_last_ns = now_ns;
        float amp = near_scale * (0.88f + 0.5f * rboost);
        float dur = 0.038f;
        const char *tag = "uh_hit";
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f;
        if (sub == 1) {
            dur = 0.026f;
            tag = "uh_off";
            s->recall_base_ema = 0.0f;
            s->ascend_active = 0;
            s->uh_hum_env = 0.0f; s->uh_hum_live = 0; s->uh_hum_sub = 0;
            s->loco_al0 = 0.052f * amp; s->loco_fl0 = 105.0f; s->loco_fl1 = 72.0f; s->loco_tau_l = dur * 0.50f;
            s->loco_ah0 = 0.082f * amp; s->loco_fh0 = 310.0f; s->loco_fh1 = 190.0f; s->loco_tau_h = dur * 0.45f;
        } else if (sub == 2) {
            /* Light positive aviso when Ascend reticle locks onto a valid green surface (Toreroof_Green_Start). */
            dur = 0.034f;
            tag = "ascend_valid";
            s->ascend_launched = 0;
            s->ascend_ended_ns = 0;
            s->loco_al0 = 0.115f * amp; s->loco_fl0 = 96.0f; s->loco_fl1 = 148.0f; s->loco_tau_l = dur * 0.54f;
            s->loco_ah0 = 0.210f * amp; s->loco_fh0 = 310.0f; s->loco_fh1 = 440.0f; s->loco_tau_h = dur * 0.46f;
        } else if (sub == 3) {
            dur = 0.068f;
            tag = "ascend_launch";
            s->ascend_launched = 1;
            s->ascend_ended_ns = 0;
            s->ascend_last_ns = now_ns;
            s->loco_al0 = 0.280f * amp; s->loco_fl0 = 68.0f; s->loco_fl1 = 165.0f; s->loco_tau_l = dur * 0.58f;
            s->loco_ah0 = 0.380f * amp; s->loco_fh0 = 220.0f; s->loco_fh1 = 460.0f; s->loco_tau_h = dur * 0.52f;
        } else if (sub == 4) {
            dur = 0.072f;
            tag = "ascend_emerge";
            s->ascend_active = 0;
            s->ascend_launched = 1;
            s->ascend_ended_ns = now_ns;
            s->uh_hum_env = 0.0f; s->uh_hum_live = 0; s->uh_hum_sub = 0;
            s->loco_al0 = 0.380f * amp; s->loco_fl0 = 82.0f; s->loco_fl1 = 185.0f; s->loco_tau_l = dur * 0.50f;
            s->loco_ah0 = 0.460f * amp; s->loco_fh0 = 260.0f; s->loco_fh1 = 510.0f; s->loco_tau_h = dur * 0.42f;
        } else if (sub == 5) {
            dur = 0.048f;
            tag = "ascend_return";
            s->ascend_active = 0;
            s->ascend_launched = 0;
            s->ascend_ended_ns = now_ns;
            s->uh_hum_env = 0.0f; s->uh_hum_live = 0; s->uh_hum_sub = 0;
            s->loco_al0 = 0.250f * amp; s->loco_fl0 = 195.0f; s->loco_fl1 = 78.0f; s->loco_tau_l = dur * 0.46f;
            s->loco_ah0 = 0.340f * amp; s->loco_fh0 = 480.0f; s->loco_fh1 = 220.0f; s->loco_tau_h = dur * 0.40f;
        } else {
            /* Physical held-object impact / Fuse animation start / Recall start pulse. */
            s->loco_al0 = 0.140f * amp; s->loco_fl0 = 96.0f; s->loco_fl1 = 68.0f; s->loco_tau_l = dur * 0.54f;
            s->loco_ah0 = 0.200f * amp; s->loco_fh0 = 290.0f; s->loco_fh1 = 195.0f; s->loco_tau_h = dur * 0.46f;
        }
        s->loco_dur = dur;
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d(tag, kind, AUDIO_MAT_DEFAULT, amp, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_UH_GLUE) {
        /* sub == 3: silent Ultrahand hover/aim glue-preview sounds (UltraHand_Bond_Start/End, Before_Remove). */
        if (sub == 3) return;
        int is_fuse = (sub == 2);
        if (is_fuse) {
            /* Clear any prior bomb/elemental arrow_hold envelope immediately when fusing/switching items. */
            s->arrow_fuse_env = 0.0f;
            s->arrow_fuse_live = 0;
            s->arrow_fuse_sub = 0;
        }
        uint64_t cd = is_fuse ? 60000000ull : 70000000ull;
        if (s->uh_last_ns != 0 && now_ns >= s->uh_last_ns && now_ns - s->uh_last_ns < cd) return;
        s->uh_last_ns = now_ns;
        s->uh_glue_last_ns = now_ns;
        int is_detach = (sub == 1);
        float amp = is_fuse ? near_scale * (0.80f + 0.45f * rboost) : near_scale * (0.82f + 0.45f * rboost);
        float dur = is_detach ? 0.038f : (is_fuse ? 0.044f : 0.046f);
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        if (is_detach) {
            s->loco_al0 = 0.145f * amp; s->loco_fl0 = 135.0f; s->loco_fl1 = 72.0f; s->loco_tau_l = dur * 0.52f;
            s->loco_ah0 = 0.195f * amp; s->loco_fh0 = 380.0f; s->loco_fh1 = 220.0f; s->loco_tau_h = dur * 0.44f;
        } else if (is_fuse) {
            s->loco_al0 = 0.175f * amp; s->loco_fl0 = 130.0f; s->loco_fl1 = 195.0f; s->loco_tau_l = dur * 0.48f;
            s->loco_ah0 = 0.255f * amp; s->loco_fh0 = 340.0f; s->loco_fh1 = 470.0f; s->loco_tau_h = dur * 0.38f;
        } else {
            s->loco_al0 = 0.205f * amp; s->loco_fl0 = 110.0f; s->loco_fl1 = 168.0f; s->loco_tau_l = dur * 0.56f;
            s->loco_ah0 = 0.285f * amp; s->loco_fh0 = 310.0f; s->loco_fh1 = 440.0f; s->loco_tau_h = dur * 0.48f;
        }
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d(is_detach ? "uh_detach" : is_fuse ? "fuse_bond" : "uh_glue", kind, AUDIO_MAT_DEFAULT,
                               amp, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_HORSE_STEP) {
        float prio_score = near * (0.65f + 2.5f * (0.65f * rms + 0.35f * peak)) + (is_player_owned ? 0.65f : 0.0f);
        int in_cd = (s->horse_last_ns != 0 && now_ns >= s->horse_last_ns && now_ns - s->horse_last_ns < 65000000ull);
        int preempt = is_player_owned && in_cd && (prio_score > s->horse_last_score * 1.10f);
        if (in_cd && !preempt) return;
        if (s->horse_spur_ns != 0 && now_ns >= s->horse_spur_ns && now_ns - s->horse_spur_ns < 95000000ull) return;
        s->horse_last_ns = now_ns;
        s->horse_last_score = prio_score;
        int gait = (sub >> 4) & 0x03;
        int fpart = sub & 0x07;
        float w = (gait == 3) ? 1.18f : (gait == 2) ? 1.02f : (gait == 1) ? 0.86f : 0.72f;
        float dur = (gait == 3) ? 0.076f : (gait == 2) ? 0.056f : (gait == 1) ? 0.052f : 0.048f;
        if (!is_player_owned) {
            float near_t = vcm_clampf((near - 0.18f) / 0.82f, 0.0f, 1.0f);
            dur *= (0.82f + 0.18f * near_t);
        }
        float lb = 1.0f, rb = 1.0f;
        if (gait != 3) {
            int side = s->horse_alt ? 2 : 1;
            s->horse_alt = !s->horse_alt;
            if (fpart == 1) { lb = (side == 1) ? 1.00f : 0.42f; rb = (side == 2) ? 1.00f : 0.42f; }
            else { lb = (side == 1) ? 1.00f : 0.38f; rb = (side == 2) ? 1.00f : 0.38f; }
        }
        float al0 = 0.27f, fl0 = 102.0f, fl1 = 66.0f, ah0 = 0.23f, fh0 = 260.0f, fh1 = 175.0f;
        if (mat == AUDIO_MAT_HARD) {
            al0 = 0.32f; fl0 = 125.0f; fl1 = 78.0f; ah0 = 0.34f; fh0 = 340.0f; fh1 = 215.0f;
        } else if (mat == AUDIO_MAT_SOFT) {
            al0 = 0.24f; fl0 = 82.0f; fl1 = 54.0f; ah0 = 0.14f; fh0 = 195.0f; fh1 = 135.0f;
        } else if (mat == AUDIO_MAT_WATER) {
            al0 = 0.22f; fl0 = 88.0f; fl1 = 56.0f; ah0 = 0.22f; fh0 = 260.0f; fh1 = 365.0f;
        }
        float amp = w * ac_scale;
        s->loco_active = 1; s->loco_kind = kind; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = al0 * amp; s->loco_fl0 = fl0; s->loco_fl1 = fl1; s->loco_tau_l = dur * 0.56f;
        s->loco_ah0 = ah0 * amp; s->loco_fh0 = fh0; s->loco_fh1 = fh1; s->loco_tau_h = dur * 0.46f;
        s->loco_l = lb; s->loco_r = rb;
        combat_vcm_log_stage2d(gait == 3 ? "horse_land" : (is_player_owned ? "horse_hoof" : "horse_near"),
                               kind, mat, amp, lb, rb);
    } else if (kind == AUDIO_VCM_HORSE_SPUR) {
        if (s->horse_spur_ns != 0 && now_ns >= s->horse_spur_ns && now_ns - s->horse_spur_ns < 120000000ull) return;
        s->horse_spur_ns = now_ns;
        s->horse_mount_ns = now_ns;
        float amp = ac_scale * 1.05f;
        float dur = 0.075f;
        s->loco_active = 1; s->loco_kind = kind; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = 0.38f * amp; s->loco_fl0 = 115.0f; s->loco_fl1 = 65.0f; s->loco_tau_l = dur * 0.58f;
        s->loco_ah0 = 0.30f * amp; s->loco_fh0 = 285.0f; s->loco_fh1 = 190.0f; s->loco_tau_h = dur * 0.46f;
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d("horse_spur", kind, AUDIO_MAT_DEFAULT, amp, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_GLIDE_POP) {
        uint64_t cd = (sub == 2) ? 70000000ull : 100000000ull;
        if (s->glide_pop_ns != 0 && now_ns >= s->glide_pop_ns && now_ns - s->glide_pop_ns < cd) return;
        s->glide_pop_ns = now_ns;
        if (sub == 2) {
            s->glide_wind_env = 0.0f;
            s->glide_wind_live = 0;
        }
        float amp = near_scale * (0.85f + 0.5f * rboost);
        float dur = (sub == 2) ? 0.028f : (sub == 3) ? 0.038f : 0.060f;
        s->loco_active = 1; s->loco_kind = kind; s->loco_t = 0.0f; s->loco_dur = dur;
        if (sub == 2) {
            s->loco_al0 = 0.080f * amp; s->loco_fl0 = 92.0f; s->loco_fl1 = 62.0f; s->loco_tau_l = dur * 0.48f;
            s->loco_ah0 = 0.130f * amp; s->loco_fh0 = 245.0f; s->loco_fh1 = 175.0f; s->loco_tau_h = dur * 0.42f;
        } else if (sub == 3) {
            s->loco_al0 = 0.115f * amp; s->loco_fl0 = 95.0f; s->loco_fl1 = 68.0f; s->loco_tau_l = dur * 0.52f;
            s->loco_ah0 = 0.170f * amp; s->loco_fh0 = 260.0f; s->loco_fh1 = 185.0f; s->loco_tau_h = dur * 0.46f;
        } else {
            s->loco_al0 = 0.250f * amp; s->loco_fl0 = 88.0f; s->loco_fl1 = 56.0f; s->loco_tau_l = dur * 0.58f;
            s->loco_ah0 = 0.300f * amp; s->loco_fh0 = 295.0f; s->loco_fh1 = 175.0f; s->loco_tau_h = dur * 0.48f;
        }
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d(sub == 2 ? "glide_stow" : sub == 3 ? "glide_flap" : "glide_open", kind, AUDIO_MAT_SOFT,
                               amp, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_CLIMB_GRAB) {
        int is_jump = (sub & 0x08) != 0;
        int is_slip = ((sub & 0x30) == 0x30);
        int is_ladder = (sub & 0x40) != 0;
        int is_slick = (sub & 0x80) != 0;
        int is_hard = ((sub & 0x30) == 0x20);
        int is_strong = ((sub & 0x30) == 0x10);
        float climb_near = vcm_clampf(0.75f + 0.25f * near, 0.75f, 1.0f);
        uint64_t dt_climb = (s->climb_last_ns != 0 && now_ns >= s->climb_last_ns)
            ? (now_ns - s->climb_last_ns) : 1000000000ull;
        if (is_jump) {
            if (s->jump_last_ns != 0 && now_ns >= s->jump_last_ns && now_ns - s->jump_last_ns < 140000000ull) return;
            s->jump_last_ns = now_ns;
            s->climb_last_ns = now_ns;
            float amp = climb_near * (0.95f + rboost);
            float dur = 0.064f;
            s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
            s->loco_al0 = 0.360f * amp; s->loco_fl0 = 74.0f; s->loco_fl1 = 160.0f; s->loco_tau_l = dur * 0.56f;
            s->loco_ah0 = 0.460f * amp; s->loco_fh0 = 225.0f; s->loco_fh1 = 420.0f; s->loco_tau_h = dur * 0.48f;
            s->loco_l = 1.0f; s->loco_r = 1.0f;
            combat_vcm_log_stage2d("climb_jump", kind, mat, amp, 1.0f, 1.0f);
            return;
        }
        if (!is_slip && dt_climb < 185000000ull) return;
        s->climb_last_ns = now_ns;
        int fside = sub & 0x03;
        int side = (fside == 1 || fside == 2)
            ? ((fside == s->climb_last_side && dt_climb < 450000000ull) ? (fside == 1 ? 2 : 1) : fside)
            : (s->climb_alt ? 2 : 1);
        s->climb_alt = (side == 1) ? 1 : 0;
        s->climb_last_side = side;
        float lb = is_slip ? 1.00f : (side == 1 ? 1.00f : 0.08f);
        float rb = is_slip ? 1.00f : (side == 2 ? 1.00f : 0.08f);
        float w = is_slip ? 1.10f : is_ladder ? 0.96f : is_hard ? 1.18f : is_strong ? 1.04f : 0.98f;
        float amp = w * climb_near * (0.95f + rboost);
        float dur, al0, fl0, fl1, ah0, fh0, fh1;
        if (is_slip) {
            dur = 0.075f;
            al0 = 0.260f; fl0 = 94.0f; fl1 = 60.0f;
            ah0 = 0.460f; fh0 = 420.0f; fh1 = 255.0f;
        } else if (is_ladder) {
            if (mat == AUDIO_MAT_HARD) {
                dur = 0.044f; al0 = 0.290f; fl0 = 148.0f; fl1 = 98.0f; ah0 = 0.460f; fh0 = 420.0f; fh1 = 275.0f;
            } else if (mat != AUDIO_MAT_SOFT && !is_slick) {
                dur = 0.048f; al0 = 0.310f; fl0 = 108.0f; fl1 = 70.0f; ah0 = 0.340f; fh0 = 275.0f; fh1 = 180.0f;
            } else {
                dur = 0.050f; al0 = 0.250f; fl0 = 84.0f; fl1 = 56.0f; ah0 = 0.260f; fh0 = 210.0f; fh1 = 142.0f;
            }
        } else if (mat == AUDIO_MAT_HARD && !is_slick) {
            dur = 0.046f; al0 = 0.320f; fl0 = 142.0f; fl1 = 94.0f; ah0 = 0.480f; fh0 = 405.0f; fh1 = 260.0f;
        } else if ((mat == AUDIO_MAT_MED || mat == AUDIO_MAT_DEFAULT) && !is_slick) {
            dur = 0.052f; al0 = 0.335f; fl0 = 106.0f; fl1 = 70.0f; ah0 = 0.365f; fh0 = 270.0f; fh1 = 178.0f;
        } else {
            dur = 0.056f; al0 = 0.265f; fl0 = 78.0f; fl1 = 52.0f;
            ah0 = is_slick ? 0.350f : 0.245f;
            fh0 = is_slick ? 345.0f : 205.0f;
            fh1 = is_slick ? 215.0f : 138.0f;
        }
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = al0 * amp; s->loco_fl0 = fl0; s->loco_fl1 = fl1; s->loco_tau_l = dur * 0.56f;
        s->loco_ah0 = ah0 * amp; s->loco_fh0 = fh0; s->loco_fh1 = fh1; s->loco_tau_h = dur * 0.48f;
        s->loco_l = lb; s->loco_r = rb;
        combat_vcm_log_stage2d(is_slip ? "climb_slip" : is_ladder ? "ladder_grab" : "climb_grab",
                               kind, mat, amp, lb, rb);
    } else if (kind == AUDIO_VCM_PAD_TOGGLE) {
        if (menu_cursor_pouch()) return;
        if (s->pad_last_ns != 0 && now_ns >= s->pad_last_ns && now_ns - s->pad_last_ns < 120000000ull) return;
        s->pad_last_ns = now_ns;
        int is_close = (sub == 1);
        float dur = is_close ? 0.030f : 0.042f;
        s->loco_active = 1; s->loco_kind = kind; s->loco_t = 0.0f; s->loco_dur = dur;
        if (is_close) {
            s->loco_al0 = 0.095f; s->loco_fl0 = 120.0f; s->loco_fl1 = 78.0f; s->loco_tau_l = dur * 0.48f;
            s->loco_ah0 = 0.165f; s->loco_fh0 = 340.0f; s->loco_fh1 = 215.0f; s->loco_tau_h = dur * 0.44f;
        } else {
            s->loco_al0 = 0.155f; s->loco_fl0 = 95.0f; s->loco_fl1 = 152.0f; s->loco_tau_l = dur * 0.54f;
            s->loco_ah0 = 0.255f; s->loco_fh0 = 310.0f; s->loco_fh1 = 460.0f; s->loco_tau_h = dur * 0.48f;
        }
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d(is_close ? "pad_close" : "pad_open", kind, AUDIO_MAT_DEFAULT,
                               is_close ? 0.165f : 0.255f, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_ARROW_FUSE) {
        if (s->arrow_fuse_ns != 0 && now_ns >= s->arrow_fuse_ns && now_ns - s->arrow_fuse_ns < 65000000ull) return;
        s->arrow_fuse_ns = now_ns;
        if (sub != s->arrow_fuse_sub) {
            s->arrow_fuse_env = 0.0f;
            s->arrow_fuse_live = 0;
            s->arrow_fuse_sub = sub;
        }
        float amp = near_scale * (0.85f + 0.75f * rboost);
        float dur = 0.042f;
        float al0 = 0.180f, fl0 = 125.0f, fl1 = 190.0f, ah0 = 0.280f, fh0 = 350.0f, fh1 = 490.0f;
        if (sub == 1) {
            al0 = 0.175f; fl0 = 95.0f; fl1 = 135.0f; ah0 = 0.270f; fh0 = 260.0f; fh1 = 370.0f;
        } else if (sub == 2) {
            al0 = 0.165f; fl0 = 145.0f; fl1 = 210.0f; ah0 = 0.310f; fh0 = 410.0f; fh1 = 540.0f;
        } else if (sub == 3) {
            dur = 0.052f;
            al0 = 0.210f; fl0 = 165.0f; fl1 = 245.0f; ah0 = 0.440f; fh0 = 520.0f; fh1 = 720.0f;
        } else if (sub == 4) {
            al0 = 0.170f; fl0 = 88.0f; fl1 = 128.0f; ah0 = 0.250f; fh0 = 245.0f; fh1 = 360.0f;
        } else if (sub == 5) {
            al0 = 0.220f; fl0 = 110.0f; fl1 = 165.0f; ah0 = 0.320f; fh0 = 340.0f; fh1 = 480.0f;
        }
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = al0 * amp; s->loco_fl0 = fl0; s->loco_fl1 = fl1; s->loco_tau_l = dur * 0.50f;
        s->loco_ah0 = ah0 * amp; s->loco_fh0 = fh0; s->loco_fh1 = fh1; s->loco_tau_h = dur * 0.42f;
        s->loco_l = 0.88f; s->loco_r = 1.00f;
        combat_vcm_log_stage2d("arrow_fuse", kind, AUDIO_MAT_DEFAULT, amp, 0.88f, 1.00f);
    } else if (kind == AUDIO_VCM_RECALL_TICK) {
        if (s->recall_tick_ns != 0 && now_ns >= s->recall_tick_ns && now_ns - s->recall_tick_ns < 180000000ull) return;
        s->recall_tick_ns = now_ns;
        float amp = near_scale * (0.85f + 0.65f * rboost);
        float dur = 0.026f;
        float lb = s->recall_alt ? 0.65f : 1.00f;
        float rb = s->recall_alt ? 1.00f : 0.65f;
        s->recall_alt = !s->recall_alt;
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = 0.115f * amp; s->loco_fl0 = 105.0f; s->loco_fl1 = 145.0f; s->loco_tau_l = dur * 0.48f;
        s->loco_ah0 = 0.240f * amp; s->loco_fh0 = 360.0f; s->loco_fh1 = 510.0f; s->loco_tau_h = dur * 0.40f;
        s->loco_l = lb; s->loco_r = rb;
        combat_vcm_log_stage2d("recall_tick", kind, AUDIO_MAT_HARD, amp, lb, rb);
    } else if (kind == AUDIO_VCM_STAMINA_LOW) {
        if (s->stamina_low_ns != 0 && now_ns >= s->stamina_low_ns && now_ns - s->stamina_low_ns < 280000000ull) return;
        s->stamina_low_ns = now_ns;
        float dur = 0.048f;
        int climbing_urgent = (sub == 1);
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = climbing_urgent ? 0.165f : 0.130f; s->loco_fl0 = 62.0f; s->loco_fl1 = 48.0f; s->loco_tau_l = dur * 0.58f;
        s->loco_ah0 = climbing_urgent ? 0.195f : 0.160f; s->loco_fh0 = 210.0f; s->loco_fh1 = 155.0f; s->loco_tau_h = dur * 0.46f;
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2d("stamina_low", kind, AUDIO_MAT_DEFAULT, climbing_urgent ? 0.195f : 0.16f, 1.0f, 1.0f);
    } else if (kind == AUDIO_VCM_SENSOR) {
        if (!input_haptics_sensor_on()) return;
        int prio = input_haptics_sensor_priority();
        /* Always yield to high-priority combat/explosion/ability/native rumble. */
        if (s->exp_live || s->imp_active || s->surf_live || s->fall_live || s->arrow_fuse_live ||
            s->climb_slip_live || s->uh_hum_live || s->glide_wind_live ||
            rh_game_rumble_amp() > 0.02f) {
            return;
        }
        /* Under Game First / Respect Game Mute, yield to any active or recent locomotion/other haptic (incl. sprint). */
        if (prio != INPUT_SENSOR_PRIO_SENSOR_FIRST) {
            int recent_non_sensor = (s->last_non_sensor_vcm_ns != 0 && now_ns >= s->last_non_sensor_vcm_ns &&
                                     now_ns - s->last_non_sensor_vcm_ns < 420000000ull);
            int recent_sprint = (s->sprint_last_ns != 0 && now_ns >= s->sprint_last_ns &&
                                 now_ns - s->sprint_last_ns < 420000000ull);
            if ((s->loco_active && s->loco_kind != AUDIO_VCM_SENSOR) || recent_non_sensor || recent_sprint) {
                return;
            }
        } else {
            /* Sensor First: may override locomotion (STEP/CLIMB/WATER), but still yields to non-loco active cues. */
            if (s->loco_active && s->loco_kind != AUDIO_VCM_SENSOR &&
                s->loco_kind != AUDIO_VCM_STEP_FAST && s->loco_kind != AUDIO_VCM_STEP_SLOW &&
                s->loco_kind != AUDIO_VCM_STEP_NAKED && s->loco_kind != AUDIO_VCM_CLIMB_GRAB &&
                s->loco_kind != AUDIO_VCM_WATER && s->loco_kind != AUDIO_VCM_WATER_DEEP) {
                return;
            }
        }
        if (s->sensor_last_ns != 0 && now_ns >= s->sensor_last_ns && now_ns - s->sensor_last_ns < 220000000ull) return;
        float dt_ms = (s->sensor_last_ns != 0 && now_ns >= s->sensor_last_ns)
            ? (float)(now_ns - s->sensor_last_ns) * 1e-6f
            : 1500.0f;
        s->sensor_last_ns = now_ns;
        /* Gradual proximity curve: combine ping cadence (faster = closer) and acoustic loudness,
         * shaped with pow(prox, 1.45) so initial/far pings are gentle and close pings build smoothly without harshness. */
        float cadence_prox = vcm_clampf((1500.0f - dt_ms) / 1150.0f, 0.0f, 1.0f);
        float audio_prox = vcm_clampf((0.65f * rms + 0.35f * peak - 0.015f) * 3.8f, 0.0f, 1.0f);
        float prox = vcm_clampf(0.18f + 0.52f * cadence_prox + 0.30f * audio_prox, 0.12f, 1.0f);
        float curve = powf(prox, 1.45f);
        float dur = 0.036f + 0.022f * curve;
        float al0 = vcm_clampf(0.055f + 0.175f * curve, 0.055f, 0.230f);
        float ah0 = vcm_clampf(0.105f + 0.265f * curve, 0.105f, 0.370f);
        s->loco_active = 1; s->loco_kind = kind; s->loco_sub = sub; s->loco_t = 0.0f; s->loco_dur = dur;
        s->loco_al0 = al0; s->loco_fl0 = 96.0f + 26.0f * curve; s->loco_fl1 = 132.0f + 42.0f * curve; s->loco_tau_l = dur * 0.54f;
        s->loco_ah0 = ah0; s->loco_fh0 = 330.0f + 95.0f * curve; s->loco_fh1 = 460.0f + 130.0f * curve; s->loco_tau_h = dur * 0.46f;
        s->loco_l = 0.90f; s->loco_r = 0.90f;
        combat_vcm_log_stage2d("sensor_ping", kind, AUDIO_MAT_DEFAULT, ah0, 0.90f, 0.90f);
    } else if (kind == AUDIO_VCM_ABILITY_WHEEL) {
        /* Do not fire haptics merely on pressing/holding L (open) or silent cancel. */
        if (sub == 0 || sub == 3) return;
        if (sub == 2) {
            if (s->wheel_confirm_ns != 0 && now_ns >= s->wheel_confirm_ns &&
                now_ns - s->wheel_confirm_ns < 80000000ull) {
                return;
            }
            s->wheel_confirm_ns = now_ns;
            s->wheel_last_ns = now_ns;
            float dur = 0.076f;
            s->loco_active = 1; s->loco_kind = kind; s->loco_sub = 2; s->loco_t = 0.0f; s->loco_dur = dur;
            s->loco_al0 = 0.460f; s->loco_fl0 = 108.0f; s->loco_fl1 = 172.0f; s->loco_tau_l = dur * 0.60f;
            s->loco_ah0 = 0.600f; s->loco_fh0 = 330.0f; s->loco_fh1 = 510.0f; s->loco_tau_h = dur * 0.52f;
            s->loco_l = 1.0f; s->loco_r = 1.0f;
            combat_vcm_log_stage2d("wheel_confirm", kind, AUDIO_MAT_DEFAULT, s->loco_ah0, 1.0f, 1.0f);
        } else {
            if (s->wheel_confirm_ns != 0 && now_ns >= s->wheel_confirm_ns &&
                now_ns - s->wheel_confirm_ns < 80000000ull) {
                return;
            }
            if (s->wheel_last_ns != 0 && now_ns >= s->wheel_last_ns &&
                now_ns - s->wheel_last_ns < 18000000ull) {
                return;
            }
            s->wheel_last_ns = now_ns;
            float dur = 0.030f;
            s->loco_active = 1; s->loco_kind = kind; s->loco_sub = 1; s->loco_t = 0.0f; s->loco_dur = dur;
            s->loco_al0 = 0.170f; s->loco_fl0 = 128.0f; s->loco_fl1 = 178.0f; s->loco_tau_l = dur * 0.54f;
            s->loco_ah0 = 0.350f; s->loco_fh0 = 365.0f; s->loco_fh1 = 515.0f; s->loco_tau_h = dur * 0.46f;
            s->loco_l = 1.0f; s->loco_r = 1.0f;
            combat_vcm_log_stage2d("wheel_tick", kind, AUDIO_MAT_DEFAULT, s->loco_ah0, 1.0f, 1.0f);
        }
    }
}

static void combat_vcm_trigger_jump(int mat, uint64_t now_ns) {
    CombatVcmSynth *s = &g_combat_vcm;
    if (s->jump_last_ns != 0 && now_ns >= s->jump_last_ns && now_ns - s->jump_last_ns < 240000000ull) return;
    if (s->land_last_ns != 0 && now_ns >= s->land_last_ns && now_ns - s->land_last_ns < 90000000ull) return;
    s->jump_last_ns = now_ns;
    float mul = (mat == AUDIO_MAT_HARD) ? 1.12f : (mat == AUDIO_MAT_SOFT) ? 0.88f : 1.00f;
    float dur = 0.036f;
    s->loco_active = 1; s->loco_kind = AUDIO_VCM_STEP_FAST; s->loco_sub = 0; s->loco_t = 0.0f; s->loco_dur = dur;
    s->loco_al0 = 0.095f * mul; s->loco_fl0 = 65.0f; s->loco_fl1 = 125.0f; s->loco_tau_l = 0.020f;
    s->loco_ah0 = 0.130f * mul; s->loco_fh0 = 185.0f; s->loco_fh1 = 315.0f; s->loco_tau_h = 0.016f;
    s->loco_l = 1.0f; s->loco_r = 1.0f;
    combat_vcm_log_stage2c("jump", AUDIO_VCM_LAND, mat, mul, 1.0f, 1.0f);
}

static void combat_vcm_trigger_dash(int mat, uint64_t now_ns) {
    CombatVcmSynth *s = &g_combat_vcm;
    if (s->dash_last_ns != 0 && now_ns >= s->dash_last_ns && now_ns - s->dash_last_ns < 320000000ull) return;
    s->dash_last_ns = now_ns;
    float mul = (mat == AUDIO_MAT_HARD) ? 1.10f : (mat == AUDIO_MAT_SOFT) ? 0.90f : 1.00f;
    float dur = 0.045f;
    s->loco_active = 1; s->loco_kind = AUDIO_VCM_STEP_FAST; s->loco_sub = 0; s->loco_t = 0.0f; s->loco_dur = dur;
    s->loco_al0 = 0.145f * mul; s->loco_fl0 = 72.0f; s->loco_fl1 = 54.0f; s->loco_tau_l = 0.024f;
    s->loco_ah0 = 0.190f * mul; s->loco_fh0 = 240.0f; s->loco_fh1 = 165.0f; s->loco_tau_h = 0.020f;
    s->loco_l = 1.0f; s->loco_r = 1.0f;
    combat_vcm_log_stage2c("dash_burst", AUDIO_VCM_STEP_FAST, mat, mul, 1.0f, 1.0f);
}

static void combat_vcm_trigger_climb_detach(int mat, int low_stamina, uint64_t now_ns) {
    CombatVcmSynth *s = &g_combat_vcm;
    if (s->climb_detach_ns != 0 && now_ns >= s->climb_detach_ns && now_ns - s->climb_detach_ns < 260000000ull) return;
    s->climb_detach_ns = now_ns;
    float dur = 0.062f;
    s->loco_active = 1; s->loco_kind = AUDIO_VCM_CLIMB_GRAB; s->loco_sub = 0; s->loco_t = 0.0f; s->loco_dur = dur;
    s->loco_al0 = low_stamina ? 0.360f : 0.270f; s->loco_fl0 = 135.0f; s->loco_fl1 = 58.0f; s->loco_tau_l = dur * 0.56f;
    s->loco_ah0 = low_stamina ? 0.440f : 0.330f; s->loco_fh0 = 360.0f; s->loco_fh1 = 165.0f; s->loco_tau_h = dur * 0.48f;
    s->loco_l = 1.0f; s->loco_r = 1.0f;
    combat_vcm_log_stage2d("climb_detach", AUDIO_VCM_CLIMB_GRAB, mat, s->loco_ah0, 1.0f, 1.0f);
}

static void combat_vcm_trigger_loco_ex(int kind, int mat, int sub, float near, float rms, float peak,
                                       int is_player_owned, int sprinting, uint64_t now_ns) {
    CombatVcmSynth *s = &g_combat_vcm;
    if (kind != AUDIO_VCM_ABILITY_WHEEL && s->wheel_confirm_ns != 0 &&
        now_ns >= s->wheel_confirm_ns && (now_ns - s->wheel_confirm_ns) < 140000000ull) {
        return;
    }
    if (kind >= AUDIO_VCM_UH_GRAB) {
        combat_vcm_trigger_2d(kind, mat, sub, near, rms, peak, is_player_owned, now_ns);
        return;
    }
    float rboost = vcm_clampf(rms * 4.5f, 0.0f, 0.35f);
    float near_scale = vcm_clampf(0.45f + 0.55f * near, 0.45f, 1.0f);
    int is_water = (kind == AUDIO_VCM_WATER || kind == AUDIO_VCM_WATER_DEEP ||
                    (kind == AUDIO_VCM_LAND && mat == AUDIO_MAT_WATER));
    if (is_water) {
        int is_splash = (kind == AUDIO_VCM_LAND) ||
                        ((kind == AUDIO_VCM_WATER || kind == AUDIO_VCM_WATER_DEEP) && (sub == 1 || sub == 2));
        int deep = (kind == AUDIO_VCM_WATER_DEEP) || (is_splash && sub == 2) || ((sub & 0x10) != 0);
        uint64_t dt_w = (s->water_last_ns != 0 && now_ns >= s->water_last_ns)
                            ? (now_ns - s->water_last_ns)
                            : 1000000000ull;
        uint64_t wgap = is_splash ? 120000000ull : 85000000ull;
        int upgrade_deep = (!is_splash && deep && !s->water_last_deep && dt_w < 95000000ull);
        if (dt_w < wgap && !upgrade_deep) {
            /* TEMP_RH_VCM_DBG: remove before final build/commit */
            static uint64_t dbg_wskip_ns;
            static int dbg_wskip_n;
            if (dbg_wskip_n < 40 && (now_ns < dbg_wskip_ns || now_ns - dbg_wskip_ns >= 40000000ull)) {
                dbg_wskip_ns = now_ns;
                dbg_wskip_n++;
                rt_log("[rh vcm dbg] 2c water skip reason=wgap vcm=%s dt=%llums",
                       vcm_kind_name(kind), (unsigned long long)(dt_w / 1000000ull));
            }
            return;
        }
        s->water_last_ns = now_ns;
        s->water_last_deep = deep;
        if (s->loco_active && (s->loco_kind == AUDIO_VCM_WATER || s->loco_kind == AUDIO_VCM_WATER_DEEP)) {
            s->loco_active = 0;
        }
        s->water_pcm_env = 0.0f;
        if (kind == AUDIO_VCM_LAND) s->land_fb_pending = 0;
        if (is_splash) {
            float lb = 1.0f, rb = 1.0f;
            float dur = deep ? 0.115f : 0.058f;
            float amp = near_scale * (0.85f + rboost) * (deep ? 1.24f : 0.92f);
            s->loco_active = 1;
            s->loco_kind = deep ? AUDIO_VCM_WATER_DEEP : AUDIO_VCM_WATER;
            s->loco_t = 0.0f;
            s->loco_dur = dur;
            if (deep) {
                s->loco_al0 = 0.48f * amp; s->loco_fl0 = 78.0f; s->loco_fl1 = 55.0f; s->loco_tau_l = dur * 0.50f;
                s->loco_ah0 = 0.25f * amp; s->loco_fh0 = 175.0f; s->loco_fh1 = 285.0f; s->loco_tau_h = dur * 0.38f;
            } else {
                s->loco_al0 = 0.16f * amp; s->loco_fl0 = 84.0f; s->loco_fl1 = 58.0f; s->loco_tau_l = dur * 0.58f;
                s->loco_ah0 = 0.22f * amp; s->loco_fh0 = 260.0f; s->loco_fh1 = 400.0f; s->loco_tau_h = dur * 0.48f;
            }
            s->loco_l = lb; s->loco_r = rb;
            combat_vcm_log_stage2c("water_splash", kind, AUDIO_MAT_WATER, amp, lb, rb);
        } else {
            int fside = sub & 0x07;
            int side;
            if (upgrade_deep && (s->water_last_side == 1 || s->water_last_side == 2)) {
                side = s->water_last_side;
            } else {
                side = (fside == 1 || fside == 2) ? fside : (s->water_alt ? 2 : 1);
            }
            s->water_alt = (side == 1) ? 1 : 0;
            s->water_last_side = side;
            float lb = (side == 1) ? 1.00f : 0.24f;
            float rb = (side == 2) ? 1.00f : 0.24f;
            float pace = deep ? (sprinting ? 1.12f : 1.02f) : (sprinting ? 1.00f : 0.82f);
            float dur = deep ? 0.105f : 0.040f;
            float amp = near_scale * (0.85f + rboost) * pace;
            s->loco_active = 1;
            s->loco_kind = deep ? AUDIO_VCM_WATER_DEEP : AUDIO_VCM_WATER;
            s->loco_t = 0.0f;
            s->loco_dur = dur;
            if (deep) {
                s->loco_al0 = 0.50f * amp; s->loco_fl0 = 78.0f; s->loco_fl1 = 55.0f; s->loco_tau_l = dur * 0.48f;
                s->loco_ah0 = 0.21f * amp; s->loco_fh0 = 165.0f; s->loco_fh1 = 245.0f; s->loco_tau_h = dur * 0.36f;
            } else {
                s->loco_al0 = 0.048f * amp; s->loco_fl0 = 84.0f; s->loco_fl1 = 60.0f; s->loco_tau_l = dur * 0.46f;
                s->loco_ah0 = 0.125f * amp; s->loco_fh0 = 275.0f; s->loco_fh1 = 415.0f; s->loco_tau_h = dur * 0.40f;
            }
            s->loco_l = lb; s->loco_r = rb;
            combat_vcm_log_stage2c(deep ? "water_deep" : "water_shallow", kind, AUDIO_MAT_WATER, amp, lb, rb);
        }
        return;
    }
    if (kind == AUDIO_VCM_STEP_FAST || kind == AUDIO_VCM_STEP_SLOW || kind == AUDIO_VCM_STEP_NAKED) {
        if ((s->loco_active && (s->loco_kind == AUDIO_VCM_WATER || s->loco_kind == AUDIO_VCM_WATER_DEEP)) ||
            (s->water_last_ns != 0 && now_ns >= s->water_last_ns && now_ns - s->water_last_ns < 420000000ull)) {
            return;
        }
        int walk_mode = input_haptics_walk_mode();
        if (walk_mode == INPUT_HAPTICS_LOCO_OFF) return;
        if (walk_mode == INPUT_HAPTICS_LOCO_SPRINT && (kind == AUDIO_VCM_STEP_SLOW || !sprinting)) return;
        if (s->loco_active && s->loco_kind == AUDIO_VCM_SENSOR &&
            input_haptics_sensor_priority() == INPUT_SENSOR_PRIO_SENSOR_FIRST) {
            return;
        }
        s->last_non_sensor_vcm_ns = now_ns;
        if (mat != AUDIO_MAT_DEFAULT && mat != AUDIO_MAT_WATER) s->last_ground_mat = mat;
        if (s->land_last_ns != 0 && now_ns >= s->land_last_ns && now_ns - s->land_last_ns < 140000000ull) return;
        int fside = sub & 0x07;
        uint64_t dt_step = (s->step_last_ns != 0 && now_ns >= s->step_last_ns) ? (now_ns - s->step_last_ns) : 1000000000ull;
        int side = 0;
        if (fside == 3) {
            if (dt_step < 185000000ull) return;
            side = s->step_alt ? 2 : 1;
        } else if (fside == 1 || fside == 2) {
            uint64_t min_gap = (fside == s->step_last_side) ? 175000000ull : 110000000ull;
            if (dt_step < min_gap) return;
            if (fside == s->step_last_side && dt_step < 260000000ull) {
                side = (fside == 1) ? 2 : 1;
            } else {
                side = fside;
            }
        } else {
            if (dt_step < 135000000ull) return;
            side = s->step_alt ? 2 : 1;
        }
        s->step_last_ns = now_ns;
        s->step_alt = (side == 1) ? 1 : 0;
        s->step_last_side = side;
        float lb = (side == 1) ? 1.00f : 0.10f;
        float rb = (side == 2) ? 1.00f : 0.10f;
        float dur, al0, fl0, fl1, ah0, fh0, fh1;
        if (kind == AUDIO_VCM_STEP_NAKED) {
            /* Bare-foot / lower-body armor unequipped: lighter, crisper skin/sole slap */
            dur = 0.018f; al0 = 0.048f; fl0 = 112.0f; fl1 = 80.0f; ah0 = 0.115f; fh0 = 310.0f; fh1 = 215.0f;
            if (mat == AUDIO_MAT_HARD) {
                dur = 0.016f; al0 = 0.060f; fl0 = 148.0f; fl1 = 105.0f; ah0 = 0.175f; fh0 = 415.0f; fh1 = 280.0f;
            } else if (mat == AUDIO_MAT_SOFT) {
                dur = 0.022f; al0 = 0.055f; fl0 = 86.0f; fl1 = 62.0f; ah0 = 0.090f; fh0 = 245.0f; fh1 = 175.0f;
            }
        } else {
            dur = 0.022f; al0 = 0.08f; fl0 = 96.0f; fl1 = 68.0f; ah0 = 0.14f; fh0 = 260.0f; fh1 = 185.0f;
            if (mat == AUDIO_MAT_HARD) {
                dur = 0.020f; al0 = 0.11f; fl0 = 130.0f; fl1 = 92.0f; ah0 = 0.22f; fh0 = 365.0f; fh1 = 245.0f;
            } else if (mat == AUDIO_MAT_SOFT) {
                dur = 0.028f; al0 = 0.09f; fl0 = 78.0f; fl1 = 56.0f; ah0 = 0.11f; fh0 = 215.0f; fh1 = 155.0f;
            }
        }
        float amp = (0.85f + rboost) * near_scale;
        s->loco_active = 1;
        s->loco_kind = kind;
        s->loco_sub = sub;
        s->loco_t = 0.0f;
        s->loco_dur = dur;
        s->loco_al0 = al0 * amp; s->loco_fl0 = fl0; s->loco_fl1 = fl1; s->loco_tau_l = dur * 0.55f;
        s->loco_ah0 = ah0 * amp; s->loco_fh0 = fh0; s->loco_fh1 = fh1; s->loco_tau_h = dur * 0.48f;
        s->loco_l = lb; s->loco_r = rb;
        combat_vcm_log_stage2c(kind == AUDIO_VCM_STEP_NAKED ? "step_naked" : "step",
                               kind, mat, amp, lb, rb);
    } else if (kind == AUDIO_VCM_LAND) {
        if (mat != AUDIO_MAT_DEFAULT && mat != AUDIO_MAT_WATER) s->last_ground_mat = mat;
        if (s->land_last_ns != 0 && now_ns >= s->land_last_ns && now_ns - s->land_last_ns < 140000000ull) return;
        s->land_last_ns = now_ns;
        s->land_fb_pending = 0;
        float w_mul = (sub == 2) ? 1.25f : (sub == 0) ? 0.68f : 0.95f;
        float dur = (sub == 2) ? 0.068f : (sub == 0) ? 0.046f : 0.056f;
        float al0 = 0.34f, fl0 = 96.0f, fl1 = 58.0f, ah0 = 0.34f, fh0 = 245.0f, fh1 = 155.0f;
        if (mat == AUDIO_MAT_HARD) {
            al0 = 0.42f; fl0 = 114.0f; fl1 = 68.0f; ah0 = 0.48f; fh0 = 330.0f; fh1 = 205.0f;
        } else if (mat == AUDIO_MAT_SOFT) {
            al0 = 0.30f; fl0 = 78.0f; fl1 = 48.0f; ah0 = 0.24f; fh0 = 195.0f; fh1 = 135.0f;
        }
        float amp = w_mul * near_scale * (0.85f + rboost);
        s->loco_active = 1;
        s->loco_kind = kind;
        s->loco_t = 0.0f;
        s->loco_dur = dur;
        s->loco_al0 = al0 * amp; s->loco_fl0 = fl0; s->loco_fl1 = fl1; s->loco_tau_l = dur * 0.56f;
        s->loco_ah0 = ah0 * amp; s->loco_fh0 = fh0; s->loco_fh1 = fh1; s->loco_tau_h = dur * 0.45f;
        s->loco_l = 1.0f; s->loco_r = 1.0f;
        combat_vcm_log_stage2c("land", kind, mat, amp, 1.0f, 1.0f);
    }
}

static void combat_vcm_trigger_loco(int kind, int mat, int sub, float near, float rms, int sprinting, uint64_t now_ns) {
    combat_vcm_trigger_loco_ex(kind, mat, sub, near, rms, rms * 2.2f, 1, sprinting, now_ns);
}

static void combat_vcm_trigger(int kind, int mat, int bypass_swing_merge, float near, float rms,
                               float l_bal, float r_bal, uint64_t now_ns, uint32_t crc) {
    CombatVcmSynth *s = &g_combat_vcm;
    uint64_t dt_ms = 0;
    if (kind == AUDIO_VCM_SWING) {
        if (s->swing_last_ns != 0 && now_ns >= s->swing_last_ns && now_ns - s->swing_last_ns < 160000000ull) return;
        if (s->hit_last_ns != 0 && now_ns >= s->hit_last_ns && now_ns - s->hit_last_ns < 140000000ull) return;
        if (s->imp_active && s->imp_kind != AUDIO_VCM_SWING) return;
        dt_ms = (s->swing_last_ns && now_ns >= s->swing_last_ns) ? (now_ns - s->swing_last_ns) / 1000000ull : 0;
        s->swing_pending = 1;
        s->swing_delay_t = 0.055f;
        s->swing_near = near;
        s->swing_l = l_bal;
        s->swing_r = r_bal;
        s->swing_last_ns = now_ns;
        s->imp_last_ns[AUDIO_VCM_SWING] = now_ns;
        s->swing_hit_merged = 0;
    } else if (kind == AUDIO_VCM_HIT_LIGHT) {
        if (s->foliage_guard_ns != 0 && now_ns >= s->foliage_guard_ns &&
            now_ns - s->foliage_guard_ns < 55000000ull) {
            return;
        }
        dt_ms = (s->foliage_guard_ns && now_ns >= s->foliage_guard_ns) ? (now_ns - s->foliage_guard_ns) / 1000000ull : 0;
        float scale = vcm_clampf(0.58f + 0.42f * near, 0.58f, 1.0f);
        s->swing_pending = 0;
        if (s->imp_active &&
            (s->imp_kind == AUDIO_VCM_HIT || s->imp_kind == AUDIO_VCM_BREAK || s->imp_kind == AUDIO_VCM_GUARD)) {
            return;
        }
        if (bypass_swing_merge == 2) {
            float b_scale = vcm_clampf(0.68f + 0.36f * near, 0.68f, 1.05f);
            combat_vcm_set_env(s, AUDIO_VCM_HIT_LIGHT, 0.058f,
                               0.28f * b_scale, 140.0f, 96.0f, 0.026f,
                               0.56f * b_scale, 385.0f, 235.0f, 0.024f,
                               l_bal, r_bal);
        } else {
            combat_vcm_set_env(s, AUDIO_VCM_HIT_LIGHT, 0.050f,
                               0.22f * scale, 162.0f, 118.0f, 0.024f,
                               0.52f * scale, 390.0f, 250.0f, 0.022f,
                               l_bal, r_bal);
        }
        s->foliage_guard_ns = now_ns;
        s->imp_last_ns[AUDIO_VCM_HIT_LIGHT] = now_ns;
        s->hit_last_ns = now_ns;
    } else if (kind == AUDIO_VCM_HIT) {
        uint64_t cd = bypass_swing_merge ? 45000000ull : 60000000ull;
        if (now_ns >= s->imp_last_ns[AUDIO_VCM_HIT] && now_ns - s->imp_last_ns[AUDIO_VCM_HIT] < cd) return;
        dt_ms = (s->imp_last_ns[AUDIO_VCM_HIT] && now_ns >= s->imp_last_ns[AUDIO_VCM_HIT])
            ? (now_ns - s->imp_last_ns[AUDIO_VCM_HIT]) / 1000000ull : 0;
        float r_mul = 1.0f + vcm_clampf(rms * 1.2f, 0.0f, 0.18f);
        float scale = vcm_clampf((0.72f + 0.36f * near) * r_mul, 0.72f, 1.15f);
        s->swing_pending = 0;
        if (mat == AUDIO_MAT_HARD) {
            combat_vcm_set_env(s, AUDIO_VCM_HIT, 0.076f,
                               0.70f * scale, 138.0f, 84.0f, 0.036f,
                               0.84f * scale, 410.0f, 255.0f, 0.026f,
                               l_bal, r_bal);
        } else if (mat == AUDIO_MAT_MED) {
            combat_vcm_set_env(s, AUDIO_VCM_HIT, 0.082f,
                               0.74f * scale, 112.0f, 68.0f, 0.044f,
                               0.68f * scale, 275.0f, 175.0f, 0.030f,
                               l_bal, r_bal);
        } else if (mat == AUDIO_MAT_SOFT || mat == AUDIO_MAT_WATER) {
            combat_vcm_set_env(s, AUDIO_VCM_HIT, 0.060f,
                               0.40f * scale, 105.0f, 72.0f, 0.028f,
                               0.56f * scale, 335.0f, 215.0f, 0.024f,
                               l_bal, r_bal);
        } else {
            combat_vcm_set_env(s, AUDIO_VCM_HIT, 0.078f,
                               0.68f * scale, 122.0f, 76.0f, 0.040f,
                               0.72f * scale, 315.0f, 200.0f, 0.029f,
                               l_bal, r_bal);
        }
        s->imp_last_ns[AUDIO_VCM_HIT] = now_ns;
        s->hit_last_ns = now_ns;
    } else if (kind == AUDIO_VCM_GUARD || kind == AUDIO_VCM_BREAK) {
        uint64_t cd = (kind == AUDIO_VCM_GUARD) ? 50000000ull : 70000000ull;
        if (now_ns >= s->imp_last_ns[kind] && now_ns - s->imp_last_ns[kind] < cd) return;
        dt_ms = (s->imp_last_ns[kind] && now_ns >= s->imp_last_ns[kind])
            ? (now_ns - s->imp_last_ns[kind]) / 1000000ull : 0;
        s->swing_pending = 0;
        s->swing_hit_merged = 1;
        s->hit_last_ns = now_ns;
        if (kind == AUDIO_VCM_GUARD) {
            float scale = vcm_clampf(0.62f + 0.38f * near, 0.62f, 1.0f);
            combat_vcm_set_env(s, AUDIO_VCM_GUARD, 0.075f,
                               0.60f * scale, 118.0f, 84.0f, 0.038f,
                               0.56f * scale, 295.0f, 205.0f, 0.030f,
                               l_bal, r_bal);
        } else {
            float scale = vcm_clampf(0.84f + 0.24f * near, 0.84f, 1.08f);
            if (mat == AUDIO_MAT_HARD) {
                combat_vcm_set_env(s, AUDIO_VCM_BREAK, 0.125f,
                                   0.86f * scale, 145.0f, 76.0f, 0.056f,
                                   0.96f * scale, 440.0f, 250.0f, 0.046f,
                                   l_bal, r_bal);
            } else if (mat == AUDIO_MAT_MED) {
                combat_vcm_set_env(s, AUDIO_VCM_BREAK, 0.130f,
                                   0.90f * scale, 120.0f, 62.0f, 0.062f,
                                   0.84f * scale, 325.0f, 190.0f, 0.048f,
                                   l_bal, r_bal);
            } else {
                combat_vcm_set_env(s, AUDIO_VCM_BREAK, 0.125f,
                                   0.85f * scale, 132.0f, 70.0f, 0.058f,
                                   0.90f * scale, 395.0f, 230.0f, 0.046f,
                                   l_bal, r_bal);
            }
        }
        s->imp_last_ns[kind] = now_ns;
    } else {
        return;
    }

    s->last_non_sensor_vcm_ns = now_ns;
    combat_vcm_log_onset(kind, crc, near, rms, l_bal, r_bal, dt_ms);
}

static void combat_vcm_step(int rh_on, float dt, float sr, const float exp_pcm[2][MAX_FRAME],
                            int frames, int exp_voices, float exp_max_near,
                            float surf_frame_lvl, int surf_frame_edge, int surf_frame_mat,
                            int surf_active, int surf_air, float surf_speed, float rain_frame_lvl,
                            float water_frame_lvl, float uh_hum_frame_lvl, int uh_hum_frame_sub, float glide_frame_lvl,
                            float glide_gust_lvl, float glide_pan_frame,
                            float arrow_fuse_frame_lvl, int arrow_fuse_frame_sub, int player_bow_aiming,
                            float climb_slip_frame_lvl, int player_climbing,
                            float dive_frame_lvl, int player_gliding, int freefall_air,
                            int player_fast_dive, float fall_speed, uint32_t air_fall_ms, int ascend_sup,
                            int player_fuse_aim) {
    CombatVcmSynth *s = &g_combat_vcm;
    int rh_sup = input_haptics_suppressed();
    int ascend_running = !ascend_sup &&
                         (s->loco_active &&
                          ((s->loco_kind == AUDIO_VCM_UH_GRAB && s->loco_sub >= 2 && s->loco_sub <= 5) ||
                           (s->loco_kind == AUDIO_VCM_UH_GLUE && s->loco_sub == 2)));
    int wheel_running = input_haptics_ui_allowed() && s->loco_active && s->loco_kind == AUDIO_VCM_ABILITY_WHEEL;
    int pad_running = input_haptics_ui_allowed() && !menu_cursor_pouch() &&
                      s->loco_active && s->loco_kind == AUDIO_VCM_PAD_TOGGLE;
    int ui_running = wheel_running || pad_running;
    if (!rh_on || !input_haptics_body_on() || menu_cursor_pouch() ||
        (ascend_sup && !ui_running) || (rh_sup && !ascend_running && !ui_running)) {
        combat_vcm_reset();
        return;
    }

    float imp_gate = rh_sup ? 0.0f : input_audio_vcm_gain();
    int imp_is_hit = (!rh_sup && s->imp_active &&
                      (s->imp_kind == AUDIO_VCM_HIT || s->imp_kind == AUDIO_VCM_HIT_LIGHT ||
                       s->imp_kind == AUDIO_VCM_GUARD || s->imp_kind == AUDIO_VCM_BREAK));
    int loco_is_bypass = (s->loco_active &&
                          ((s->loco_kind == AUDIO_VCM_UH_GLUE && s->loco_sub == 2) ||
                           s->loco_kind == AUDIO_VCM_ARROW_FUSE ||
                           s->loco_kind == AUDIO_VCM_ABILITY_WHEEL ||
                           s->loco_kind == AUDIO_VCM_PAD_TOGGLE ||
                           (s->loco_kind == AUDIO_VCM_UH_GRAB && s->loco_sub >= 2 && s->loco_sub <= 5)));
    if (imp_gate <= 0.001f) {
        s->swing_pending = 0;
        if (!loco_is_bypass) s->loco_active = 0;
        if (!imp_is_hit) {
            s->imp_active = 0;
            s->imp_kind = AUDIO_VCM_NONE;
            s->swing_hit_merged = 0;
        }
    } else if (s->swing_pending) {
        s->swing_delay_t -= dt;
        if (s->swing_delay_t <= 0.0f) {
            s->swing_pending = 0;
            combat_vcm_start_swing(s, s->swing_near, s->swing_l, s->swing_r);
        }
    }

    if (exp_voices > 0 || s->exp_live) {
        const float pi2 = 6.2831853f;
        float safe_sr = sr > 1000.0f ? sr : 48000.0f;
        float a_hp40 = expf(-pi2 * 35.0f / safe_sr);
        float a_lp120 = 1.0f - expf(-pi2 * 130.0f / safe_sr);
        float a_hp120 = expf(-pi2 * 130.0f / safe_sr);
        float a_lp450 = 1.0f - expf(-pi2 * 450.0f / safe_sr);
        float zc_l = 0.0f, zc_h = 0.0f;
        float nframes = (float)(frames > 0 ? frames : 1);
        float dbg_l_rms[2] = {0}, dbg_l_pk[2] = {0}, dbg_h_rms[2] = {0}, dbg_h_pk[2] = {0};
        float rel_alpha = exp_voices > 0 ? 0.22f : 0.16f;

        for (int ch = 0; ch < 2; ch++) {
            float sq_l = 0.0f, pk_l = 0.0f, sq_h = 0.0f, pk_h = 0.0f;
            float prev_l = s->exp_prev_low[ch];
            float prev_m = s->exp_prev_mid[ch];
            for (int k = 0; k < frames; k++) {
                float x = exp_voices > 0 ? exp_pcm[ch][k] : 0.0f;
                float hp40 = a_hp40 * (s->exp_hp40_y[ch] + x - s->exp_hp40_x[ch]);
                s->exp_hp40_x[ch] = x;
                s->exp_hp40_y[ch] = hp40;
                s->exp_lp120_1[ch] += a_lp120 * (hp40 - s->exp_lp120_1[ch]);
                float lo = s->exp_lp120_1[ch];

                float hp120 = a_hp120 * (s->exp_hp120_y[ch] + x - s->exp_hp120_x[ch]);
                s->exp_hp120_x[ch] = x;
                s->exp_hp120_y[ch] = hp120;
                s->exp_lp450_1[ch] += a_lp450 * (hp120 - s->exp_lp450_1[ch]);
                float md = s->exp_lp450_1[ch];

                float al = fabsf(lo);
                float am = fabsf(md);
                sq_l += lo * lo;
                if (al > pk_l) pk_l = al;
                if (al > 0.002f && (lo >= 0.0f) != (prev_l >= 0.0f)) zc_l += 1.0f;
                prev_l = lo;

                sq_h += md * md;
                if (am > pk_h) pk_h = am;
                if (am > 0.002f && (md >= 0.0f) != (prev_m >= 0.0f)) zc_h += 1.0f;
                prev_m = md;
            }
            s->exp_prev_low[ch] = prev_l;
            s->exp_prev_mid[ch] = prev_m;

            float rms_l = sqrtf(sq_l / nframes);
            float rms_h = sqrtf(sq_h / nframes);
            dbg_l_rms[ch] = rms_l; dbg_l_pk[ch] = pk_l;
            dbg_h_rms[ch] = rms_h; dbg_h_pk[ch] = pk_h;
            if (exp_voices > 0) {
                s->exp_near_env = (exp_max_near > s->exp_near_env)
                    ? exp_max_near
                    : (s->exp_near_env + 0.25f * (exp_max_near - s->exp_near_env));
            }
            float exp_dist = vcm_distance_atten(s->exp_near_env, 0.12f, 0.85f, 0.08f, 1.50f);
            float norm_l = tanhf((0.60f * rms_l + 0.40f * pk_l) * 5.2f);
            float norm_h = tanhf((0.60f * rms_h + 0.40f * pk_h) * 3.8f);
            float raw_l = exp_dist * norm_l * 1.08f;
            float raw_h = exp_dist * norm_h * 0.94f;
            s->exp_env_l[ch] += (raw_l > s->exp_env_l[ch] ? 0.88f : rel_alpha) * (raw_l - s->exp_env_l[ch]);
            s->exp_env_h[ch] += (raw_h > s->exp_env_h[ch] ? 0.88f : rel_alpha) * (raw_h - s->exp_env_h[ch]);
        }

        if (zc_l >= 1.0f) {
            float hz_l = vcm_clampf((zc_l * safe_sr) / (4.0f * nframes), 44.0f, 128.0f);
            s->exp_hz_l += 0.25f * (hz_l - s->exp_hz_l);
        }
        if (zc_h >= 1.0f) {
            float hz_h = vcm_clampf((zc_h * safe_sr) / (4.0f * nframes), 130.0f, 440.0f);
            s->exp_hz_h += 0.25f * (hz_h - s->exp_hz_h);
        }

        s->exp_live = (exp_voices > 0 || s->exp_env_l[0] > 0.008f || s->exp_env_l[1] > 0.008f ||
                       s->exp_env_h[0] > 0.008f || s->exp_env_h[1] > 0.008f) ? 1 : 0;
        if (s->exp_live) {
            /* TEMP_RH_VCM_DBG: remove before final build/commit */
            static uint64_t dbg_exp_ns;
            static int dbg_exp_count;
            uint64_t now = kern_now_ns();
            if (dbg_exp_count < 80 && (now < dbg_exp_ns || now - dbg_exp_ns >= 50000000ull)) {
                dbg_exp_ns = now;
                dbg_exp_count++;
                rt_log("[rh vcm dbg] exp pcm voices=%d near=%.2f low_rms=(%.3f,%.3f) low_pk=(%.3f,%.3f) "
                       "mid_rms=(%.3f,%.3f) mid_pk=(%.3f,%.3f) env_l=(%.2f,%.2f) env_h=(%.2f,%.2f) hz=(%.0f,%.0f)",
                       exp_voices, exp_max_near, dbg_l_rms[0], dbg_l_rms[1], dbg_l_pk[0], dbg_l_pk[1],
                       dbg_h_rms[0], dbg_h_rms[1], dbg_h_pk[0], dbg_h_pk[1],
                       s->exp_env_l[0], s->exp_env_l[1], s->exp_env_h[0], s->exp_env_h[1],
                       s->exp_hz_l, s->exp_hz_h);
            }
        }
        if (!s->exp_live) combat_vcm_clear_exp_filters(s);
    }

    float b_al = 0.0f, b_fl = 70.0f, b_ah = 0.0f, b_fh = 180.0f;
    if (s->exp_blast_active) {
        float u = s->exp_blast_dur > 0.0f ? vcm_clampf(s->exp_blast_t / s->exp_blast_dur, 0.0f, 1.0f) : 1.0f;
        float td = s->exp_blast_t > 0.015f ? s->exp_blast_t - 0.015f : 0.0f;
        float env_l = s->exp_blast_t <= 0.015f ? 1.0f : expf(-td / 0.075f) * (1.0f - u * u);
        float env_h = s->exp_blast_t <= 0.015f ? 1.0f : expf(-td / 0.032f) * (1.0f - u);
        b_fl = 95.0f - 49.0f * u;
        b_al = 0.98f * s->exp_blast_amp * env_l;
        b_fh = 245.0f - 120.0f * u;
        b_ah = 0.56f * s->exp_blast_amp * env_h;
        s->exp_blast_t += dt;
        if (s->exp_blast_t >= s->exp_blast_dur) s->exp_blast_active = 0;
    }

    int have_exp = (s->exp_live || b_al > 0.005f || b_ah > 0.005f);
    int have_imp = (s->imp_active && (imp_is_hit || imp_gate > 0.001f));

    /* Stage 2C: Update sound-driven shield surfing envelope + atomic telemetry for ZL trigger */
    float spd01 = vcm_clampf((surf_speed - 0.45f) / 11.0f, 0.0f, 1.0f);
    if (surf_air || !surf_active) {
        s->surf_env = 0.0f;
        s->surf_edge_env = 0.0f;
        s->surf_live = 0;
        atomic_store_explicit(&g_surf_snd_ns, 0, memory_order_release);
    } else {
        float surf_tgt = vcm_clampf(surf_frame_lvl * 3.8f, 0.0f, 1.0f);
        if (surf_tgt > 0.01f && spd01 > 0.05f) surf_tgt = 0.55f * surf_tgt + 0.45f * spd01;
        float a_s = surf_tgt > s->surf_env ? 0.50f : 0.28f;
        s->surf_env += a_s * (surf_tgt - s->surf_env);
        float edge_tgt = surf_frame_edge ? 1.0f : 0.0f;
        s->surf_edge_env += (edge_tgt > s->surf_edge_env ? 0.45f : 0.20f) * (edge_tgt - s->surf_edge_env);
        if (surf_frame_mat != AUDIO_MAT_DEFAULT) s->surf_mat = surf_frame_mat;
        s->surf_live = (s->surf_env > 0.015f) ? 1 : 0;
        if (surf_frame_lvl > 0.002f || s->surf_live) {
            atomic_store_explicit(&g_surf_snd_mat, s->surf_mat, memory_order_release);
            atomic_store_explicit(&g_surf_snd_edge, surf_frame_edge ? 1 : 0, memory_order_release);
            atomic_store_explicit(&g_surf_snd_lvl_milli, (int)(vcm_clampf(s->surf_env, 0.0f, 1.0f) * 1000.0f + 0.5f),
                                  memory_order_release);
            atomic_store_explicit(&g_surf_snd_ns, kern_now_ns(), memory_order_release);
        }
    }

    /* Stage 2C: Track water PCM and perceptible outdoor raindrop micro-taps (no harsh continuous buzz). */
    s->water_pcm_env += (water_frame_lvl > s->water_pcm_env ? 0.65f : 0.25f) * (water_frame_lvl - s->water_pcm_env);
    float rain_tgt = vcm_clampf((rain_frame_lvl - 0.002f) * 6.0f, 0.0f, 1.0f);
    s->rain_env += (rain_tgt > s->rain_env ? 0.16f : 0.18f) * (rain_tgt - s->rain_env);
    s->rain_live = (s->rain_env > 0.015f) ? 1 : 0;
    if (s->rain_live && imp_gate > 0.001f) {
        for (int ch = 0; ch < 2; ch++) {
            s->rain_drop_a[ch] *= expf(-dt / 0.022f);
            s->rain_rng = s->rain_rng * 1664525u + 1013904223u;
            uint32_t rbits = s->rain_rng >> 16;
            float prob = 0.065f + 0.165f * s->rain_env;
            if ((float)rbits / 65535.0f < prob) {
                s->rain_rng = s->rain_rng * 1664525u + 1013904223u;
                float u_a = (float)(s->rain_rng >> 24) / 255.0f;
                float u_f = (float)((s->rain_rng >> 16) & 0xFFu) / 255.0f;
                float pk = (0.065f + 0.145f * s->rain_env) * (0.55f + 0.45f * u_a);
                if (pk > s->rain_drop_a[ch]) s->rain_drop_a[ch] = pk;
                s->rain_drop_f[ch] = 300.0f + 180.0f * u_f;
            }
        }
    } else {
        s->rain_drop_a[0] = s->rain_drop_a[1] = 0.0f;
    }

    /* Continuous Ultrahand hold hum, Ascend travel hum, and Paraglider wind buzz disabled for comfort;
     * crisp discrete activation/snap/launch/emerge/open/stow pulses remain active via loco one-shots. */
    (void)uh_hum_frame_lvl;
    (void)uh_hum_frame_sub;
    (void)player_fuse_aim;
    (void)player_gliding;
    (void)glide_frame_lvl;
    (void)glide_gust_lvl;
    (void)glide_pan_frame;
    s->ascend_active = 0;
    s->uh_hum_env = 0.0f;
    s->uh_hum_live = 0;
    s->uh_hum_sub = 0;
    s->uh_hum_hold_ns = 0;
    s->glide_wind_env = 0.0f;
    s->glide_gust_env = 0.0f;
    s->glide_pan_bias = 0.0f;
    s->glide_wind_live = 0;

    if (!freefall_air) {
        s->dive_env = 0.0f;
        s->fall_live = 0;
    } else {
        float dive_tgt = 0.0f;
        int fast_dive_ok = player_fast_dive || (fall_speed >= 24.0f && air_fall_ms >= 450);
        if (fast_dive_ok) {
            float snd_dive = vcm_clampf(dive_frame_lvl * 15.0f, 0.0f, 1.0f);
            float spd_dive = player_fast_dive
                ? fmaxf(0.28f, vcm_clampf((fall_speed - 8.0f) / 28.0f, 0.28f, 1.0f))
                : vcm_clampf((fall_speed - 23.0f) / 24.0f, 0.0f, 1.0f);
            dive_tgt = fmaxf(spd_dive * (0.72f + 0.28f * snd_dive), snd_dive);
        }
        s->dive_env += (dive_tgt > s->dive_env ? 0.32f : 0.28f) * (dive_tgt - s->dive_env);
        s->fall_live = (s->dive_env > 0.015f) ? 1 : 0;
        if (s->fall_live) s->fall_phase += dt * (44.0f + 50.0f * s->dive_env);
    }

    if (!player_bow_aiming || menu_cursor_strip()) {
        s->arrow_fuse_env = 0.0f;
        s->arrow_fuse_live = 0;
        s->arrow_fuse_sub = 0;
    } else if (arrow_fuse_frame_lvl <= 0.002f) {
        s->arrow_fuse_env *= 0.45f;
        if (s->arrow_fuse_env <= 0.015f) {
            s->arrow_fuse_env = 0.0f;
            s->arrow_fuse_live = 0;
            s->arrow_fuse_sub = 0;
        } else {
            s->arrow_fuse_live = 1;
            s->arrow_fuse_phase += dt * (28.0f + 22.0f * s->arrow_fuse_env);
        }
    } else {
        float af_tgt = vcm_clampf(arrow_fuse_frame_lvl * 5.2f, 0.0f, 1.0f);
        if (arrow_fuse_frame_sub != s->arrow_fuse_sub) {
            s->arrow_fuse_env = 0.0f;
            s->arrow_fuse_sub = arrow_fuse_frame_sub;
        }
        s->arrow_fuse_env += (af_tgt > s->arrow_fuse_env ? 0.42f : 0.28f) * (af_tgt - s->arrow_fuse_env);
        s->arrow_fuse_live = (s->arrow_fuse_env > 0.015f) ? 1 : 0;
        if (s->arrow_fuse_live) s->arrow_fuse_phase += dt * (28.0f + 22.0f * s->arrow_fuse_env);
    }

    if (!player_climbing) {
        s->climb_slip_env = 0.0f;
        s->climb_slip_live = 0;
    } else {
        float cs_tgt = vcm_clampf(climb_slip_frame_lvl * 4.5f, 0.0f, 1.0f);
        s->climb_slip_env += (cs_tgt > s->climb_slip_env ? 0.45f : 0.25f) * (cs_tgt - s->climb_slip_env);
        s->climb_slip_live = (s->climb_slip_env > 0.015f) ? 1 : 0;
        if (s->climb_slip_live) s->climb_slip_phase += dt * (34.0f + 28.0f * s->climb_slip_env);
    }

    int have_loco = (s->loco_active && (loco_is_bypass || imp_gate > 0.001f));
    int have_surf = (s->surf_live && imp_gate > 0.001f);
    int have_uh_hum = (s->uh_hum_live && (s->uh_hum_sub == 1 ? !ascend_sup : imp_gate > 0.001f));
    int have_glide_wind = (s->glide_wind_live && imp_gate > 0.001f);
    int have_fall = (s->fall_live && imp_gate > 0.001f);
    int have_arrow_fuse = (s->arrow_fuse_live != 0 && !rh_sup);
    int have_climb_slip = (s->climb_slip_live && imp_gate > 0.001f);
    int have_rain = (s->rain_live && imp_gate > 0.001f);

    if (have_exp) {
        s->arrow_fuse_env = 0.0f;
        s->arrow_fuse_live = 0;
        s->arrow_fuse_sub = 0;
        have_arrow_fuse = 0;
    }

    /* Stop/pause sensor_ping immediately if any other haptic/VCM or native game rumble is active. */
    if (have_loco && s->loco_kind == AUDIO_VCM_SENSOR &&
        (have_exp || have_imp || have_surf || have_uh_hum || have_glide_wind ||
         have_fall || have_arrow_fuse || have_climb_slip || rh_game_rumble_amp() > 0.02f)) {
        s->loco_active = 0;
        have_loco = 0;
    }

    if (!have_exp && !have_imp && !have_loco && !have_surf &&
        !have_uh_hum && !have_glide_wind && !have_fall && !have_arrow_fuse && !have_climb_slip && !have_rain) {
        if (s->vcm_pushed) {
            rh_audio_vcm_clear();
            s->vcm_pushed = 0;
        }
        return;
    }

    float pcm_l0 = s->exp_live ? s->exp_env_l[0] : 0.0f;
    float pcm_l1 = s->exp_live ? s->exp_env_l[1] : 0.0f;
    float pcm_h0 = s->exp_live ? s->exp_env_h[0] : 0.0f;
    float pcm_h1 = s->exp_live ? s->exp_env_h[1] : 0.0f;
    float b_l0 = b_al * s->exp_blast_l, b_l1 = b_al * s->exp_blast_r;
    float b_h0 = b_ah * s->exp_blast_l, b_h1 = b_ah * s->exp_blast_r;
    float e_l0 = fmaxf(pcm_l0, b_l0);
    float e_l1 = fmaxf(pcm_l1, b_l1);
    float e_h0 = fmaxf(pcm_h0, b_h0);
    float e_h1 = fmaxf(pcm_h1, b_h1);
    float e_l_avg = 0.5f * (e_l0 + e_l1);
    float e_h_avg = 0.5f * (e_h0 + e_h1);
    float pcm_l_avg = 0.5f * (pcm_l0 + pcm_l1);
    float pcm_h_avg = 0.5f * (pcm_h0 + pcm_h1);
    float exp_w_l = pcm_l_avg + b_al;
    float exp_w_h = pcm_h_avg + b_ah;
    float exp_fl = exp_w_l > 1e-5f ? (s->exp_hz_l * pcm_l_avg + b_fl * b_al) / exp_w_l : b_fl;
    float exp_fh = exp_w_h > 1e-5f ? (s->exp_hz_h * pcm_h_avg + b_fh * b_ah) / exp_w_h : b_fh;

    float i_al = 0.0f, i_fl = 110.0f, i_ah = 0.0f, i_fh = 260.0f;
    if (have_imp) {
        float hit_g = imp_is_hit ? 1.0f : imp_gate;
        float u = s->imp_dur > 0.0f ? vcm_clampf(s->imp_t / s->imp_dur, 0.0f, 1.0f) : 1.0f;
        i_fl = s->imp_fl0 + (s->imp_fl1 - s->imp_fl0) * u;
        i_al = s->imp_al0 * expf(-s->imp_t / s->imp_tau_l) * hit_g;
        i_fh = s->imp_fh0 + (s->imp_fh1 - s->imp_fh0) * u;
        i_ah = s->imp_ah0 * expf(-s->imp_t / s->imp_tau_h) * hit_g;
        s->imp_t += dt;
        if (s->imp_t >= s->imp_dur) s->imp_active = 0;
    }

    float bed_l = 0.0f, bed_h = 0.0f, bed_fl = 108.0f, bed_fh = 240.0f;

    float l_al = 0.0f, r_al = 0.0f, l_ah = 0.0f, r_ah = 0.0f;
    float fl = 80.0f, fh = 240.0f;
    if (have_exp || have_imp) {
        /* Tier 1 (Stage 2B Combat) takes priority; still layer subtle Fuse/UH bed and fuse_bond when not exploding. */
        float f_al = 0.0f, f_fl = 130.0f, f_ah = 0.0f, f_fh = 340.0f;
        if (s->loco_active) {
            if (!have_exp && ((s->loco_kind == AUDIO_VCM_UH_GLUE && s->loco_sub == 2) ||
                              s->loco_kind == AUDIO_VCM_ABILITY_WHEEL)) {
                float u = s->loco_dur > 0.0f ? vcm_clampf(s->loco_t / s->loco_dur, 0.0f, 1.0f) : 1.0f;
                f_fl = s->loco_fl0 + (s->loco_fl1 - s->loco_fl0) * u;
                f_al = s->loco_al0 * expf(-s->loco_t / s->loco_tau_l);
                f_fh = s->loco_fh0 + (s->loco_fh1 - s->loco_fh0) * u;
                f_ah = s->loco_ah0 * expf(-s->loco_t / s->loco_tau_h);
            }
            s->loco_t += dt;
            if (s->loco_t >= s->loco_dur) s->loco_active = 0;
        }
        float b_l = !have_exp ? bed_l : 0.0f;
        float b_h = !have_exp ? bed_h : 0.0f;
        l_al = fminf(1.0f, e_l0 + i_al * s->imp_l + b_l + f_al * s->loco_l);
        r_al = fminf(1.0f, e_l1 + i_al * s->imp_r + b_l + f_al * s->loco_r);
        l_ah = fminf(1.0f, e_h0 + i_ah * s->imp_l + b_h + f_ah * s->loco_l);
        r_ah = fminf(1.0f, e_h1 + i_ah * s->imp_r + b_h + f_ah * s->loco_r);
        float sum_l = e_l_avg + i_al + b_l + f_al;
        float sum_h = e_h_avg + i_ah + b_h + f_ah;
        fl = sum_l > 1e-5f ? (exp_fl * e_l_avg + i_fl * i_al + bed_fl * b_l + f_fl * f_al) / sum_l : 80.0f;
        fh = sum_h > 1e-5f ? (exp_fh * e_h_avg + i_fh * i_ah + bed_fh * b_h + f_fh * f_ah) / sum_h : 240.0f;
    } else if (have_surf || have_loco || have_uh_hum || have_glide_wind || have_fall || have_arrow_fuse || have_climb_slip) {
        /* Tier 2 (Stage 2C/2D Traversal & Ability: Shield Surf, Footsteps, Horse, Glide, Freefall/Dive, Climb, Ultrahand) */
        float sl = 0.0f, sh = 0.0f, sfl = 80.0f, sfh = 240.0f;
        if (have_surf) {
            float g = s->surf_env * imp_gate;
            float rough = s->surf_mat == AUDIO_MAT_HARD ? 1.0f : s->surf_mat == AUDIO_MAT_MED ? 0.55f :
                          s->surf_mat == AUDIO_MAT_WATER ? 0.20f : 0.25f;
            float base_fl = s->surf_mat == AUDIO_MAT_HARD ? 88.0f : s->surf_mat == AUDIO_MAT_MED ? 74.0f :
                            s->surf_mat == AUDIO_MAT_WATER ? 64.0f : 62.0f;
            float base_fh = s->surf_mat == AUDIO_MAT_HARD ? 260.0f : s->surf_mat == AUDIO_MAT_MED ? 185.0f :
                            s->surf_mat == AUDIO_MAT_WATER ? 215.0f : 220.0f;
            float drv = 0.55f * g + 0.45f * spd01;
            sfl = base_fl + (s->surf_mat == AUDIO_MAT_HARD ? 44.0f : 30.0f) * drv;
            sfh = base_fh + (s->surf_mat == AUDIO_MAT_HARD ? 150.0f : 105.0f) * drv + 45.0f * s->surf_edge_env;
            sl = (0.040f + 0.080f * g + 0.035f * rough * g) * (0.60f + 0.40f * spd01);
            sh = (0.030f + 0.070f * g + 0.045f * rough * g + 0.050f * s->surf_edge_env) * (0.60f + 0.40f * spd01);
            combat_vcm_log_stage2c("surf", surf_frame_edge ? AUDIO_VCM_SURF_EDGE : AUDIO_VCM_SURF_FAST,
                                   s->surf_mat, sl > sh ? sl : sh, s->surf_edge_env, spd01);
        }
        float cl_l = 0.0f, cl_r = 0.0f, ch_l = 0.0f, ch_r = 0.0f, cfl = 100.0f, cfh = 240.0f;
        if (have_uh_hum) {
            float g = s->uh_hum_env;
            int is_ascend = (s->uh_hum_sub == 1);
            float ufl, ufh, ul, uh;
            if (is_ascend) {
                float wave = 0.86f + 0.14f * sinf(s->ascend_phase);
                float fade = vcm_clampf(g * 4.0f, 0.0f, 1.0f);
                ufl = 74.0f + 46.0f * g;
                ufh = 205.0f + 130.0f * g;
                ul = (0.020f + 0.190f * g) * wave * fade;
                uh = (0.025f + 0.235f * g) * (1.10f - 0.10f * wave) * fade;
            } else {
                ufl = bed_fl;
                ufh = bed_fh;
                ul = bed_l;
                uh = bed_h;
            }
            float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
            cfl = (cl_m + ul) > 1e-5f ? (cfl * cl_m + ufl * ul) / (cl_m + ul) : ufl;
            cfh = (ch_m + uh) > 1e-5f ? (cfh * ch_m + ufh * uh) / (ch_m + uh) : ufh;
            cl_l += ul; cl_r += ul; ch_l += uh; ch_r += uh;
            combat_vcm_log_stage2d(is_ascend ? "ascend_trav" : "uh_hum", AUDIO_VCM_UH_HUM,
                                   AUDIO_MAT_DEFAULT, g, ul, uh);
        }
        if (have_glide_wind) {
            float g = s->glide_wind_env;
            float gu = s->glide_gust_env;
            float flutter = 0.90f + 0.10f * sinf(s->glide_phase);
            float buffet = 0.78f + 0.14f * sinf(s->glide_phase * 1.37f) + 0.08f * sinf(s->glide_phase * 2.11f);
            float sway = 0.07f * sinf(s->glide_phase * 0.45f);
            float dir = vcm_clampf(sway + s->glide_pan_bias * (0.45f + 0.55f * gu), -0.45f, 0.45f);
            float gfl = 56.0f + 12.0f * g + 22.0f * gu;
            float gfh = 195.0f + 45.0f * g + 110.0f * gu;
            float gl_base = (0.006f + 0.010f * g) * flutter;
            float gh_base = (0.010f + 0.014f * g) * (1.06f - 0.06f * flutter);
            float gl_gust = (0.045f + 0.032f * gu) * gu * buffet;
            float gh_gust = (0.072f + 0.045f * gu) * gu * (1.10f - 0.10f * buffet);
            float gl = (gl_base + gl_gust) * imp_gate;
            float gh = (gh_base + gh_gust) * imp_gate;
            float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
            cfl = (cl_m + gl) > 1e-5f ? (cfl * cl_m + gfl * gl) / (cl_m + gl) : gfl;
            cfh = (ch_m + gh) > 1e-5f ? (cfh * ch_m + gfh * gh) / (ch_m + gh) : gfh;
            cl_l += gl * (1.0f - dir); cl_r += gl * (1.0f + dir);
            ch_l += gh * (1.0f - dir); ch_r += gh * (1.0f + dir);
            combat_vcm_log_stage2d(gu > 0.15f ? "glide_gust" : "glide_wind", AUDIO_VCM_GLIDE_WIND, AUDIO_MAT_SOFT,
                                   fmaxf(g, gu), gl, gh);
        }
        if (have_fall) {
            float d = s->dive_env;
            float buffet = 0.78f + 0.14f * sinf(s->fall_phase) + 0.08f * sinf(s->fall_phase * 1.73f);
            float ffl = 54.0f - 14.0f * d;
            float ffh = 225.0f + 95.0f * d;
            float fl_a = (0.070f + 0.135f * d) * buffet * imp_gate;
            float fh_a = (0.042f + 0.095f * d) * (1.08f - 0.08f * buffet) * imp_gate;
            float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
            cfl = (cl_m + fl_a) > 1e-5f ? (cfl * cl_m + ffl * fl_a) / (cl_m + fl_a) : ffl;
            cfh = (ch_m + fh_a) > 1e-5f ? (cfh * ch_m + ffh * fh_a) / (ch_m + fh_a) : ffh;
            cl_l += fl_a; cl_r += fl_a; ch_l += fh_a; ch_r += fh_a;
            combat_vcm_log_stage2d("fall_dive", AUDIO_VCM_DIVE_WIND, AUDIO_MAT_DEFAULT, d, fl_a, fh_a);
        }
        if (have_arrow_fuse) {
            float a = s->arrow_fuse_env;
            float mod = 0.84f + 0.16f * sinf(s->arrow_fuse_phase);
            int asub = s->arrow_fuse_sub;
            float afl = (asub == 3) ? 160.0f : (asub == 2) ? 132.0f : (asub == 5) ? 98.0f : (asub == 1) ? 88.0f : 112.0f;
            float afh = (asub == 3) ? 540.0f : (asub == 2) ? 395.0f : (asub == 5) ? 345.0f : (asub == 1) ? 265.0f : 320.0f;
            float al = (0.016f + 0.028f * a) * mod;
            float ah = (0.024f + 0.042f * a) * (1.08f - 0.08f * mod);
            if (asub == 3) {
                float buzz = 0.72f + 0.28f * fabsf(sinf(s->arrow_fuse_phase * 3.1f));
                float spark = fmaxf(0.0f, sinf(s->arrow_fuse_phase * 7.3f) * sinf(s->arrow_fuse_phase * 11.7f));
                afl = 160.0f + 35.0f * spark;
                afh = 540.0f + 140.0f * spark;
                al = (0.036f + 0.068f * a) * buzz;
                ah = (0.068f + 0.135f * a) * (0.85f + 0.45f * spark);
            }
            float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
            cfl = (cl_m + al) > 1e-5f ? (cfl * cl_m + afl * al) / (cl_m + al) : afl;
            cfh = (ch_m + ah) > 1e-5f ? (cfh * ch_m + afh * ah) / (ch_m + ah) : afh;
            cl_l += al * 0.72f; cl_r += al * 1.00f;
            ch_l += ah * 0.72f; ch_r += ah * 1.00f;
            combat_vcm_log_stage2d("arrow_hold", AUDIO_VCM_ARROW_FUSE, AUDIO_MAT_DEFAULT, a, al, ah);
        }
        if (have_climb_slip) {
            float e = s->climb_slip_env;
            float skid = 0.76f + 0.16f * sinf(s->climb_slip_phase) + 0.08f * sinf(s->climb_slip_phase * 2.13f);
            float csfl = 88.0f - 20.0f * e;
            float csfh = 320.0f + 140.0f * e;
            float csal = (0.045f + 0.095f * e) * skid * imp_gate;
            float csah = (0.070f + 0.150f * e) * (1.06f - 0.06f * skid) * imp_gate;
            float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
            cfl = (cl_m + csal) > 1e-5f ? (cfl * cl_m + csfl * csal) / (cl_m + csal) : csfl;
            cfh = (ch_m + csah) > 1e-5f ? (cfh * ch_m + csfh * csah) / (ch_m + csah) : csfh;
            cl_l += csal; cl_r += csal;
            ch_l += csah; ch_r += csah;
            combat_vcm_log_stage2d("climb_slip_cont", AUDIO_VCM_CLIMB_GRAB, AUDIO_MAT_DEFAULT, e, csal, csah);
        }
        float t_al = 0.0f, t_fl = 90.0f, t_ah = 0.0f, t_fh = 240.0f;
        if (have_loco) {
            float loco_g = loco_is_bypass ? 1.0f : imp_gate;
            float u = s->loco_dur > 0.0f ? vcm_clampf(s->loco_t / s->loco_dur, 0.0f, 1.0f) : 1.0f;
            float pcm_mod = 1.0f;
            float win_l = 1.0f, win_h = 1.0f;
            if (s->loco_kind == AUDIO_VCM_WATER || s->loco_kind == AUDIO_VCM_WATER_DEEP) {
                pcm_mod = 1.00f + 0.18f * vcm_clampf(s->water_pcm_env * 4.0f, 0.0f, 1.0f);
                win_l = 1.0f - u * u;
                win_h = 1.0f - u;
            } else if (s->loco_kind == AUDIO_VCM_HORSE_STEP) {
                win_l = 1.0f - u * u;
                win_h = 1.0f - u * u;
            }
            t_fl = s->loco_fl0 + (s->loco_fl1 - s->loco_fl0) * u;
            t_al = s->loco_al0 * expf(-s->loco_t / s->loco_tau_l) * loco_g * pcm_mod * win_l;
            t_fh = s->loco_fh0 + (s->loco_fh1 - s->loco_fh0) * u;
            t_ah = s->loco_ah0 * expf(-s->loco_t / s->loco_tau_h) * loco_g * pcm_mod * win_h;
            s->loco_t += dt;
            if (s->loco_t >= s->loco_dur) s->loco_active = 0;
        }
        float bg_l_l = sl + cl_l, bg_l_r = sl + cl_r;
        float bg_h_l = sh + ch_l, bg_h_r = sh + ch_r;
        float cl_m = 0.5f * (cl_l + cl_r), ch_m = 0.5f * (ch_l + ch_r);
        l_al = bg_l_l + t_al * s->loco_l;
        r_al = bg_l_r + t_al * s->loco_r;
        l_ah = bg_h_l + t_ah * s->loco_l;
        r_ah = bg_h_r + t_ah * s->loco_r;
        float wl = sl + cl_m + t_al, wh = sh + ch_m + t_ah;
        fl = wl > 1e-5f ? (sfl * sl + cfl * cl_m + t_fl * t_al) / wl : sfl;
        fh = wh > 1e-5f ? (sfh * sh + cfh * ch_m + t_fh * t_ah) / wh : sfh;
    } else {
        /* Tier 3 (Stage 2C Rain): crisp stereophonic drops with subtle low-band body so drops are perceptible outdoors. */
        l_ah = s->rain_drop_a[0] * imp_gate;
        r_ah = s->rain_drop_a[1] * imp_gate;
        l_al = l_ah * 0.25f;
        r_al = r_ah * 0.25f;
        fl = 125.0f;
        fh = 0.5f * (s->rain_drop_f[0] + s->rain_drop_f[1]);
        if (fh < 40.0f) fh = 340.0f;
        combat_vcm_log_stage2c("rain", AUDIO_VCM_RAIN, AUDIO_MAT_WATER, s->rain_env, l_ah, r_ah);
    }

    int rain_only = (!have_exp && !have_imp && !have_surf && !have_loco &&
                     !have_uh_hum && !have_glide_wind && !have_fall &&
                     !have_arrow_fuse && !have_climb_slip && have_rain &&
                     (l_ah > 0.01f || r_ah > 0.01f));
    int vcm_mode = (have_loco && s->loco_kind == AUDIO_VCM_ABILITY_WHEEL)
        ? RH_AUDIO_VCM_REPLACE
        : (have_exp || loco_is_bypass || have_arrow_fuse || rain_only ||
           (have_imp && have_uh_hum && s->uh_hum_sub == 0))
            ? RH_AUDIO_VCM_BLEND
            : (imp_is_hit ? RH_AUDIO_VCM_REPLACE : RH_AUDIO_VCM_YIELD);
    rh_audio_vcm_set_ex(l_al, fl, l_ah, fh, r_al, fl, r_ah, fh, vcm_mode);
    s->vcm_pushed = 1;
}
#else
void audio_mixer_rh_flush(void) {}
uint64_t audio_mixer_blood_moon_ns(void) { return 0; }
void audio_mixer_hazard_telemetry(uint64_t now_ns, int *out_hazard, uint32_t *out_ttl_ms, uint64_t *out_low_hp_ns) {
    (void)now_ns;
    if (out_hazard) *out_hazard = AUDIO_HAZARD_NONE;
    if (out_ttl_ms) *out_ttl_ms = 0;
    if (out_low_hp_ns) *out_low_hp_ns = 0;
}
void audio_mixer_hazard_clear(int hazard) { (void)hazard; }
int audio_mixer_surf_telemetry(uint64_t now_ns, int *out_mat, int *out_edge, float *out_level) {
    (void)now_ns;
    if (out_mat) *out_mat = AUDIO_MAT_DEFAULT;
    if (out_edge) *out_edge = 0;
    if (out_level) *out_level = 0.0f;
    return 0;
}
#endif

static unsigned audio_revision(const AudioRenderer *r) { unsigned byte = r->revision >> 24; return byte >= '0' ? byte - '0' : 0; }
static void report_once(Mixer *m, unsigned bit, const char *msg, int value) {
    if (m->reported & (1u << bit)) return;
    m->reported |= 1u << bit;
    rt_log("audio: %s (%d)", msg, value);
}

// ---- output: SDL3 audio stream fed from the ring
// How much audio the output waits for before it starts, and again after an underrun: TOTK_AUDIO_PREFILL_MS rounded up
// to whole 5 ms render blocks. Returns -1 for a value outside 0..500 ms.
// The Linux default is higher: at 20 ms PipeWire's queue (max(prefill, two 1024-sample periods)) underran
// thousands of times within minutes in busy scenes, and 60 ms removed the underruns.
#ifdef __linux__
#define PREFILL_DEFAULT_MS 60
#else
#define PREFILL_DEFAULT_MS 20
#endif
static int prefill_blocks_for(const char *e) {
    if (!e || !*e) return PREFILL_DEFAULT_MS / 5;
    char *end;
    double ms = strtod(e, &end);
    if (end == e || *end || !(ms >= 0) || ms > 500) return -1;
    return (int)ceil(ms / 5.0);
}

// TOTK_AUDIO_DEVICE: the playback device by the name SDL reports (SDL_GetAudioDeviceName), since SDL's device ids
// change between runs. Unset, empty or "default": the system default, which SDL follows when Windows changes it.
static int device_is_default(const char *want) { return !want || !*want || !strcmp(want, "default"); }

// The device for `want`: the first playback device of that name, *found 1; else the system default, *found 0 for a name
// SDL does not list (unplugged). The default asks SDL nothing.
static SDL_AudioDeviceID device_pick(const char *want, int *found) {
    *found = 1;
    if (device_is_default(want)) return SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
    int n = 0;
    SDL_AudioDeviceID *ids = SDL_GetAudioPlaybackDevices(&n), id = 0;
    for (int i = 0; ids && i < n && !id; i++) {
        const char *name = SDL_GetAudioDeviceName(ids[i]);
        if (name && !strcmp(name, want)) id = ids[i];
    }
    SDL_free(ids);
    *found = id != 0;
    return id ? id : SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
}

int audio_output_devices(char (*names)[AUDIO_DEVICE_NAME_MAX], int max) {
    if (!SDL_WasInit(SDL_INIT_AUDIO)) return 0;   // TOTK_AUDIO=none or no output: nothing to pick
    int n = 0, k = 0;
    SDL_AudioDeviceID *ids = SDL_GetAudioPlaybackDevices(&n);
    for (int i = 0; ids && i < n && k < max; i++) {
        const char *name = SDL_GetAudioDeviceName(ids[i]);
        if (name && *name && strlen(name) < AUDIO_DEVICE_NAME_MAX) snprintf(names[k++], AUDIO_DEVICE_NAME_MAX, "%s", name);
    }
    SDL_free(ids);
    return k;
}

// TOTK_AUDIO_CHANNELS: the output channels of this run, decided once. stereo gives 2; 5.1 gives 6 (FL FR C LFE RL RR,
// the device sink's order and SDL's); auto gives 6 when the chosen playback device (TOTK_AUDIO_DEVICE at start, the
// system default without one) has at least six channels (a 5.1
// or 7.1 speaker setup in Windows; SDL places 5.1 on 7.1) and 2 otherwise. IAudioDevice reports the same count to the
// game (GetActiveChannelCount), which picks its sink layout from it. TOTK_AUDIO=none: 2, without touching SDL.
static int output_channels(void) {
    static _Atomic int decided;
    int n = atomic_load(&decided);
    if (n) return n;
    const char *want = cfg_value("TOTK_AUDIO_CHANNELS"), *mode = cfg_get("TOTK_AUDIO");
    if ((mode && !strcmp(mode, "none")) || cfg_get("TOTK_AUDIO_OFF")) n = 2;
    else if (!strcmp(want, "5.1")) n = 6;
    else if (!strcmp(want, "stereo")) n = 2;
    else {
        SDL_AudioSpec dev = {0};
        int found, ok = SDL_InitSubSystem(SDL_INIT_AUDIO);
        SDL_AudioDeviceID id = ok ? device_pick(cfg_get("TOTK_AUDIO_DEVICE"), &found) : 0;
        n = ok && SDL_GetAudioDeviceFormat(id, &dev, NULL) && dev.channels >= 6 ? 6 : 2;
        const char *name = ok ? SDL_GetAudioDeviceName(id) : NULL;
        rt_log("audio: TOTK_AUDIO_CHANNELS=auto: device '%s' has %d channels, output %s", name ? name : "?",
               dev.channels, n == 6 ? "5.1" : "stereo");
    }
    int expected = 0;
    return atomic_compare_exchange_strong(&decided, &expected, n) ? n : expected;
}

// Fills `frames` output frames from the ring (zeros for what is missing). Lock-free; runs on SDL's audio thread.
static void ring_pull(Mixer *m, float *out, uint32_t frames) {
    const int oc = m->channels;
    atomic_fetch_add(&m->callback_frames, frames);
    unsigned epoch = atomic_load_explicit(&m->stop_epoch, memory_order_acquire);
    uint64_t rd = atomic_load(&m->rd), wr = atomic_load_explicit(&m->wr, memory_order_acquire), have = wr - rd;
    if (epoch != m->callback_epoch) {   // the renderer stopped: drop what was queued before the stop
        uint64_t until = atomic_load_explicit(&m->flush_until, memory_order_acquire);
        if (until > rd) {
            rd = until < wr ? until : wr;
            atomic_store_explicit(&m->rd, rd, memory_order_release);
        }
        have = wr - rd;
        m->callback_epoch = epoch;
        m->ready = 0;
    }
    if (!atomic_load_explicit(&m->playing, memory_order_acquire)) {
        memset(out, 0, (size_t)frames * oc * sizeof(float));
        m->ready = 0;
        atomic_store_explicit(&m->rd, wr, memory_order_release);
        return;
    }
    uint64_t prefill = (uint64_t)m->frame * (uint64_t)m->prefill;
    if (prefill < frames) prefill = frames;
    if (prefill > RING_FRAMES) prefill = RING_FRAMES;
    if (!m->ready) {
        // Never wait for more queued audio than the ring can hold with one render block still fitting (e.g. a 240-frame
        // block at 48 kHz in a 16384-frame ring): otherwise a large device request would leave the output silent forever.
        if (have < prefill && have + (uint64_t)m->frame <= RING_FRAMES) {
            memset(out, 0, (size_t)frames * oc * sizeof(float));
            return;
        }
        m->ready = 1;
    }
    uint64_t keep = (prefill > (uint64_t)m->target ? prefill : (uint64_t)m->target) + frames;
    uint64_t slack = (uint64_t)m->rate * QUEUE_SLACK_MS / 1000;
    if (have > keep + slack) {   // piled up while the device stalled: skip the oldest, keep target + request
        atomic_fetch_add(&m->skipped_frames, have - keep);
        rd = wr - keep;
        have = keep;
    }
    uint32_t n = frames < have ? frames : (uint32_t)have;
    uint64_t nonzero = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t k = (rd + i) % RING_FRAMES;
        int sound = 0;
        for (int c = 0; c < oc; c++) {
            out[oc * i + c] = m->ring[oc * k + c];
            sound |= out[oc * i + c] != 0;
        }
        nonzero += sound;
    }
    atomic_fetch_add(&m->callback_nonzero, nonzero);
    if (n < frames) {
        memset(out + (size_t)oc * n, 0, (size_t)(frames - n) * oc * sizeof(float));
        atomic_fetch_add(&m->underruns, 1);
        atomic_fetch_add(&m->missing_frames, frames - n);
        m->ready = 0;
    }
    atomic_store_explicit(&m->rd, rd + n, memory_order_release);
}

static void SDLCALL sdl_pull(void *user, SDL_AudioStream *stream, int additional, int total) {
    (void)total;
    Mixer *m = user;
    float tmp[OUT_MAX * 1024];
    const uint32_t frame_bytes = (uint32_t)m->channels * sizeof(float);
    atomic_store_explicit(&m->pulled_ns, kern_now_ns(), memory_order_release);
    while (additional > 0) {
        uint32_t frames = (uint32_t)additional / frame_bytes;
        if (!frames) break;
        if (frames > 1024) frames = 1024;
        ring_pull(m, tmp, frames);
        if (!SDL_PutAudioStreamData(stream, tmp, (int)(frames * frame_bytes))) break;
        additional -= (int)(frames * frame_bytes);
    }
}

// The pacing figures of the stream's device: its period, the output target and the stall time. Set before the stream
// is resumed; the render thread reads target and stall_ns while a switch sets them (audio_mixer_pace_ns).
static void output_timing(Mixer *m, SDL_AudioSpec *dev) {
    int period = 0;
    if (!SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(m->stream), dev, &period) || period <= 0) period = m->frame;
    m->period = period;
    int target = m->frame * m->prefill > 2 * period ? m->frame * m->prefill : 2 * period;
    __atomic_store_n(&m->target, target > RING_FRAMES / 2 ? RING_FRAMES / 2 : target, __ATOMIC_RELAXED);
    uint64_t period_ns = (uint64_t)period * 1000000000ull / (uint64_t)m->rate;
    __atomic_store_n(&m->stall_ns, 4 * period_ns > STALL_MS * 1000000ull ? 4 * period_ns : STALL_MS * 1000000ull,
                     __ATOMIC_RELAXED);
}

static void output_log(Mixer *m, const char *what, const SDL_AudioSpec *dev) {
    const char *name = SDL_GetAudioDeviceName(SDL_GetAudioStreamDevice(m->stream));
    rt_log("audio: SDL device '%s' %s, %d Hz %s float (device %d channels), prefill %d ms, device period %d frames; "
           "the device paces rendering at %.1f ms queued", name ? name : "?", what, m->rate,
           m->channels == 6 ? "5.1" : "stereo", dev->channels, m->prefill * 5, m->period, m->target * 1000.0 / m->rate);
}

static void output_worker_start(Mixer *m);

static void output_open(Mixer *m, int rate) {
    const char *mode = cfg_get("TOTK_AUDIO");
    if ((mode && !strcmp(mode, "none")) || cfg_get("TOTK_AUDIO_OFF")) {
        rt_log("audio: TOTK_AUDIO=none: mixing without a device");
        return;
    }
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        rt_log("audio: SDL audio init failed (%s): mixing without sound", SDL_GetError());
        return;
    }
    m->audio_init = 1;
    const char *want = cfg_get("TOTK_AUDIO_DEVICE");
    int found;
    m->open_id = device_pick(want, &found);
    if (!found) rt_log("audio: TOTK_AUDIO_DEVICE '%s' is not connected: the system default plays", want);
    SDL_AudioSpec spec = {SDL_AUDIO_F32, m->channels, rate};
    m->stream = SDL_OpenAudioDeviceStream(m->open_id, &spec, sdl_pull, m);
    if (!m->stream) {
        rt_log("audio: no output device (%s): retrying in the background", SDL_GetError());
        m->open_id = 0;
        m->watch_ver = cfg_version();
        output_worker_start(m);
        return;
    }
    SDL_AudioSpec dev = {0};
    output_timing(m, &dev);
    if (!SDL_ResumeAudioStreamDevice(m->stream)) {
        rt_log("audio: starting the output failed (%s): retrying in the background", SDL_GetError());
        SDL_DestroyAudioStream(m->stream);
        m->stream = NULL;
        m->open_id = 0;
        m->watch_ver = cfg_version();
        output_worker_start(m);
        return;
    }
    atomic_store_explicit(&m->device_ok, 1, memory_order_release);
    output_log(m, "opened", &dev);
    m->watch_ver = cfg_version();
    if (!device_is_default(want)) output_worker_start(m);   // watches the chosen device from the start
}

// ---- switching the output device while the game plays (TOTK_AUDIO_DEVICE is live)
// One worker thread per mixer, started when a device is first chosen, owns the stream from then on: it opens the new
// device (tens of ms) off the render thread, so the game's audio never waits for it. Once a second, and at once when
// cfg changes, it resolves the setting again: a chosen device that disappears falls back to the system default, and the
// output returns to it within a second of it being plugged in again. SDL's device events are not used: on Windows
// nothing pumps SDL's event queue (the window is Win32, gfx_window_win.c), while SDL's device list stays current.

// Moves the output to device `id` with the same spec; SDL converts to the device's own format and channels.
static void output_switch(Mixer *m, SDL_AudioDeviceID id) {
    int recovering = !m->stream;
    SDL_AudioSpec spec = {SDL_AUDIO_F32, m->channels, m->rate};
    SDL_AudioStream *s = SDL_OpenAudioDeviceStream(id, &spec, sdl_pull, m);   // opens paused: no callback yet
    if (!s) {
        if (!recovering || m->failed_id != id) {
            const char *name = SDL_GetAudioDeviceName(id);
            rt_log("audio: opening device '%s' failed (%s): %s", name ? name : "?", SDL_GetError(),
                   recovering ? "retrying in the background" : "the output stays where it was");
        }
        m->failed_id = id;   // not tried again until the setting or the device list leads elsewhere
        return;
    }
    if (recovering) {
        m->ready = 0;
        atomic_store_explicit(&m->pulled_ns, 0, memory_order_release);
        m->stream = s;
        SDL_AudioSpec dev = {0};
        output_timing(m, &dev);
        if (!SDL_ResumeAudioStreamDevice(s)) {
            if (m->failed_id != id)
                rt_log("audio: starting the output failed (%s): retrying in the background", SDL_GetError());
            m->failed_id = id;
            SDL_DestroyAudioStream(s);
            m->stream = NULL;
            return;
        }
        m->open_id = id;
        m->failed_id = 0;
        atomic_store_explicit(&m->device_ok, 1, memory_order_release);
        output_log(m, "opened", &dev);
        return;
    }
    SDL_DestroyAudioStream(m->stream);   // closes the old device; returns once its callback has finished
    m->stream = s;
    m->open_id = id;
    m->failed_id = 0;
    // No callback runs until the resume: its prefill starts over, and the render thread paces by its timer (pulled_ns
    // 0) until the new device asks for audio. The ring and the game go on; ring_pull trims what piled up meanwhile.
    m->ready = 0;
    atomic_store_explicit(&m->pulled_ns, 0, memory_order_release);
    SDL_AudioSpec dev = {0};
    output_timing(m, &dev);
    if (!SDL_ResumeAudioStreamDevice(s)) rt_log("audio: starting the output failed (%s)", SDL_GetError());
    output_log(m, "switched to", &dev);
}

static void output_worker(void *p) {
    Mixer *m = p;
    while (!atomic_load(&m->worker_quit)) {
        const char *want = cfg_get("TOTK_AUDIO_DEVICE");
        int found, recovering = !m->stream;
        SDL_AudioDeviceID id = device_pick(want, &found);
        if (recovering || (id != m->open_id && id != m->failed_id)) {
            if (!recovering && !found)
                rt_log("audio: TOTK_AUDIO_DEVICE '%s' is not connected: switching to the system default", want);
            output_switch(m, id);
        }
        if (!recovering && id == m->open_id) m->failed_id = 0;
        plat_event_wait_ns(&m->wake, 1000000000ull);
    }
}

static void output_worker_start(Mixer *m) {
    plat_event_init(&m->wake, 0, 0);
    m->worker = plat_thread_new(output_worker, m, "audio-out");
    if (!m->worker) rt_log("audio: no output worker thread: the device stays as it is until the next start");
}

// Render thread: wakes the worker when cfg changed, or starts it when a device is chosen for the first time. Until the
// worker runs the stream plays on the system default (output_open), so an unset setting costs this check alone.
static void output_watch(Mixer *m) {
    unsigned ver = cfg_version();
    if (ver == m->watch_ver) return;
    m->watch_ver = ver;
    if (m->worker) plat_event_set(&m->wake);
    else if (!device_is_default(cfg_get("TOTK_AUDIO_DEVICE"))) output_worker_start(m);
}

int64_t audio_mixer_pace_ns(AudioRenderer *r, uint64_t now) {
    Mixer *m = r->mixer;
    if (m && m->audio_init) output_watch(m);
    if (!m || !atomic_load_explicit(&m->device_ok, memory_order_acquire) ||
        !atomic_load_explicit(&m->playing, memory_order_acquire)) return -1;
    uint64_t pulled = atomic_load_explicit(&m->pulled_ns, memory_order_acquire);
    if (!pulled || (now > pulled && now - pulled > __atomic_load_n(&m->stall_ns, __ATOMIC_RELAXED))) return -1;
    uint64_t have = atomic_load(&m->wr) - atomic_load_explicit(&m->rd, memory_order_acquire);
    uint64_t target = (uint64_t)__atomic_load_n(&m->target, __ATOMIC_RELAXED);
    if (have < target) return 0;
    int64_t ns = (int64_t)((have - target + 1) * 1000000000ull / (uint64_t)m->rate);
    return ns < 500000 ? 500000 : ns;   // until the device has taken it below the target
}

// Render thread only.
static void output_push(Mixer *m, const float *out, int frames) {
    if (!atomic_load_explicit(&m->device_ok, memory_order_acquire)) return;
    const int oc = m->channels;
    uint64_t wr = atomic_load(&m->wr), rd = atomic_load_explicit(&m->rd, memory_order_acquire);
    if (wr + (uint64_t)frames - rd > RING_FRAMES) {   // device stalled: drop this frame
        atomic_fetch_add(&m->overruns, 1);
        return;
    }
    for (int i = 0; i < frames; i++) {
        uint64_t k = (wr + (uint64_t)i) % RING_FRAMES;
        memcpy(&m->ring[oc * k], &out[oc * i], (size_t)oc * sizeof(float));
    }
    atomic_store_explicit(&m->wr, wr + (uint64_t)frames, memory_order_release);
}

// TOTK_AUDIO_DUMP=<path>: the sink mix before the clamp as raw interleaved float32 stereo, and every 5 s one log line with
// how many frames were rendered less than 1 ms after the one before (a burst refill). File writes on the render thread:
// for diagnosis only.
static void sink_dump(const float *raw, int frames) {
    static FILE *f;
    static int opened;
    static uint64_t last, window_start, total, bursts;
    if (!opened) {
        opened = 1;
        const char *path = cfg_get("TOTK_AUDIO_DUMP");
        if (path && *path) f = fopen(path, "wb");
    }
    if (!f) return;
    fwrite(raw, sizeof(float), (size_t)frames * 2, f);
    uint64_t now = kern_now_ns();
    total++;
    if (last && now - last < 1000000ull) bursts++;
    last = now;
    if (!window_start) window_start = now;
    if (now - window_start >= 5000000000ull) {
        rt_log("audio: dump: %llu frames in %.1f s, %llu rendered under 1 ms after the previous", (unsigned long long)total,
               (now - window_start) / 1e9, (unsigned long long)bursts);
        total = bursts = 0;
        window_start = now;
        fflush(f);
    }
}

// Level meter (TOTK_TRACE=audio): one line per 5 s of output, and the first nonzero frame.
static void level_note(AudioRenderer *r, Mixer *m, const float *out, int frames) {
    if (!(rt_trace & RT_TRACE_AUDIO)) return;
    int sound = 0;
    for (int k = 0; k < m->channels * frames; k++) {
        double x = out[k];
        m->level_sum += x * x;
        if (fabs(x) > m->level_peak) m->level_peak = fabs(x);
        if (x != 0) sound = 1;
    }
    m->level_count += (uint64_t)m->channels * (uint64_t)frames;
    m->level_frames += (uint64_t)frames;
    if (sound && !m->first_sound_logged) {
        m->first_sound_logged = 1;
        rt_log("audio: first nonzero output after %llu frames", (unsigned long long)r->elapsed_frames);
    }
    if (m->level_frames >= (uint64_t)r->param.sample_rate * 5) {
        uint64_t wr = atomic_load(&m->wr), queued = wr - atomic_load(&m->rd);
        rt_log("audio: level rms %.4f peak %.4f over %.1f s; written %llu frames, underruns %llu, overruns %llu, "
               "missing frames %llu, callback frames %llu (nonzero %llu), queued %.1f ms, skipped %llu frames",
               sqrt(m->level_sum / (double)m->level_count), m->level_peak, m->level_frames / (double)r->param.sample_rate,
               (unsigned long long)wr, (unsigned long long)atomic_load(&m->underruns),
               (unsigned long long)atomic_load(&m->overruns), (unsigned long long)atomic_load(&m->missing_frames),
               (unsigned long long)atomic_load(&m->callback_frames), (unsigned long long)atomic_load(&m->callback_nonzero),
               queued * 1000.0 / r->param.sample_rate, (unsigned long long)atomic_load(&m->skipped_frames));
        m->level_sum = m->level_peak = 0;
        m->level_count = m->level_frames = 0;
    }
}

void audio_mixer_open(AudioRenderer *r) {
    Mixer *m = calloc(1, sizeof *m);
    if (!m) rt_fatal("audio mixer allocation");
    m->frame = r->param.sample_count;
    m->nbuf = r->param.mix_buffer_count;
    m->rate = r->param.sample_rate;
    if (m->frame <= 0 || m->frame > MAX_FRAME || m->nbuf <= 0 || m->nbuf > 512) rt_fatal("audio mixer frame / buffer count");
    m->buf = calloc((size_t)m->nbuf * (size_t)m->frame, sizeof(float));
    m->offset = calloc((size_t)r->param.submix_count + 1, sizeof(int));
    m->nsplit = r->param.splitter_count;
    m->ndest = r->param.splitter_destination_count;
    m->split = calloc((size_t)(m->nsplit ? m->nsplit : 1), sizeof *m->split);
    m->dest = calloc((size_t)(m->ndest ? m->ndest : 1), sizeof *m->dest);
    if (!m->buf || !m->offset || !m->split || !m->dest) rt_fatal("audio mixer tables");
    m->effect = calloc((size_t)(r->param.effect_count ? r->param.effect_count : 1), sizeof *m->effect);
    m->effect_order = calloc((size_t)(r->param.effect_count ? r->param.effect_count : 1), sizeof *m->effect_order);
    if (!m->effect || !m->effect_order) rt_fatal("audio effect tables");
    size_t sinks = (size_t)r->param.sink_count;
    m->sink_address = calloc(sinks, sizeof(uint64_t));
    m->sink_size = calloc(sinks, sizeof(uint32_t));
    m->sink_offset = calloc(sinks, sizeof(uint32_t));
    m->sink_old = calloc(sinks, sizeof(uint32_t));
    m->sink_written = calloc(sinks, sizeof(uint32_t));
    if (!m->sink_address || !m->sink_size || !m->sink_offset || !m->sink_old || !m->sink_written)
        rt_fatal("audio sink state allocation");
    const char *pe = cfg_get("TOTK_AUDIO_PREFILL_MS");
    m->prefill = prefill_blocks_for(pe);
    if (m->prefill < 0) {
        rt_log("audio: TOTK_AUDIO_PREFILL_MS=%s is not 0..500 ms: using %d", pe, PREFILL_DEFAULT_MS);
        m->prefill = PREFILL_DEFAULT_MS / 5;
    }
    m->channels = output_channels();
    r->mixer = m;
    atomic_store(&m->playing, __atomic_load_n(&r->state, __ATOMIC_RELAXED) == 0);
    output_open(m, r->param.sample_rate);
}

void audio_mixer_set_running(AudioRenderer *r, int running) {
    Mixer *m = r->mixer;
    if (!m) return;
    if (!running) {
#ifdef _WIN32
        audio_mixer_hazard_clear(AUDIO_HAZARD_NONE);
#endif
        atomic_store_explicit(&m->flush_until, atomic_load_explicit(&m->wr, memory_order_acquire), memory_order_release);
        atomic_fetch_add_explicit(&m->stop_epoch, 1, memory_order_release);
    }
    atomic_store_explicit(&m->playing, running, memory_order_release);
}

void audio_mixer_close(AudioRenderer *r) {
    Mixer *m = r->mixer;
    if (!m) return;
#ifdef _WIN32
    combat_vcm_reset();
    audio_mixer_hazard_clear(AUDIO_HAZARD_NONE);
    g_haz_prev_live_mask = 0;
    g_haz_prev_oneshot_mask = 0;
#endif
    if (m->worker) {   // the render thread is joined: nothing wakes or starts the worker any more
        atomic_store(&m->worker_quit, 1);
        plat_event_set(&m->wake);
        plat_thread_join(m->worker);
    }
    if (m->stream)   // destroying the stream closes the device and waits for the callback to finish
        SDL_DestroyAudioStream(m->stream);
    if (m->audio_init) SDL_QuitSubSystem(SDL_INIT_AUDIO);
    for (int i = 0; i < m->nsplit; i++) free(m->split[i].ids);
    for (int i = 0; i < r->param.effect_count; i++) {
        audio_reverb_free(m->effect[i].reverb);
        audio_effect_free(m->effect[i].dsp);
        free(m->effect[i].delay);
    }
    free(m->sink_address);
    free(m->sink_size);
    free(m->sink_offset);
    free(m->sink_old);
    free(m->sink_written);
    free(m->effect);
    free(m->effect_order);
    free(m->buf);
    free(m->offset);
    free(m->split);
    free(m->dest);
    free(m);
    r->mixer = NULL;
}

/* ---------- routing input: splitters and mixes ---------- */
static void splitters_update(AudioRenderer *r, const uint8_t *p, uint32_t n) {
    Mixer *m = r->mixer;
    if (!n) return;
    uint32_t hdr[3];
    if (n < 0x20) rt_fatal("audio splitter section header");
    memcpy(hdr, p, 12);
    if (hdr[0] != 0x48444e53u) rt_fatal("audio splitter header magic (SNDH)");
    uint32_t ni = hdr[1], nd = hdr[2], at = 0x20;
    for (uint32_t i = 0; i < ni; i++) {
        uint32_t h[4]; if (at + 16 > n) rt_fatal("audio splitter info overruns section");
        memcpy(h, p + at, 16); at += 16;
        if (h[0] != 0x49444e53u || h[1] >= (uint32_t)m->nsplit || h[3] > (uint32_t)m->ndest || at + 4u * h[3] > n) {
            rt_log("audio: splitter info %u at %#x: %08x %08x %08x %08x (section %u bytes, infos %u, destinations %u)", i, at - 16, h[0], h[1], h[2], h[3], n, ni, nd);
            rt_fatal("audio splitter info (SNDI)");
        }
        SplitInfo *s = &m->split[h[1]]; free(s->ids);
        s->ndest = (int32_t)h[3]; s->ids = calloc(h[3] ? h[3] : 1, sizeof(int32_t));
        if (!s->ids) rt_fatal("audio splitter destinations");
        memcpy(s->ids, p + at, 4u * h[3]); at += 4u * h[3] + 12;   /* 12 reserved bytes follow the ids (measured, TOTK REV11) */
        if (at > n) rt_fatal("audio splitter info padding overruns section");
        for (uint32_t k = 0; k < h[3]; k++) if (s->ids[k] < 0 || s->ids[k] >= m->ndest) rt_fatal("audio splitter destination id");
    }
    for (uint32_t i = 0; i < nd; i++) {
        unsigned rev=(r->revision>>24)-'0',stride=rev>=15?0xa8:rev>=12?0x90:0x70;
        uint8_t e[0xa8]={0}; if (at>n||stride>n-at) rt_fatal("audio splitter destination overruns section");
        memcpy(e, p + at, stride); at += stride;
        uint32_t magic, id; int32_t dst; memcpy(&magic, e, 4); memcpy(&id, e + 4, 4); memcpy(&dst, e + 0x68, 4);
        if (magic != 0x44444e53u || id >= (uint32_t)m->ndest) rt_fatal("audio splitter destination (SNDD)");
        SplitDest *d = &m->dest[id]; memcpy(d->vol, e + 8, sizeof d->vol); d->dest = dst;
        d->used=e[rev>=15?0x9c:rev>=12?0x84:0x6c];
        for(unsigned f=0;f<2;f++){
            AudrenBiquadFloat b={0};
            if(rev>=15)memcpy(&b,e+0x6c+f*sizeof b,sizeof b);
            else if(rev>=12){AudrenBiquad q;memcpy(&q,e+0x6c+f*sizeof q,sizeof q);b.enable=q.enable;for(unsigned c=0;c<3;c++)b.numerator[c]=q.numerator[c]/16384.0f;for(unsigned c=0;c<2;c++)b.denominator[c]=q.denominator[c]/16384.0f;}
            if(b.enable){for(unsigned c=0;c<3;c++)if(!isfinite(b.numerator[c]))rt_fatal("audio splitter nonfinite numerator");for(unsigned c=0;c<2;c++)if(!isfinite(b.denominator[c]))rt_fatal("audio splitter nonfinite denominator");}
            if(!b.enable||!d->biquads[f].enable||!d->used)memset(d->state[f],0,sizeof d->state[f]);
            d->biquads[f]=b;
        }
    }
    if (at <= n && n - at < 16) at = n;   /* the section is padded to 16 bytes; the padding is not cleared by the game (measured) */
    if (at != n) { rt_log("audio: splitter section %u bytes, parsed %u (infos %u, destinations %u)", n, at, ni, nd); rt_fatal("audio splitter section size"); }
}
void audio_mixer_update_routing(AudioRenderer *r, const uint8_t *splitters, uint32_t splitter_bytes, const uint8_t *mixes, uint32_t mix_bytes, int mix_count) {
    splitters_update(r, splitters, splitter_bytes);
    if (mix_bytes == (uint32_t)mix_count * sizeof(AudrenMixIn)) { memcpy(r->mixes, mixes, mix_bytes); return; }
    /* MixInParameterDirtyOnly: 0x20-byte header {u32 magic 0xCAFEBABE, u32 count, pad} followed by the dirty mixes */
    if (mix_bytes >= 0x20 && (mix_bytes - 0x20) % sizeof(AudrenMixIn) == 0) {
        uint32_t magic, n; memcpy(&magic, mixes, 4); memcpy(&n, mixes + 4, 4);
        if (magic != 0xcafebabeu || n * sizeof(AudrenMixIn) != mix_bytes - 0x20) rt_fatal("audio dirty mix header");
        for (uint32_t i = 0; i < n; i++) {
            AudrenMixIn m; memcpy(&m, mixes + 0x20 + i * sizeof m, sizeof m);
            if (m.mix_id < 0 || m.mix_id >= mix_count) rt_fatal("audio mix id");
            r->mixes[m.mix_id] = m;
        }
        return;
    }
    rt_log("audio: mix section %u bytes for %d mixes", mix_bytes, mix_count);
    rt_fatal("audio mix section size");
}

/* Effect parameters arrive once per IPC update, while the DSP may process multiple frames. */
void audio_mixer_update_effects(AudioRenderer *r) {
    Mixer *m = r->mixer;
    for (int i=0;i<r->param.effect_count;i++) {
        const AudrenEffectIn *e=&r->effects[i]; EffectState *s=&m->effect[i];
        unsigned revision=audio_revision(r);
        int reset=e->is_new || s->type!=e->type;
        if(reset){audio_effect_free(s->dsp);s->dsp=NULL;memset(s->biquad_z,0,sizeof s->biquad_z);}
        if(e->type==3 || e->type==4 || e->type==9) {
            unsigned status,channels;int dimensions_changed=0;
            if(e->type==3){AudrenDelayParam p,old;memcpy(&p,e->specific,sizeof p);memcpy(&old,s->wire,sizeof old);status=p.status;channels=p.channels;dimensions_changed=p.channels!=old.channels || p.sample_rate!=old.sample_rate || p.delay_max!=old.delay_max;}
            else if(e->type==4){AudrenReverbParam p,old;memcpy(&p,e->specific,sizeof p);memcpy(&old,s->wire,sizeof old);status=p.status;channels=p.channels;dimensions_changed=p.channels!=old.channels || p.sample_rate!=old.sample_rate;}
            else {AudrenCompressorParam p,old;memcpy(&p,e->specific,sizeof p);memcpy(&old,s->wire,sizeof old);status=p.status;channels=p.channels;dimensions_changed=p.channels!=old.channels;}
            if(status==0 || dimensions_changed){audio_effect_free(s->dsp);s->dsp=NULL;}
            if(e->enabled && channels){if(!s->dsp)s->dsp=audio_effect_create(e->type,e->specific,revision);else audio_effect_update(s->dsp,e->specific);}
        } else if(s->dsp){audio_effect_free(s->dsp);s->dsp=NULL;}
        if(e->type==6){
            unsigned status;
            if(revision>=15){AudrenBiquadEffectV2 p;memcpy(&p,e->specific,sizeof p);s->biquad_channels=p.channels;status=p.status;memcpy(s->numerator,p.numerator,sizeof p.numerator);memcpy(s->denominator,p.denominator,sizeof p.denominator);}
            else {AudrenBiquadEffectV1 p;memcpy(&p,e->specific,sizeof p);s->biquad_channels=p.channels;status=p.status;for(int k=0;k<3;k++)s->numerator[k]=p.numerator[k]/16384.f;for(int k=0;k<2;k++)s->denominator[k]=p.denominator[k]/16384.f;}
            if(status==0 || (status==1 && revision<6))memset(s->biquad_z,0,sizeof s->biquad_z);
            if(e->enabled && (s->biquad_channels<1 || s->biquad_channels>6))rt_fatal("biquad effect channel count");
        }
        s->type=e->type;memcpy(s->wire,e->specific,sizeof s->wire);
        if(e->type!=5 || e->is_new) { audio_reverb_free(s->reverb); s->reverb=NULL; s->pending=1; }
        if(e->type==7) {
            AudrenLimiterParam p; memcpy(&p,e->specific,sizeof p);
            if(e->is_new || !s->delay || p.status==0 || p.channels!=s->channels || p.delay_max!=s->delay_max) {
                free(s->delay);s->delay=NULL;s->delay_max=p.delay_max;s->channels=p.channels;
                memset(s->detector,0,sizeof s->detector);memset(s->position,0,sizeof s->position);
                for(int c=0;c<6;c++)s->compression[c]=s->minimum[c]=1;
                memset(s->peak,0,sizeof s->peak);
                if(e->enabled) {
                    if(p.channels<1 || p.channels>6 || p.delay_max<1 || p.delay_max>192000)rt_fatal("limiter delay dimensions");
                    s->delay=calloc((size_t)p.channels*p.delay_max,sizeof(float));if(!s->delay)rt_fatal("limiter delay allocation");
                }
            }
            if(p.statistics_reset) { memset(s->peak,0,sizeof s->peak); for(int c=0;c<6;c++)s->minimum[c]=1; }
        } else if(s->delay) { free(s->delay);s->delay=NULL; }
        if(e->type!=5) continue;
        Reverb3dParam p; memcpy(&p,e->specific,sizeof p);
        if(s->reverb && p.sample_rate!=s->param.sample_rate) { audio_reverb_free(s->reverb); s->reverb=NULL; }
        if(memcmp(&p,&s->param,72) || p.status<2) s->pending=1;
        s->param=p;
    }
}

/* ---------- voice decoding along the voice clock's sample path ---------- */
typedef struct { ServerVoice *v; unsigned index; uint64_t offset; int32_t loops; uint8_t valid[4]; int ended; int16_t h1, h2; int32_t abuf; uint64_t aat; } Walk;
static int fmt_bytes(int f) { return f == FMT_PCM8 ? 1 : f == FMT_PCM16 ? 2 : f==FMT_PCM24?3:f == FMT_PCM32 || f == FMT_PCMF32 ? 4 : 0; }
/* DSP-ADPCM: 8-byte frames of a predictor/scale byte and 14 4-bit samples; the history runs across samples. */
static int16_t adpcm_next(Walk *w, const AudrenWaveBuffer *b, const int16_t *coef, uint64_t i) {
    const uint8_t *d = (const uint8_t *)(uintptr_t)b->address;
    uint64_t frame = i / 14, nib = i % 14;
    if ((frame + 1) * 8 > b->size) return 0;
    uint8_t ps = d[frame * 8]; int scale = 1 << (ps & 15), pred = (ps >> 4) & 7;
    int n = (d[frame * 8 + 1 + nib / 2] >> ((nib & 1) ? 0 : 4)) & 15; if (n >= 8) n -= 16;
    int64_t s = (int64_t)n * scale * 2048 + 1024 + (int64_t)coef[pred * 2] * w->h1 + (int64_t)coef[pred * 2 + 1] * w->h2;
    s >>= 11; if (s > 32767) s = 32767; if (s < -32768) s = -32768;
    w->h2 = w->h1; w->h1 = (int16_t)s; return (int16_t)s;
}
static float sample_at(Walk *w, int ch) {
    if (w->ended || !w->valid[w->index]) return 0;
    ServerVoice *v = w->v; const AudrenWaveBuffer *b = &v->buffers[w->index];
    uint64_t i = (uint64_t)b->start + w->offset; int f = v->in.sample_format, cc = (int)v->in.channel_count;
    if (f == FMT_ADPCM) {
        if (cc != 1 || !v->in.extra_address || v->in.extra_size < 32) return 0;
        const int16_t *coef = (const int16_t *)(uintptr_t)v->in.extra_address;
        if (w->abuf != (int32_t)w->index || w->aat > i + 1) {   /* (re)start this buffer: from its context, else from the frame boundary with carried history */
            w->abuf = (int32_t)w->index;
            if (b->context_address && b->context_size >= 6) { const int16_t *c = (const int16_t *)(uintptr_t)b->context_address; w->h1 = c[1]; w->h2 = c[2]; w->aat = (uint64_t)b->start; }
            else w->aat = (uint64_t)b->start - (uint64_t)b->start % 14;
            if (i < w->aat) w->aat = i;
        }
        while (w->aat <= i) adpcm_next(w, b, coef, w->aat++);
        return w->h1 / 32768.0f;
    }
    int bytes = fmt_bytes(f); if (!bytes || ch >= cc) return 0;
    uint64_t at = (i * (uint64_t)cc + (uint64_t)ch) * (uint64_t)bytes;
    if (at + (uint64_t)bytes > b->size) return 0;
    const uint8_t *p = (const uint8_t *)(uintptr_t)b->address + at;
    switch (f) {
    case FMT_PCM8: return (int8_t)p[0] / 128.0f;
    case FMT_PCM16: { int16_t s; memcpy(&s, p, 2); return s / 32768.0f; }
    case FMT_PCM24: {uint32_t word=(uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16;return ((int32_t)(word<<8)>>8)/8388608.f;}
    case FMT_PCM32: { int32_t s; memcpy(&s, p, 4); return (float)(s / 2147483648.0); }
    default: { float s; memcpy(&s, p, 4); return s; }
    }
}
static void walk_skip_empty(Walk *w) {   /* the same as skip_empty in audio_renderer.c: no samples, played on arrival */
    while (!w->ended && w->valid[w->index] && audio_buffer_empty(&w->v->buffers[w->index])) {
        const AudrenWaveBuffer *b = &w->v->buffers[w->index];
        if (b->loop && b->loop_count < 0) break;
        w->valid[w->index] = 0; w->offset = 0; w->loops = 0; w->index = (w->index + 1) & 3;
        if (b->end_of_stream) w->ended = 1;
    }
}
static void walk_step(Walk *w) {   /* the same transitions as advance_voice in audio_renderer.c */
    if (w->ended || !w->valid[w->index]) { w->ended = 1; return; }
    const AudrenWaveBuffer *b = &w->v->buffers[w->index];
    uint64_t length = (uint64_t)(b->end - b->start);
    if (++w->offset < length) return;
    if (b->loop && (b->loop_count < 0 || w->loops < b->loop_count)) { w->loops++; w->offset = b->loop_start > b->start && b->loop_start < b->end ? (uint64_t)(b->loop_start - b->start) : 0; return; }
    w->valid[w->index] = 0; w->offset = 0; w->loops = 0; w->index = (w->index + 1) & 3;
    if (b->end_of_stream) w->ended = 1;
    walk_skip_empty(w);
}
/* Decodes `frames` output samples per channel into out[c][k]; the renderer advances the voice afterwards by the same amount. */
static double voice_step(const AudioRenderer *r, const ServerVoice *v) {
    return v->in.sample_rate * (v->in.pitch > 0 ? v->in.pitch : 1.0) / r->param.sample_rate;
}
/* Source samples the voice consumes over `frames` output samples, counted with the exact accumulation voice_render steps by
   (float rounding makes `fraction + seconds * rate * pitch` differ from it by one sample on some frames, a seam click);
   leaves the fractional position in v->fraction. */
uint64_t audio_voice_consumed(const AudioRenderer *r, ServerVoice *v, int frames) {
    const double step = voice_step(r, v);
    double frac = v->fraction;
    uint64_t consumed = 0;
    for (int k = 0; k < frames; k++) {
        frac += step;
        while (frac >= 1.0) { frac -= 1.0; consumed++; }
    }
    v->fraction = frac;
    return consumed;
}
static void voice_render(AudioRenderer *r, ServerVoice *v, float out[6][MAX_FRAME], int frames) {
    const double step = voice_step(r, v);
    Walk w = {v, v->index, v->offset, v->loops_done, {0}, 0, v->adpcm.history[0], v->adpcm.history[1], v->adpcm.buffer, v->adpcm.at};
    memcpy(w.valid, v->valid, sizeof w.valid);
    walk_skip_empty(&w);
    int cc = (int)v->in.channel_count; double frac = v->fraction;
    for (int k = 0; k < frames; k++) {
        Walk next = w; walk_step(&next);
        for (int c = 0; c < cc; c++) { float s0 = sample_at(&w, c), s1 = sample_at(&next, c); out[c][k] = (float)(s0 + (s1 - s0) * frac); }
        frac += step;
        while (frac >= 1.0) { frac -= 1.0; walk_step(&w); }
    }
    v->adpcm.history[0] = w.h1; v->adpcm.history[1] = w.h2; v->adpcm.buffer = w.abuf; v->adpcm.at = w.aat;
}

/* ---------- mixing ---------- */
static float *mixbuf(Mixer *m, int i) { return m->buf + (size_t)i * (size_t)m->frame; }
static void accumulate(Mixer *m, int buffer, const float *src, float vol, int frames) {
    if (vol == 0 || buffer < 0 || buffer >= m->nbuf) return;
    float *d = mixbuf(m, buffer); for (int k = 0; k < frames; k++) d[k] += src[k] * vol;
}
static int mix_valid(AudioRenderer *r, int32_t id) { return id >= 0 && id <= r->param.submix_count && r->mixes[id].in_use; }
// Traverse both dest_mix_id and active splitter destinations so a receiving submix is never processed before its
// source (MacNativeGames 7b4c90ba, MIT).
static int mix_depth(AudioRenderer *r, int id, int depth[256], uint8_t visiting[256]) {
    if (id <= 0 || id >= 256) return 0;
    if (depth[id] >= 0) return depth[id];
    if (visiting[id]) return 0;
    visiting[id] = 1;
    Mixer *m = r->mixer;
    const AudrenMixIn *x = &r->mixes[id];
    int d = 1;
    if (x->dest_splitter_id != SPLITTER_UNUSED && x->dest_splitter_id < (uint32_t)m->nsplit) {
        const SplitInfo *s = &m->split[x->dest_splitter_id];
        for (int k = 0; k < s->ndest; k++) {
            int32_t did = s->ids[k];
            if (did < 0 || did >= m->ndest) continue;
            const SplitDest *dest = &m->dest[did];
            if (!dest->used || !mix_valid(r, dest->dest)) continue;
            int next = 1 + mix_depth(r, dest->dest, depth, visiting);
            if (next > d) d = next;
        }
    } else if (mix_valid(r, x->dest_mix_id)) {
        d = 1 + mix_depth(r, x->dest_mix_id, depth, visiting);
    }
    visiting[id] = 0;
    return depth[id] = d;
}

/* Guest custom effects exchange int32 samples in two rings. Each ring has CPU and DSP
   0x40-byte headers followed by samples; only the DSP header's owned cursor is advanced. */
static void mix_aux(AudioRenderer *r, int mix, const AudrenEffectIn *e) {
    Mixer *m=r->mixer; AudrenAuxParam p; memcpy(&p,e->specific,sizeof p);
    if(!p.send_info || !p.return_info || !p.capacity || !p.channels) return;
    if(p.channels>24 || p.capacity>16*1024*1024)rt_fatal("auxiliary effect dimensions");
    uint8_t *send=ipc_guest(p.send_info,128+(uint64_t)p.capacity*4), *ret=ipc_guest(p.return_info,128+(uint64_t)p.capacity*4);
    uint32_t *sh=(uint32_t *)(send+64),*rh=(uint32_t *)(ret+64); int32_t *sd=(int32_t *)(send+128),*rd=(int32_t *)(ret+128);
    uint32_t wr=sh[1],read=rh[0],total=p.channels*(uint32_t)m->frame;
    if(e->enabled) report_once(m,6,"auxiliary effect in use, channels",(int)p.channels);
    for(unsigned c=0;c<p.channels;c++) {
        if(p.input[c]>=r->mixes[mix].buffer_count || p.output[c]>=r->mixes[mix].buffer_count)rt_fatal("auxiliary effect mix buffer");
        float *input=mixbuf(m,m->offset[mix]+p.input[c]),*output=mixbuf(m,m->offset[mix]+p.output[c]);
        if(!e->enabled) { if(input!=output)memmove(output,input,m->frame*sizeof(float)); continue; }
        uint64_t w=(uint64_t)wr+c*m->frame,at=(uint64_t)read+c*m->frame;
        for(int k=0;k<m->frame;k++) {
            double scaled=trunc((double)input[k]*32768); int32_t value=scaled>INT32_MAX?INT32_MAX:scaled<INT32_MIN?INT32_MIN:!isfinite(scaled)?0:(int32_t)scaled;
            input[k]=value/32768.f;
            if(w<=p.capacity)sd[(w+(unsigned)k)%p.capacity]=value;
        }
        for(int k=0;k<m->frame;k++)output[k]=at<=p.capacity?rd[(at+(unsigned)k)%p.capacity]/32768.f:0;
        if(c==p.channels-1) { if(w<=p.capacity)sh[1]=(wr+total)%p.capacity; if(at<=p.capacity)rh[0]=(read+total)%p.capacity; }
    }
    if(!e->enabled) { sh[0]=sh[1]=sh[3]=0; rh[0]=rh[1]=rh[3]=0; }
}

void audio_mixer_effect_result(AudioRenderer *r, int id, void *output, unsigned size) {
    Mixer *m=r->mixer;
    if(size>=48 && r->effects[id].type==7) { memcpy(output,m->effect[id].peak,24);memcpy((uint8_t *)output+24,m->effect[id].minimum,24); }
    if(r->effects[id].type==9)audio_effect_statistics(m->effect[id].dsp,output,size);
}
static void mix_limiter(AudioRenderer *r, int mix, int id) {
    Mixer *m=r->mixer; EffectState *s=&m->effect[id]; const AudrenEffectIn *e=&r->effects[id];
    AudrenLimiterParam p;memcpy(&p,e->specific,sizeof p);
    if(p.channels<1 || p.channels>6) { if(e->enabled)rt_fatal("limiter channel count");return; }
    if(e->enabled && (!s->delay || p.delay_min<1 || p.delay_min>p.delay_max || p.attack<0 || p.attack>1 || p.release<0 || p.release>1))rt_fatal("limiter parameters");
    for(int c=0;c<p.channels;c++) {
        if(p.input[c]>=r->mixes[mix].buffer_count || p.output[c]>=r->mixes[mix].buffer_count)rt_fatal("limiter mix buffer");
        float *input=mixbuf(m,m->offset[mix]+p.input[c]),*output=mixbuf(m,m->offset[mix]+p.output[c]);
        if(!e->enabled) { if(input!=output)memmove(output,input,m->frame*sizeof(float));continue; }
        for(int k=0;k<m->frame;k++) {
            float x=(input[k]*(32768.f/32767.f))*p.input_gain,level=fabsf(x);
            float coeff=level>s->detector[c]?p.attack:p.release;s->detector[c]+=coeff*(level-s->detector[c]);
            float attenuation=s->detector[c]>p.threshold?p.threshold/s->detector[c]:1;
            coeff=s->compression[c]>attenuation?p.attack:p.release;s->compression[c]+=coeff*(attenuation-s->compression[c]);
            int slot=c*p.delay_max+s->position[c];output[k]=s->delay[slot]*s->compression[c]*p.output_gain*(32767.f/32768.f);
            s->delay[slot]=x;s->position[c]=(s->position[c]+1)%p.delay_min;
            if(p.statistics_enabled) { s->peak[c]=fmaxf(s->peak[c],level);s->minimum[c]=fminf(s->minimum[c],s->compression[c]); }
        }
    }
}

static int32_t effect_integer(float value) {
    double x=trunc((double)value*32768);return !isfinite(x)?0:x>INT32_MAX?INT32_MAX:x<INT32_MIN?INT32_MIN:(int32_t)x;
}
static void prepare_ring_write(uint8_t *base,uint32_t size,uint32_t at,uint64_t bytes) {
    if(bytes>=size){dm_guest_write_prepare(base,size);return;}
    uint32_t first=(uint32_t)bytes;if(first>size-at)first=size-at;
    dm_guest_write_prepare(base+at,first);if(bytes>first)dm_guest_write_prepare(base,(size_t)bytes-first);
}
/* SDK SampleCounter::Add advances the producer counter itself, not the
   producer-consumer difference or the ring cursor. Saturate on diff overflow. */
static void effect_counter_add(uint32_t cpu,uint32_t *dsp,uint32_t count) {
    uint32_t previous=*dsp-cpu,next=*dsp+count;
    *dsp=next-cpu<previous?cpu-1:next;
}
static void mix_capture(AudioRenderer *r,int mix,const AudrenEffectIn *e) {
    Mixer *m=r->mixer;AudrenAuxParam p;memcpy(&p,e->specific,sizeof p);
    if(!p.send_info || !p.capacity || !p.channels)return;
    if(p.channels>24 || p.capacity>16*1024*1024)rt_fatal("capture effect dimensions");
    uint8_t *base=ipc_guest(p.send_info,128+(uint64_t)p.capacity*4);uint32_t *cpu=(uint32_t *)base,*dsp=(uint32_t *)(base+64);int32_t *data=(int32_t *)(base+128);
    dm_guest_write_prepare(base+64,64);
    if(!e->enabled){dsp[0]=dsp[1]=dsp[3]=0;return;}
    uint32_t wr=dsp[1],total=p.channels*(uint32_t)m->frame;
    for(unsigned c=0;c<p.channels;c++){
        if(p.input[c]>=r->mixes[mix].buffer_count)rt_fatal("capture effect input buffer");
        float *in=mixbuf(m,m->offset[mix]+p.input[c]);uint64_t at=(uint64_t)wr+c*m->frame;
        if(at<=p.capacity)prepare_ring_write((uint8_t *)data,p.capacity*4,(uint32_t)(at%p.capacity)*4,(uint64_t)m->frame*4);
        for(int k=0;k<m->frame;k++){int32_t value=effect_integer(in[k]);in[k]=value/32768.f;if(at<=p.capacity)data[(at+(unsigned)k)%p.capacity]=value;}
    }
    if((uint64_t)wr+(p.channels-1)*(uint32_t)m->frame<=p.capacity){
        uint32_t diff=dsp[3]-cpu[3];
        if(diff>=p.capacity)effect_counter_add(cpu[2],&dsp[2],total);
        dsp[1]=(wr+total)%p.capacity;effect_counter_add(cpu[3],&dsp[3],total);
    }
}
static void mix_simple_effect(AudioRenderer *r,int mix,int id) {
    Mixer *m=r->mixer;const AudrenEffectIn *e=&r->effects[id];EffectState *s=&m->effect[id];
    if(e->type==1){
        AudrenBufferMixParam p;memcpy(&p,e->specific,sizeof p);if(!e->enabled)return;
        if(p.count>24)rt_fatal("buffer-mix effect count");
        for(unsigned c=0;c<p.count;c++){
            if(p.input[c]>=r->mixes[mix].buffer_count || p.output[c]>=r->mixes[mix].buffer_count)rt_fatal("buffer-mix effect index");
            float *in=mixbuf(m,m->offset[mix]+p.input[c]),*out=mixbuf(m,m->offset[mix]+p.output[c]);
            for(int k=0;k<m->frame;k++)out[k]+=ceilf(in[k]*32768*p.volume[c])/32768;
        }return;
    }
    unsigned channels;if(e->type==6)channels=s->biquad_channels;else {uint16_t n;memcpy(&n,e->specific+14,2);channels=n;}
    if(channels<1 || channels>6){if(e->enabled)rt_fatal("audio DSP effect channels");return;}
    float *in[6]={0},*out[6]={0};unsigned revision=audio_revision(r);
    for(unsigned c=0;c<channels;c++){
        unsigned idx=c;
        if(channels==6 && ((e->type==3 && revision<11)||(e->type==4 && revision>=11))){static const unsigned map[6]={0,1,4,5,2,3};idx=map[c];}
        if(e->specific[idx]>=r->mixes[mix].buffer_count || e->specific[6+idx]>=r->mixes[mix].buffer_count)rt_fatal("audio DSP effect buffer index");
        in[c]=mixbuf(m,m->offset[mix]+e->specific[idx]);out[c]=mixbuf(m,m->offset[mix]+e->specific[6+idx]);
    }
    if(!e->enabled){for(unsigned c=0;c<channels;c++)if(in[c]!=out[c])memmove(out[c],in[c],(size_t)m->frame*sizeof(float));return;}
    if(e->type==6){
        for(unsigned c=0;c<channels;c++)for(int k=0;k<m->frame;k++){
            float x=in[c][k],y=s->numerator[0]*x+s->biquad_z[c][0];
            s->biquad_z[c][0]=s->numerator[1]*x+s->denominator[0]*y+s->biquad_z[c][1];s->biquad_z[c][1]=s->numerator[2]*x+s->denominator[1]*y;out[c][k]=y;
        }
    } else {if(!s->dsp)rt_fatal("audio DSP effect state missing");audio_effect_process(s->dsp,in,out,m->frame);}
}
static void mix_effects(AudioRenderer *r, int mix) {
    Mixer *m=r->mixer; int count=0;
    for(int i=0;i<r->param.effect_count;i++) if(r->effects[i].type && r->effects[i].mix_id==mix) {
        int j=count++; while(j>0 && r->effects[m->effect_order[j-1]].order>r->effects[i].order) { m->effect_order[j]=m->effect_order[j-1]; j--; } m->effect_order[j]=i;
    }
    for(int n=0;n<count;n++) {
        int id=m->effect_order[n]; const AudrenEffectIn *e=&r->effects[id]; EffectState *s=&m->effect[id];
        if(e->type==1 || e->type==3 || e->type==4 || e->type==6 || e->type==9){mix_simple_effect(r,mix,id);continue;}
        if(e->type==2) { mix_aux(r,mix,e); continue; }
        if(e->type==8) { mix_capture(r,mix,e);continue; }
        if(e->type==7) { mix_limiter(r,mix,id); continue; }
        if(e->type!=5) {
            if(e->enabled && e->type<32 && !(m->effect_reported&(1u<<e->type))) { m->effect_reported|=1u<<e->type; rt_log("audio: effect type %u not implemented",e->type); }
            continue;
        }
        Reverb3dParam *p=&s->param; float *input[6]={0},*output[6]={0};
        if(p->channels!=1 && p->channels!=2 && p->channels!=4 && p->channels!=6) { if(e->enabled)rt_fatal("audio reverb channel count"); continue; }
        for(int c=0;c<p->channels;c++) {
            int idx=c; /* REV11+ channel resources use L,R,C,LFE,BL,BR; the reference DSP uses legacy order. */
            if(p->channels==6 && (r->revision>>24)>='0'+11) { static const int map[6]={0,1,4,5,2,3}; idx=map[c]; }
            if(p->input[idx]>=r->mixes[mix].buffer_count || p->output[idx]>=r->mixes[mix].buffer_count)rt_fatal("audio reverb buffer index");
            input[c]=mixbuf(m,m->offset[mix]+p->input[idx]); output[c]=mixbuf(m,m->offset[mix]+p->output[idx]);
        }
        if(!e->enabled) { for(int c=0;c<p->channels;c++)if(input[c]!=output[c])memmove(output[c],input[c],m->frame*sizeof(float)); continue; }
        if(!s->reverb)s->reverb=audio_reverb_create(p); else if(s->pending)audio_reverb_update(s->reverb,p);
        s->pending=0; audio_reverb_process(s->reverb,input,output,m->frame);
    }
}

static const float *splitter_filter(SplitDest *d,const float *input,float *output,int frames){
    if(!d->biquads[0].enable&&!d->biquads[1].enable)return input;
    memcpy(output,input,(size_t)frames*sizeof *output);
    for(unsigned f=0;f<2;f++)if(d->biquads[f].enable){
        const AudrenBiquadFloat *b=&d->biquads[f];float *z=d->state[f];
        for(int k=0;k<frames;k++){
            float x=output[k],y=b->numerator[0]*x+z[0];
            z[0]=b->numerator[1]*x+b->denominator[0]*y+z[1];
            z[1]=b->numerator[2]*x+b->denominator[1]*y;output[k]=y;
        }
    }
    return output;
}
typedef struct {
    uint64_t address;uint32_t size,channels,samples,last_read;
    uint8_t format,reserved[3],input[6],padding[2];
} CircularSinkParam;
_Static_assert(__builtin_offsetof(CircularSinkParam,input)==28,"circular sink wire layout");
static void mix_circular_sink(AudioRenderer *r,int id) {
    Mixer *m=r->mixer;CircularSinkParam p;memcpy(&p,r->sinks[id].name,sizeof p);
    if(!p.address || !p.size)return;
    if(p.channels<1 || p.channels>6 || p.format!=FMT_PCM16 || p.size>256*1024*1024 || p.size%2)rt_fatal("circular audio sink parameters");
    if(m->sink_address[id]!=p.address || m->sink_size[id]!=p.size){m->sink_address[id]=p.address;m->sink_size[id]=p.size;m->sink_offset[id]=m->sink_old[id]=m->sink_written[id]=0;}
    uint8_t *data=ipc_guest(p.address,p.size);uint32_t at=m->sink_offset[id];
    prepare_ring_write(data,p.size,at,(uint64_t)p.channels*m->frame*2);
    float gain=r->mixes[0].in_use?r->mixes[0].volume:1;
    for(unsigned c=0;c<p.channels;c++){
        if(p.input[c]>=m->nbuf)rt_fatal("circular audio sink input index");
        float *in=mixbuf(m,p.input[c]);
        for(int k=0;k<m->frame;k++){
            float scaled=in[k]*gain*32768;int16_t value=!isfinite(scaled)?0:scaled>=32767?32767:scaled<=-32768?-32768:(int16_t)scaled;
            memcpy(data+at,&value,2);at=(at+2)%p.size;
        }
    }
    m->sink_written[id]=m->sink_old[id];m->sink_old[id]=m->sink_offset[id];m->sink_offset[id]=at;
}
uint32_t audio_mixer_sink_written(AudioRenderer *r,int id) {Mixer *m=r->mixer;return m?m->sink_written[id]:0;}

#ifdef _WIN32
static float voice_near_gain(AudioRenderer *r, const Mixer *m, const ServerVoice *v, int cc) {
    float max_mix = 0.0f;
    if (v->in.splitter_id != SPLITTER_UNUSED && v->in.splitter_id < (uint32_t)m->nsplit) {
        const SplitInfo *s = &m->split[v->in.splitter_id];
        for (int c = 0; c < cc; c++) {
            for (int k = c; k < s->ndest; k += cc) {
                const SplitDest *d = &m->dest[s->ids[k]];
                if (!d->used || !mix_valid(r, d->dest)) continue;
                for (int b = 0; b < r->mixes[d->dest].buffer_count && b < 24; b++) {
                    float g = fabsf(d->vol[b]);
                    if (g > max_mix) max_mix = g;
                }
            }
        }
    } else if (mix_valid(r, v->in.mix_id)) {
        for (int c = 0; c < cc; c++) {
            int32_t id = v->in.channel_ids[c];
            if (id < 0 || id >= r->param.voice_count * 6) continue;
            const AudrenChannelIn *ch = &r->channels[id];
            for (int b = 0; b < r->mixes[v->in.mix_id].buffer_count && b < 24; b++) {
                float g = fabsf(ch->mix[b]);
                if (g > max_mix) max_mix = g;
            }
        }
    }
    return fabsf(v->in.volume) * max_mix;
}

static void accum_pan_gains(const float *vols, int nb, float *max_l, float *max_r, float *max_any) {
    for (int b = 0; b < nb && b < 24; b++) {
        float g = fabsf(vols[b]);
        if (g <= 0.0f) continue;
        if (b == 0 || b == 4) { if (g > *max_l) *max_l = g; }
        else if (b == 1 || b == 5) { if (g > *max_r) *max_r = g; }
        else if (b == 2) {
            float gc = 0.7071f * g;
            if (gc > *max_l) *max_l = gc;
            if (gc > *max_r) *max_r = gc;
        }
        if (g > *max_any) *max_any = g;
    }
}

static void voice_pan_gains(AudioRenderer *r, const Mixer *m, const ServerVoice *v, int cc,
                            float *out_l, float *out_r) {
    float max_l = 0.0f, max_r = 0.0f, max_any = 0.0f;
    if (v->in.splitter_id != SPLITTER_UNUSED && v->in.splitter_id < (uint32_t)m->nsplit) {
        const SplitInfo *s = &m->split[v->in.splitter_id];
        for (int c = 0; c < cc; c++) {
            for (int k = c; k < s->ndest; k += cc) {
                const SplitDest *d = &m->dest[s->ids[k]];
                if (!d->used || !mix_valid(r, d->dest)) continue;
                accum_pan_gains(d->vol, r->mixes[d->dest].buffer_count, &max_l, &max_r, &max_any);
            }
        }
    } else if (mix_valid(r, v->in.mix_id)) {
        for (int c = 0; c < cc; c++) {
            int32_t id = v->in.channel_ids[c];
            if (id < 0 || id >= r->param.voice_count * 6) continue;
            accum_pan_gains(r->channels[id].mix, r->mixes[v->in.mix_id].buffer_count, &max_l, &max_r, &max_any);
        }
    }
    if (max_l == 0.0f && max_r == 0.0f && max_any > 0.0f) {
        max_l = max_r = max_any;
    }
    float vol = fabsf(v->in.volume);
    *out_l = vol * max_l;
    *out_r = vol * max_r;
}

static int rh_effective_audio_route(int cls) {
    if (!input_haptics_extended() || !input_haptics_speaker_on()) return RENHDRUM_ROUTE_MAIN;
    int routing = input_speaker_routing();
    if (routing == INPUT_SPEAKER_GAME) return RENHDRUM_ROUTE_MAIN;
    int mask = rh_game_audio_route(cls);
    if (!(mask & RENHDRUM_ROUTE_PAD)) return RENHDRUM_ROUTE_MAIN;
    if (routing == INPUT_SPEAKER_CONTROLLER) return RENHDRUM_ROUTE_PAD;
    return RENHDRUM_ROUTE_MAIN | RENHDRUM_ROUTE_PAD;
}

static int name_has_ci(const char *haystack, const char *needle) {
    size_t nlen = strlen(needle);
    for (; *haystack; haystack++) {
        size_t i = 0;
        while (i < nlen && haystack[i] &&
               tolower((unsigned char)haystack[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int voice_rh(AudioRenderer *r, const Mixer *m, ServerVoice *v, int cc, uint64_t now_ns) {
    uint64_t addr = v->buffers[v->index].address, extra = v->in.extra_address;
    if (v->rh_seen && v->rh_address == addr && v->rh_extra == extra && v->played > 0) return v->rh;
    uint32_t crc = 0;
    int raw_rh = audio_cat_lookup_rh(extra, v->in.extra_size, addr, &crc);
    char name[256] = "";
    if (crc != 0 && rh_sound_name_of(crc, name, sizeof name) <= 0) name[0] = '\0';
    uint8_t dev = RH_DEV_NONE;
    if (name[0]) {
        if (strncmp(name, "SpObj_FlameThrower_", 19) == 0)
            dev = RH_DEV_FLAME;
        else if (strncmp(name, "SpObj_Cannon_ChargeFirst", 24) == 0)
            dev = RH_DEV_CHARGE;
        else if (strncmp(name, "SpObj_Cannon_Launch", 19) == 0)
            atomic_store_explicit(&g_rh_cannon_launch_ns, now_ns, memory_order_release);
        else if (strncmp(name, "Event_Ganon_VoiceBloodyMoon", 27) == 0 ||
                 strncmp(name, "Event_DmT_SY_BloodyMoon", 23) == 0 ||
                 strncmp(name, "BGM_BloodyMoon", 14) == 0) {
            dev = RH_DEV_BLOOD_MOON;
            atomic_store_explicit(&g_blood_moon_ns, now_ns, memory_order_release);
        }
        /* Contextual Lightbar hazard & low-HP warning audio telemetry (real RomFS BARS & player cues). */
        if (!strncmp(name, "Sys_HeartAlert_", 15) ||
            name_has_ci(name, "LifeWarning") || name_has_ci(name, "Life_Warning") ||
            name_has_ci(name, "Heart_Pinch") || name_has_ci(name, "Sys_Pinch") ||
            !strncmp(name, "Sys_Life_Pinch", 14) || !strncmp(name, "Sys_Life_Low", 12)) {
            atomic_store_explicit(&g_low_hp_pulse_ns, now_ns, memory_order_release);
        }
    }
    float near = voice_near_gain(r, m, v, cc);
    uint8_t haz = AUDIO_HAZARD_NONE;
    if (name[0] && !name_has_ci(name, "Enemy") && !name_has_ci(name, "Boss")) {
        if (!strncmp(name, "Sys_HeartMax_Down", 17) ||
            name_has_ci(name, "Miasma_Damage") || name_has_ci(name, "Damage_Miasma") ||
            name_has_ci(name, "Hit_Player_Miasma") || name_has_ci(name, "MiasmaDamage") ||
            name_has_ci(name, "Life_Miasma")) {
            haz = AUDIO_HAZARD_GLOOM;
        } else if (name_has_ci(name, "Hit_Player_Electric") || name_has_ci(name, "Damage_Electric") ||
                   name_has_ci(name, "Pl_Electric") || name_has_ci(name, "Pl_Shock") ||
                   (near >= 0.45f && (!strncmp(name, "SE_Elec_Vigorously", 18) || !strncmp(name, "ElectricShock", 13)))) {
            haz = AUDIO_HAZARD_SHOCK;
        } else if (!strncmp(name, "Pl_IceBreaking", 14) ||
                   name_has_ci(name, "Hit_Player_Ice") || name_has_ci(name, "Damage_Ice") ||
                   name_has_ci(name, "Pl_Freeze") || name_has_ci(name, "Player_Freeze") ||
                   (near >= 0.45f && !strncmp(name, "SE_Ice_Vigorously", 17))) {
            haz = AUDIO_HAZARD_FREEZE;
        } else if (name_has_ci(name, "Hit_Player_Fire") || name_has_ci(name, "Damage_Fire") ||
                   name_has_ci(name, "Pl_Burn") || name_has_ci(name, "Player_Burn") ||
                   name_has_ci(name, "OnFire") ||
                   (near >= 0.45f && (!strncmp(name, "SE_Fire_Vigorously", 18) || !strncmp(name, "SE_Fire_IGNITION", 16) ||
                                      !strncmp(name, "Fire_Ignition_M", 15) || !strncmp(name, "SE_BurnedOut", 12)))) {
            haz = AUDIO_HAZARD_FIRE;
        } else if (name_has_ci(name, "Damage_Heat") || name_has_ci(name, "Heat_Damage") ||
                   name_has_ci(name, "Temp_Hot")) {
            haz = AUDIO_HAZARD_HEAT;
        } else if (name_has_ci(name, "Damage_Cold") || name_has_ci(name, "Cold_Damage") ||
                   name_has_ci(name, "Temp_Cold")) {
            haz = AUDIO_HAZARD_COLD;
        }
    }
    int is_bow = name[0] && (strncmp(name, "Bow_", 4) == 0 || strstr(name, "Arrow_") != NULL);
    int is_player_hit = name[0] && strncmp(name, "Hit_Player_", 11) == 0;
    int bow_recent = (is_bow && (raw_rh == RENHDRUM_SND_WEAPON || raw_rh == RENHDRUM_SND_HIT))
                         ? input_player_bow_recent()
                         : 0;
    int rh = rh_pad_gate(raw_rh, is_bow, bow_recent, is_player_hit, near);
    if (rh == RENHDRUM_SND_ENV && (near < 0.15f || !input_haptics_rain_speaker_on())) {
        rh = RENHDRUM_SND_NONE;
    }
    if (rh == RENHDRUM_SND_UI && name[0] &&
        (!strncmp(name, "Sys_PauseMenu_", 14) || !strncmp(name, "PauseMenu_", 10) || !strncmp(name, "Pouch_", 6))) {
        rh = RENHDRUM_SND_NONE;
    }
    if (rh == RENHDRUM_SND_DEVICE && name[0]) {
        int is_pad_ui = !strncmp(name, "PuruaPad_", 9) || !strncmp(name, "Map_Stamp", 9) || !strncmp(name, "Sys_", 4);
        int is_loop = strstr(name, "_lp") != NULL || strstr(name, "Loop") != NULL || strstr(name, "loop") != NULL;
        if (!is_pad_ui && (is_loop || ((!strncmp(name, "SpecialParts_", 13) || !strncmp(name, "Zonau_Focus", 11)) &&
                                         near < 0.45f))) {
            rh = RENHDRUM_SND_NONE;
        }
    }
    int vcm_mat = AUDIO_MAT_DEFAULT;
    int vcm_kind = name[0] ? audio_cat_vcm_kind_from_name(name)
                           : audio_cat_lookup_vcm_ex(extra, v->in.extra_size, addr, &vcm_mat);
    int is_explicit_climb = (vcm_kind == AUDIO_VCM_CLIMB_GRAB && name[0] &&
                             (strstr(name, "Climb") || strstr(name, "climb") ||
                              strstr(name, "Ladder") || strstr(name, "ladder") ||
                              strstr(name, "DragSlip")));
    if (vcm_kind == AUDIO_VCM_NONE && name[0]) {
        int is_pl_sound = (!strncmp(name, "Pl_", 3) || !strncmp(name, "Fol_Pl_", 7) ||
                           (!strncmp(name, "Mt_", 3) && strstr(name, "_Pl_") != NULL));
        if (is_pl_sound &&
            !strstr(name, "Vo_") && !strstr(name, "_Vo_") && !strstr(name, "Voice") &&
            !strstr(name, "Water") && !strstr(name, "Swim") && !strstr(name, "Parashawl") &&
            !strstr(name, "Horse") && !strstr(name, "Surf") && !strstr(name, "FallFlap") &&
            !strstr(name, "SpinAttack") && !strstr(name, "Beam") &&
            !strstr(name, "_lp") && !strstr(name, "Loop")) {
            vcm_kind = AUDIO_VCM_CLIMB_GRAB;
        }
    }
    if (vcm_kind == AUDIO_VCM_NONE && !name[0] && raw_rh == RENHDRUM_SND_HIT && !input_player_bow_recent() && near >= 0.50f) {
        vcm_kind = AUDIO_VCM_HIT;
    }
    /* Promote discrete Ascend launch-onset voices (classified as UH_HUM by audio_cat) to UH_GRAB launch beats
     * while keeping continuous mid-travel hums (Move_lp / Inside / Ceiling / Tunnel / *_lp / *Loop*) silent. */
    if (vcm_kind == AUDIO_VCM_UH_HUM && name[0] && !strncmp(name, "Toreroof_", 9)) {
        const char *tsuf = name + 9;
        if (!strstr(tsuf, "_lp") && !name_has_ci(tsuf, "Loop") && !name_has_ci(tsuf, "Inside") &&
            !name_has_ci(tsuf, "Invalid") &&
            (name_has_ci(tsuf, "BgStart") || name_has_ci(tsuf, "Dive") ||
             name_has_ci(tsuf, "Warp") || name_has_ci(tsuf, "Rise") ||
             name_has_ci(tsuf, "Swim") || name_has_ci(tsuf, "Through") ||
             name_has_ci(tsuf, "Move_Start") || name_has_ci(tsuf, "Ceiling_In") ||
             !strncmp(tsuf, "Up_", 3) || !strcmp(tsuf, "Up") ||
             !strncmp(tsuf, "In_", 3) || !strcmp(tsuf, "In"))) {
            vcm_kind = AUDIO_VCM_UH_GRAB;
        }
    }
    int is_discrete_oneshot = (vcm_kind == AUDIO_VCM_CLIMB_GRAB || vcm_kind == AUDIO_VCM_HIT ||
                               vcm_kind == AUDIO_VCM_HIT_LIGHT || vcm_kind == AUDIO_VCM_BREAK ||
                               vcm_kind == AUDIO_VCM_GUARD || vcm_kind == AUDIO_VCM_SWING ||
                               vcm_kind == AUDIO_VCM_UH_GRAB || vcm_kind == AUDIO_VCM_UH_GLUE ||
                               vcm_kind == AUDIO_VCM_ABILITY_WHEEL);
    int same_stream_voice = (v->rh_seen && v->played > 0 &&
                             (is_discrete_oneshot
                                  ? ((v->rh_address == addr && v->rh_extra == extra) ||
                                     (extra != 0 && v->rh_extra == extra && (crc == 0 || v->rh_crc == crc)))
                                  : ((extra != 0 && v->rh_extra == extra) ||
                                     (crc != 0 && v->rh_crc == crc) ||
                                     (vcm_kind != AUDIO_VCM_NONE && vcm_kind != AUDIO_VCM_EXPLOSION &&
                                      v->rh_vcm == (uint8_t)vcm_kind))));
    if (name[0] && vcm_kind != AUDIO_VCM_NONE) vcm_mat = audio_cat_material_from_name(name);
    int vcm_sub = (vcm_kind == AUDIO_VCM_LAND) ? 1 : (vcm_kind == AUDIO_VCM_WATER_DEEP) ? 3 : 0;
    if (vcm_kind == AUDIO_VCM_LAND && name[0]) {
        vcm_sub = strstr(name, "LandStrong") ? 2 : strstr(name, "LandWeak") ? 0 : 1;
    } else if (vcm_kind == AUDIO_VCM_WATER || vcm_kind == AUDIO_VCM_WATER_DEEP) {
        if (name[0] && (!strncmp(name, "Fol_Pl_WaterIn_", 15) || !strncmp(name, "Water_Out_", 10))) {
            vcm_sub = (vcm_kind == AUDIO_VCM_WATER_DEEP || strstr(name, "Deep")) ? 2 : 1;
        } else {
            vcm_sub = (vcm_kind == AUDIO_VCM_WATER_DEEP) ? 3 : 0;
        }
        vcm_mat = AUDIO_MAT_WATER;
    } else if ((vcm_kind == AUDIO_VCM_STEP_FAST || vcm_kind == AUDIO_VCM_STEP_SLOW ||
                vcm_kind == AUDIO_VCM_STEP_NAKED) && name[0]) {
        vcm_sub = strstr(name, "Accent") ? 3 :
                  (strstr(name, "ToeL") || strstr(name, "HeelL") || strstr(name, "_L0") || strstr(name, "_L1")) ? 1 :
                  (strstr(name, "ToeR") || strstr(name, "HeelR") || strstr(name, "_R0") || strstr(name, "_R1")) ? 2 : 0;
        if (vcm_mat == AUDIO_MAT_WATER &&
            (strstr(name, "Mud") || strstr(name, "Tar") || strstr(name, "Bog") || strstr(name, "Sludge"))) {
            vcm_sub |= 0x10;
        }
    } else if (vcm_kind == AUDIO_VCM_UH_GRAB && name[0]) {
        if (!strncmp(name, "Toreroof_", 9)) {
            const char *tsuf = name + 9;
            /* Toreroof_Green_End = leaving valid area (invalid/red) -> silent (6);
             * Toreroof_Green_Start = valid green surface aviso -> light valid cue (2);
             * Jump/Decide/BgStart/Dive/Warp/Rise/In = entering/launching -> ascend_launch (3);
             * Out/Exit/Goal/Appear/Pop/Emerge/Top/Wait/Peek/Surface = top emergence -> ascend_emerge (4);
             * Return/Back/Cancel/Abort/Finish/End/Complete/Climb = return or finish -> ascend_return (5). */
            if (strstr(tsuf, "Green_End") || strstr(tsuf, "_Ng") || !strncmp(tsuf, "Ng_", 3) ||
                strstr(tsuf, "Error") || strstr(tsuf, "Invalid") || strstr(tsuf, "Off")) {
                vcm_sub = 6;
            } else if (strstr(tsuf, "Green_Start")) {
                vcm_sub = 2;
            } else if (strstr(tsuf, "Out") || strstr(tsuf, "Exit") || strstr(tsuf, "Goal") ||
                       strstr(tsuf, "Appear") || strstr(tsuf, "Pop") || strstr(tsuf, "Emerge") ||
                       strstr(tsuf, "Top") || strstr(tsuf, "Wait") || strstr(tsuf, "Peek") ||
                       strstr(tsuf, "Surface") || strstr(tsuf, "Head") || strstr(tsuf, "Look") ||
                       strstr(tsuf, "Check") || strstr(tsuf, "Stay")) {
                vcm_sub = 4;
            } else if (strstr(tsuf, "Jump") || strstr(tsuf, "Decide") || strstr(tsuf, "BgStart") ||
                       strstr(tsuf, "Dive") || strstr(tsuf, "Warp") || strstr(tsuf, "Rise") ||
                       strstr(tsuf, "Swim") || strstr(tsuf, "Through") || strstr(tsuf, "Move_Start") ||
                       strstr(tsuf, "Ceiling_In") || !strncmp(tsuf, "Up_", 3) || !strcmp(tsuf, "Up") ||
                       !strncmp(tsuf, "In_", 3) || !strcmp(tsuf, "In")) {
                vcm_sub = 3;
            } else if (strstr(tsuf, "Return") || strstr(tsuf, "Back") || strstr(tsuf, "Cancel") ||
                       strstr(tsuf, "Abort") || strstr(tsuf, "Finish") || strstr(tsuf, "End") ||
                       strstr(tsuf, "Complete") || strstr(tsuf, "Climb") || strstr(tsuf, "Down") ||
                       strstr(tsuf, "Drop") || strstr(tsuf, "Fall")) {
                vcm_sub = 5;
            } else {
                vcm_sub = 6;
            }
        } else if (!strncmp(name, "UltraHand_Hit", 13) ||
                   !strncmp(name, "ScraBuild_Weapon_Start", 22) ||
                   !strncmp(name, "ScraBuild_Rope_Start", 20)) {
            /* Physical held-object impact or non-fast Fuse animation start. */
            vcm_sub = 0;
        } else if (!strncmp(name, "UltraHand_", 10) || !strncmp(name, "ScraBuild_", 10)) {
            /* Keep Ultrahand aim/grab/release/idle and Fuse reticle open/cancel silent. */
            vcm_sub = 6;
        } else {
            vcm_sub = (strstr(name, "End") || strstr(name, "Off") || strstr(name, "Cancel")) ? 1 : 0;
        }
    } else if (vcm_kind == AUDIO_VCM_UH_HUM && name[0]) {
        vcm_sub = !strncmp(name, "Toreroof_", 9) ? 1 : 0;
    } else if (vcm_kind == AUDIO_VCM_UH_GLUE && name[0]) {
        /* Silence Ultrahand hover/aim glue-preview sounds; keep Fuse (ScraBuild_Cling/Bond/Finish, OneTouchBond)
         * and Ultrahand attach (UltraHand_Cling, BluePrint_Part_Attach) crisp and synced. */
        if (!strncmp(name, "UltraHand_Bond_Start", 20) ||
            !strncmp(name, "UltraHand_Bond_End", 18) ||
            !strncmp(name, "UltraHand_Before_Remove", 23)) {
            vcm_sub = 3;
        } else if (!strncmp(name, "ScraBuild_", 10) || !strncmp(name, "OneTouchBond", 12) ||
                   !strncmp(name, "SpecialParts_ScrabuildOn_", 25)) {
            vcm_sub = 2;
        } else {
            vcm_sub = 0;
        }
    } else if (vcm_kind == AUDIO_VCM_ARROW_FUSE && name[0]) {
        vcm_sub = !strncmp(name, "FireArrow_", 10) ? 1
                : !strncmp(name, "IceArrow_", 9) ? 2
                : (!strncmp(name, "ElectricArrow_", 14) || !strncmp(name, "Item_Fruit_E", 12) ||
                   strstr(name, "Elec") || strstr(name, "elec") ||
                   strstr(name, "Shock") || strstr(name, "shock") ||
                   strstr(name, "Spark") || strstr(name, "spark") ||
                   strstr(name, "Thunder") || strstr(name, "Lightning")) ? 3
                : !strncmp(name, "WaterArrow_", 11) ? 4
                : !strncmp(name, "BombArrow_", 10) ? 5 : 0;
    } else if (vcm_kind == AUDIO_VCM_HORSE_STEP && name[0]) {
        int part = strstr(name, "Accent") ? 3 : strstr(name, "Front") ? 1 : strstr(name, "Rear") ? 2 : 0;
        int gait = strstr(name, "Land") ? 0x30 : (strstr(name, "MoveFast") || strstr(name, "Jump")) ? 0x20 :
                   strstr(name, "MoveNormal") ? 0x10 : 0x00;
        int is_pl_mount = strstr(name, "_HrsPl_") != NULL ? 0x40 : 0x00;
        vcm_sub = is_pl_mount | gait | part;
    } else if (vcm_kind == AUDIO_VCM_ABILITY_WHEEL) {
        /* Driven synchronously by input_ability_wheel_step_seq / input_ability_wheel_confirm_seq. */
        vcm_sub = 0;
    } else if (vcm_kind == AUDIO_VCM_GLIDE_POP && name[0]) {
        vcm_sub = strstr(name, "UnEquip") ? 2 : strstr(name, "FlapFast") ? 3 : 1;
    } else if (vcm_kind == AUDIO_VCM_GLIDE_WIND && name[0]) {
        vcm_sub = (!strncmp(name, "Wind_Updraft", 12) || !strncmp(name, "Wind_Strong", 11) ||
                   !strncmp(name, "Wind_Gust", 9) || !strncmp(name, "Wind_Tornado", 12) ||
                   !strncmp(name, "Wind_Vertical", 13) || !strncmp(name, "Env_Wind_Strong", 15) ||
                   !strncmp(name, "Env_Updraft", 11) || !strncmp(name, "AirCurrent", 10) ||
                   !strncmp(name, "SpObj_WindGenerator", 19) || !strncmp(name, "Wind_Glide_Move", 15))
                  ? 1 : 0;
    } else if (vcm_kind == AUDIO_VCM_PAD_TOGGLE && name[0]) {
        vcm_sub = strstr(name, "Close") ? 1 : 0;
    } else if (vcm_kind == AUDIO_VCM_CLIMB_GRAB && name[0]) {
        int side = strstr(name, "Accent") ? 3
                 : (strstr(name, "HandL") || strstr(name, "FootL") || strstr(name, "_L0") || strstr(name, "_L1")) ? 1
                 : (strstr(name, "HandR") || strstr(name, "FootR") || strstr(name, "_R0") || strstr(name, "_R1")) ? 2 : 0;
        int lvl = strstr(name, "Slip") ? 0x30 : strstr(name, "ClimbHard") ? 0x20 :
                  strstr(name, "ClimbStrong") ? 0x10 : 0x00;
        int jump = (strstr(name, "Jump") || strstr(name, "Dash")) ? 0x08 : 0;
        int lad = strstr(name, "Ladder") ? 0x40 : 0;
        int slick = (strstr(name, "Ice") || strstr(name, "Wet")) ? 0x80 : 0;
        vcm_sub = slick | lad | lvl | jump | (is_explicit_climb ? 0x04 : 0) | side;
    } else if (vcm_kind == AUDIO_VCM_HIT_LIGHT && name[0]) {
        int is_fol_cut = (!strncmp(name, "PlantLeaf_", 10) ||
                          !strncmp(name, "GrassCut", 8) || !strncmp(name, "CutGrass", 8) ||
                          !strncmp(name, "Obj_GrassCut", 12) ||
                          (!strncmp(name, "Fol_", 4) &&
                           (name_has_ci(name, "Grass") || name_has_ci(name, "Bush") || name_has_ci(name, "Leaf") ||
                            name_has_ci(name, "Plant") || name_has_ci(name, "Shrub") || name_has_ci(name, "Vine") ||
                            name_has_ci(name, "Foliage") || name_has_ci(name, "Weed") || name_has_ci(name, "Flower") ||
                            name_has_ci(name, "Fern") || name_has_ci(name, "Twig") || name_has_ci(name, "Branch") ||
                            name_has_ci(name, "Herb") || name_has_ci(name, "Reed") || name_has_ci(name, "Moss"))));
        int is_bush_rustle = (!strncmp(name, "Plant_", 6) || !strncmp(name, "Bush_", 5) ||
                              !strncmp(name, "Shrub_", 6) ||
                              ((name_has_ci(name, "Bush") || name_has_ci(name, "Shrub") ||
                                name_has_ci(name, "Plant") || name_has_ci(name, "Grass") ||
                                name_has_ci(name, "Leaf") || name_has_ci(name, "Leaves") ||
                                name_has_ci(name, "Foliage") || name_has_ci(name, "Vine") ||
                                name_has_ci(name, "Twig") || name_has_ci(name, "Branch") ||
                                name_has_ci(name, "Fern") || name_has_ci(name, "Weed") ||
                                name_has_ci(name, "Flower")) &&
                               (name_has_ci(name, "Rustle") || name_has_ci(name, "Shake") ||
                                name_has_ci(name, "Touch") || name_has_ci(name, "Brush") ||
                                name_has_ci(name, "Sway") || name_has_ci(name, "Pass") ||
                                name_has_ci(name, "Contact") || name_has_ci(name, "Collide") ||
                                name_has_ci(name, "Bump") || name_has_ci(name, "Dash") ||
                                name_has_ci(name, "Run") || name_has_ci(name, "Enter"))));
        vcm_sub = is_bush_rustle ? 2 : is_fol_cut ? 1 : 0;
    }
    int is_2c_cont = (vcm_kind == AUDIO_VCM_SURF_FAST || vcm_kind == AUDIO_VCM_SURF_EDGE ||
                      vcm_kind == AUDIO_VCM_RAIN || vcm_kind == AUDIO_VCM_UH_HUM ||
                      vcm_kind == AUDIO_VCM_GLIDE_WIND || vcm_kind == AUDIO_VCM_DIVE_WIND ||
                      vcm_kind == AUDIO_VCM_RECALL_TICK);
    if (vcm_kind != AUDIO_VCM_NONE && vcm_kind != AUDIO_VCM_EXPLOSION && !is_2c_cont) {
        int melee_ctx = (vcm_kind == AUDIO_VCM_HIT_LIGHT) &&
            ((g_combat_vcm.move_last_ns != 0 && now_ns >= g_combat_vcm.move_last_ns &&
              now_ns - g_combat_vcm.move_last_ns < 650000000ull) ||
             (g_combat_vcm.sprint_last_ns != 0 && now_ns >= g_combat_vcm.sprint_last_ns &&
              now_ns - g_combat_vcm.sprint_last_ns < 650000000ull) ||
             (g_combat_vcm.dash_last_ns != 0 && now_ns >= g_combat_vcm.dash_last_ns &&
              now_ns - g_combat_vcm.dash_last_ns < 550000000ull) ||
             (g_combat_vcm.swing_last_ns != 0 && now_ns >= g_combat_vcm.swing_last_ns &&
              now_ns - g_combat_vcm.swing_last_ns < 650000000ull));
        int vcm_bow_recent = melee_ctx ? 1 : (bow_recent ? 1
            : ((vcm_kind == AUDIO_VCM_ARROW_FUSE ||
                (name[0] && (!strncmp(name, "Arrow_Hit_", 10) || !strncmp(name, "ArrowBounceCommon", 17) ||
                             !strncmp(name, "Fol_Obj_Arrow_Land_", 19) || !strncmp(name, "BombArrow_Shoot", 15))))
                   ? input_player_bow_recent()
                   : 0));
        int defer_near_gate = (v->played == 0 && near < 0.05f &&
                               (vcm_kind == AUDIO_VCM_CLIMB_GRAB || vcm_kind == AUDIO_VCM_HIT ||
                                vcm_kind == AUDIO_VCM_HIT_LIGHT || vcm_kind == AUDIO_VCM_BREAK ||
                                vcm_kind == AUDIO_VCM_SWING || vcm_kind == AUDIO_VCM_UH_GRAB));
        if (!defer_near_gate &&
            !audio_cat_vcm_gate(vcm_kind, name[0] ? name : NULL, vcm_bow_recent, near))
            vcm_kind = AUDIO_VCM_NONE;
        /* Exclude distant enemy hits (non-player, non-bow) so faraway enemy skirmishes never rumble. */
        if (vcm_kind == AUDIO_VCM_HIT && !defer_near_gate && !vcm_bow_recent && name[0] &&
            (!strncmp(name, "Hit_Enemy_", 10) || !strncmp(name, "EnemyHit_", 9)) &&
            near < 0.50f) {
            vcm_kind = AUDIO_VCM_NONE;
        }
    }
    uint8_t fresh = 0;
    if (vcm_kind == AUDIO_VCM_EXPLOSION) {
        if (v->rh_vcm != AUDIO_VCM_EXPLOSION || !same_stream_voice || v->played == 0) {
            v->rh_vcm_exp_state = 0;
            v->rh_vcm_exp_age = 0.0f;
        }
        if (v->rh_vcm_exp_state == 0) fresh = 1;
    } else {
        int is_water_vcm = (vcm_kind == AUDIO_VCM_WATER || vcm_kind == AUDIO_VCM_WATER_DEEP);
        if (!is_water_vcm || !same_stream_voice || v->played == 0) {
            v->rh_vcm_exp_state = 0;
            v->rh_vcm_exp_age = 0.0f;
        }
        if (vcm_kind != AUDIO_VCM_NONE && !is_2c_cont && !same_stream_voice) {
            int is_non_melee_hit = (vcm_kind == AUDIO_VCM_HIT) && name[0] &&
                (!strncmp(name, "Hit_Player_", 11) || !strncmp(name, "Arrow_Hit_", 10) ||
                 !strncmp(name, "ArrowBounceCommon", 17) || !strncmp(name, "Fol_Obj_Arrow_Land_", 19) ||
                 !strncmp(name, "BombArrow_Shoot", 15));
            fresh = is_non_melee_hit ? 2 : 1;
        }
        if (is_water_vcm && !same_stream_voice) {
            /* TEMP_RH_VCM_DBG: remove before final build/commit */
            static uint64_t dbg_wv_ns[2];
            static int dbg_wv_n[2];
            int slot = (vcm_kind == AUDIO_VCM_WATER_DEEP) ? 1 : 0;
            if (dbg_wv_n[slot] < 40 && (now_ns < dbg_wv_ns[slot] || now_ns - dbg_wv_ns[slot] >= 80000000ull)) {
                dbg_wv_ns[slot] = now_ns;
                dbg_wv_n[slot]++;
                rt_log("[rh vcm dbg] water voice name='%s' crc=%08x vcm=%s sub=%d near=%.2f same=%d played=%llu",
                       name[0] ? name : "(stream)", crc, vcm_kind_name(vcm_kind), vcm_sub, near,
                       same_stream_voice, (unsigned long long)v->played);
            }
        }
    }
    if (vcm_kind != AUDIO_VCM_NONE && vcm_kind <= AUDIO_VCM_HIT_LIGHT &&
        (!same_stream_voice || vcm_kind == AUDIO_VCM_EXPLOSION)) {
        /* TEMP_RH_VCM_DBG: remove before final build/commit */
        static uint64_t dbg_vrh_ns;
        static int dbg_vrh_n;
        if (dbg_vrh_n < 160 &&
            (vcm_kind == AUDIO_VCM_EXPLOSION || now_ns < dbg_vrh_ns || now_ns - dbg_vrh_ns >= 20000000ull)) {
            dbg_vrh_ns = now_ns;
            dbg_vrh_n++;
            rt_log("[rh vcm dbg] voice name='%s' crc=%08x vcm=%s raw_rh=%d rh=%d near=%.2f fresh=%u same=%d played=%llu",
                   name[0] ? name : "(stream)", crc, vcm_kind_name(vcm_kind), raw_rh, rh, near,
                   (unsigned)fresh, same_stream_voice, (unsigned long long)v->played);
        }
    }
    int haz_code = (vcm_kind == AUDIO_VCM_HAZARD_ENV) ? (vcm_mat & 0x0F) : 0;
    uint8_t haz_spatial = (vcm_kind == AUDIO_VCM_HAZARD_ENV && (vcm_mat & 0x10) != 0) ? 1 : 0;
    if (haz_code == 7) {
        atomic_store_explicit(&g_low_hp_pulse_ns, now_ns, memory_order_release);
    }
    if (!haz_spatial && name[0] &&
        (!strncmp(name, "SE_Fire_Vigorously", 18) || !strncmp(name, "SE_Ice_Vigorously", 17) ||
         !strncmp(name, "SE_Elec_Vigorously", 18) || !strncmp(name, "Env_Miasma_Area", 15) ||
         !strncmp(name, "Miasma_Appear", 13) || !strncmp(name, "Miasma_Area_ms", 14) ||
         !strncmp(name, "SpObj_SnowMachine_CastCold", 26))) {
        haz_spatial = 1;
    }
    if (haz == AUDIO_HAZARD_NONE && haz_code >= AUDIO_HAZARD_GLOOM && haz_code <= AUDIO_HAZARD_SHOCK) {
        if (!haz_spatial || near >= 0.35f) {
            haz = (uint8_t)haz_code;
        }
    }
    uint8_t resolved_haz = (haz != AUDIO_HAZARD_NONE) ? haz
                         : (haz_code >= AUDIO_HAZARD_GLOOM && haz_code <= AUDIO_HAZARD_SHOCK)
                             ? (uint8_t)haz_code : AUDIO_HAZARD_NONE;
    uint8_t haz_bgm = (name[0] && !strncmp(name, "BGM_Temperature", 15)) ? 1u : 0u;
    uint8_t haz_loop = (haz_bgm || haz_spatial ||
                        (name[0] && (strstr(name, "_lp") != NULL || name_has_ci(name, "Loop") ||
                                     !strncmp(name, "Env_", 4) || !strncmp(name, "Chemical_", 9) ||
                                     !strncmp(name, "SE_Ivy_Burning", 14)))) ? 1u : 0u;
    uint8_t haz_oneshot = (resolved_haz != AUDIO_HAZARD_NONE && !haz_loop) ? 1u : 0u;
    v->rh = (uint8_t)rh;
    v->rh_crc = crc;
    v->rh_dev = dev;
    if (!same_stream_voice || v->rh_haz != resolved_haz) v->rh_haz_silent = 0;
    v->rh_haz = resolved_haz;
    v->rh_haz_spatial = haz_spatial;
    v->rh_haz_flags = (haz_oneshot ? 1u : 0u) | (haz_bgm ? 2u : 0u);
    v->rh_vcm = (uint8_t)vcm_kind;
    v->rh_vcm_fresh = fresh;
    v->rh_vcm_mat = (uint8_t)vcm_mat;
    v->rh_vcm_sub = (uint8_t)vcm_sub;
    v->rh_vcm_near = near;
    v->rh_address = addr;
    v->rh_extra = extra;
    v->rh_seen = 1;
    if (rh == RENHDRUM_SND_DEVICE && name[0] && input_haptics_extended() &&
        (!strncmp(name, "PuruaPad_", 9) || !strncmp(name, "Map_Stamp", 9) ||
         !strncmp(name, "Sys_Camera_", 11) || !strncmp(name, "Sys_Map_PointerActive", 21) ||
         !strncmp(name, "Sys_WarpMarker_", 15))) {
        static int logged_pad_spk;
        int mask = rh_effective_audio_route(rh);
        if (logged_pad_spk < 16 && (mask & RENHDRUM_ROUTE_PAD)) {
            logged_pad_spk++;
            rt_log("rh audio: controller speaker DEVICE '%s' routed (mask=0x%x)", name, mask);
        }
    }
    rh_snd_record_play(crc, name, rh, near, rh != 0 ? 1 : 0);
    return rh;
}
#endif

void audio_mixer_render(AudioRenderer *r, double seconds) {
    (void)seconds;
    Mixer *m = r->mixer; if (!m) return;
    const int frames = m->frame, mc = r->param.submix_count + 1;
    memset(m->buf, 0, (size_t)m->nbuf * (size_t)frames * sizeof(float));
    int at = 0;
    for (int i = 0; i < mc; i++) { m->offset[i] = at; if (r->mixes[i].in_use) at += r->mixes[i].buffer_count; }
    if (at > m->nbuf) { rt_log("audio: mixes use %d buffers, renderer has %d", at, m->nbuf); rt_fatal("audio mix buffer layout"); }

    float (*vs)[MAX_FRAME]=m->voice_scratch,*filtered=m->filter_scratch;
    const int by_category = audio_cat_active();   // the defaults (all 100) skip the category lookups
    const int rh_on = audio_cat_rh_on();
    if (by_category) category_report();
#ifdef _WIN32
    uint64_t rh_now_ns = 0;
    float exp_pcm[2][MAX_FRAME];
    int exp_voices = 0, player_moving = 0, player_weapon_drawn = 0;
    float exp_max_near = 0.0f;
    float surf_frame_lvl = 0.0f, rain_frame_lvl = 0.0f, water_frame_lvl = 0.0f;
    float uh_hum_frame_lvl = 0.0f, glide_frame_lvl = 0.0f, dive_frame_lvl = 0.0f, recall_frame_lvl = 0.0f;
    float glide_gust_snd_lvl = 0.0f, glide_l_lvl = 0.0f, glide_r_lvl = 0.0f, arrow_fuse_frame_lvl = 0.0f;
    float climb_slip_frame_lvl = 0.0f;
    int recall_voices = 0, arrow_fuse_frame_sub = 0, uh_hum_frame_sub = 0;
    int surf_frame_edge = 0, surf_frame_mat = AUDIO_MAT_DEFAULT;
    int surf_active = 0, surf_air = 0, player_sprinting = 0, player_swimming = 0, player_landing = 0;
    int player_riding = 0, player_gliding = 0, player_climbing = 0, player_climb_dash = 0, player_ladder = 0, player_fast_dive = 0;
    int player_air_bow = 0, player_jumping = 0, player_bow_aiming = 0, player_low_stamina = 0, player_fuse_aim = 0;
    float surf_speed = 0.0f, fall_speed = 0.0f, glide_phys_gust = 0.0f;
    uint32_t air_fall_ms = 0;
    int rh_suppressed = 0, ascend_sup = 0, ui_haptics_ok = 0, freefall_air = 0;
    int horse_cand_valid = 0, horse_cand_mat = AUDIO_MAT_DEFAULT, horse_cand_sub = 0, horse_cand_owned = 0;
    float horse_cand_score = -1.0f, horse_cand_near = 0.0f, horse_cand_rms = 0.0f, horse_cand_pk = 0.0f;
    uint32_t haz_live_mask = 0, haz_started_mask = 0, haz_oneshot_mask = 0;
    if (rh_on) {
        ui_haptics_ok = input_haptics_ui_allowed();
        rh_audio_report_tick();
        rh_now_ns = kern_now_ns();
        memset(exp_pcm[0], 0, (size_t)frames * sizeof(float));
        memset(exp_pcm[1], 0, (size_t)frames * sizeof(float));
        InputGameplayState gs;
        input_gameplay_state(&gs);
        surf_active = (gs.flags & INPUT_PLAYER_SHIELD_SURF) != 0;
        surf_air = (gs.flags & (INPUT_PLAYER_SURF_AIRBORNE | INPUT_PLAYER_AIRBORNE)) != 0;
        player_sprinting = (gs.flags & INPUT_PLAYER_SPRINTING) != 0;
        if (player_sprinting) g_combat_vcm.sprint_last_ns = rh_now_ns;
        player_moving = gs.player_moving != 0;
        if (player_moving || player_sprinting) g_combat_vcm.move_last_ns = rh_now_ns;
        player_weapon_drawn = (gs.flags & INPUT_PLAYER_WEAPON_DRAWN) != 0;
        player_swimming = (gs.flags & INPUT_PLAYER_SWIMMING) != 0;
        player_landing = (gs.flags & INPUT_PLAYER_LANDING) != 0;
        player_riding = (gs.flags & INPUT_PLAYER_RIDING) != 0;
        player_gliding = (gs.flags & INPUT_PLAYER_GLIDING) != 0;
        player_climbing = (gs.flags & INPUT_PLAYER_CLIMBING) != 0;
        player_climb_dash = gs.climb_dash != 0;
        player_ladder = (gs.flags & INPUT_PLAYER_LADDER) != 0;
        player_fast_dive = (gs.flags & INPUT_PLAYER_FAST_DIVE) != 0;
        player_air_bow = (gs.flags & INPUT_PLAYER_AIRBORNE_BOW) != 0;
        player_jumping = (gs.flags & INPUT_PLAYER_JUMPING) != 0;
        player_bow_aiming = (gs.flags & (INPUT_PLAYER_BOW_USING | INPUT_PLAYER_BOW_DRAWN |
                                         INPUT_PLAYER_BOW_CHARGING | INPUT_PLAYER_BOW_HAND |
                                         INPUT_PLAYER_AIRBORNE_BOW)) != 0;
        player_low_stamina = gs.low_stamina != 0;
        player_fuse_aim = (gs.flags & INPUT_PLAYER_FUSE_AIM) != 0;
        surf_speed = gs.surf_speed;
        fall_speed = gs.fall_speed;
        air_fall_ms = gs.air_fall_ms;
        glide_phys_gust = gs.glide_gust;
        rh_suppressed = input_haptics_suppressed();
        ascend_sup = input_haptics_ascend_suppressed();
        freefall_air = (surf_air && !player_gliding && !player_swimming && !surf_active && !player_air_bow && !player_landing);
    }
    int on_climb = (player_climbing || player_ladder) && !surf_active;
    if (on_climb) {
        g_combat_vcm.climb_state_ns = rh_now_ns;
    } else if (g_combat_vcm.prev_climbing || !surf_air) {
        g_combat_vcm.climb_audio_ns = 0;
        g_combat_vcm.climb_state_ns = 0;
        if (g_combat_vcm.loco_active && g_combat_vcm.loco_kind == AUDIO_VCM_CLIMB_GRAB &&
            (g_combat_vcm.prev_climbing && !surf_air)) {
            g_combat_vcm.loco_active = 0;
        }
    }
    int climb_recent = (g_combat_vcm.climb_state_ns != 0 && rh_now_ns >= g_combat_vcm.climb_state_ns &&
                        rh_now_ns - g_combat_vcm.climb_state_ns < 180000000ull) && !surf_active;
    int climb_audio_active = (g_combat_vcm.climb_audio_ns != 0 && rh_now_ns >= g_combat_vcm.climb_audio_ns &&
                              rh_now_ns - g_combat_vcm.climb_audio_ns < 650000000ull) && !surf_active;
    (void)climb_recent;
    (void)climb_audio_active;
#else
    (void)rh_on;
#endif
    for (int i = 0; i < r->param.voice_count; i++) {
        ServerVoice *v = &r->voices[i];
        if (!v->in.in_use || v->state != SV_STARTED || !v->in.sample_rate || !v->valid[v->index]) {
#ifdef _WIN32
            /* Clear stale voice classification/envelope state so reused voice slots never bleed across items. */
            if (v->rh_seen) {
                v->rh_seen = 0;
                v->rh = 0;
                v->rh_crc = 0;
                v->rh_dev = 0;
                v->rh_haz = AUDIO_HAZARD_NONE;
                v->rh_haz_spatial = 0;
                v->rh_haz_flags = 0;
                v->rh_haz_silent = 0;
                v->rh_vcm = AUDIO_VCM_NONE;
                v->rh_vcm_fresh = 0;
                v->rh_vcm_mat = AUDIO_MAT_DEFAULT;
                v->rh_vcm_sub = 0;
                v->rh_vcm_near = 0.0f;
                v->rh_vcm_exp_state = 0;
                v->rh_vcm_exp_age = 0.0f;
                v->rh_address = 0;
                v->rh_extra = 0;
            }
#endif
            continue;
        }
        int cc = (int)v->in.channel_count; if (cc < 1 || cc > 6) { report_once(m, 2, "voice channel count unsupported", cc); continue; }
        float vvol = by_category ? v->in.volume * category_volume(voice_category(v)) : v->in.volume;
        voice_render(r, v, vs, frames);
        for (int f = 0; f < 2; f++) if (v->in.biquads[f].enable) {
            const AudrenBiquad *b = &v->in.biquads[f];
            const AudrenBiquadFloat *bf=&v->float_biquads[f];
            const float a0 = v->use_float_biquads?bf->numerator[0]:b->numerator[0]/16384.0f;
            const float a1 = v->use_float_biquads?bf->numerator[1]:b->numerator[1]/16384.0f;
            const float a2 = v->use_float_biquads?bf->numerator[2]:b->numerator[2]/16384.0f;
            const float b1 = v->use_float_biquads?bf->denominator[0]:b->denominator[0]/16384.0f;
            const float b2 = v->use_float_biquads?bf->denominator[1]:b->denominator[1]/16384.0f;
            for (int c = 0; c < cc; c++) {
                float *z = v->biquad_state[f][c];
                for (int k = 0; k < frames; k++) {
                    float x = vs[c][k], y = a0 * x + z[0];
                    z[0] = a1 * x + b1 * y + z[1];
                    z[1] = a2 * x + b2 * y;
                    vs[c][k] = y;
                }
            }
        }
#ifdef _WIN32
        if (rh_on) {
            int rh = voice_rh(r, m, v, cc, rh_now_ns);
            if (v->rh_dev == RH_DEV_FLAME)
                atomic_store_explicit(&g_rh_flame_ns, rh_now_ns, memory_order_release);
            else if (v->rh_dev == RH_DEV_CHARGE)
                atomic_store_explicit(&g_rh_cannon_charge_ns, rh_now_ns, memory_order_release);
            else if (v->rh_dev == RH_DEV_BLOOD_MOON)
                atomic_store_explicit(&g_blood_moon_ns, rh_now_ns, memory_order_release);
            if (v->rh_haz >= AUDIO_HAZARD_GLOOM && v->rh_haz <= AUDIO_HAZARD_SHOCK) {
                int h = v->rh_haz;
                int is_oneshot = (v->rh_haz_flags & 1u) != 0;
                int is_bgm = (v->rh_haz_flags & 2u) != 0;
                float vol_min = is_bgm ? 0.05f : 0.01f;
                float near_min = v->rh_haz_spatial ? 0.40f : 0.05f;
                float rms_min = is_bgm ? 0.00004f : 0.00025f;
                float haz_near = voice_near_gain(r, m, v, cc);
                if (v->in.volume > vol_min && haz_near >= near_min) {
                    double e_h = 0.0;
                    for (int k = 0; k < frames; k++) {
                        for (int c = 0; c < cc; c++) e_h += (double)vs[c][k] * (double)vs[c][k];
                    }
                    float rms_h = (float)sqrt(e_h / (double)(frames * cc));
                    if (rms_h > rms_min) {
                        v->rh_haz_silent = 0;
                        haz_live_mask |= (1u << h);
                        haz_started_mask |= (1u << h);
                        if (is_oneshot) haz_oneshot_mask |= (1u << h);
                    } else {
                        if (v->rh_haz_silent < 255) v->rh_haz_silent++;
                        uint8_t grace = is_bgm ? 70u : 12u; /* ~350ms musical rest for BGM_Temperature*, ~60ms crackle gap for SFX */
                        if (v->rh_haz_silent <= grace) {
                            haz_started_mask |= (1u << h);
                            if (is_oneshot) haz_oneshot_mask |= (1u << h);
                        }
                    }
                } else {
                    v->rh_haz_silent = 255;
                }
            }
            if (v->rh_vcm == AUDIO_VCM_ARROW_FUSE && !rh_suppressed && !menu_cursor_strip() && player_bow_aiming) {
                float near = voice_near_gain(r, m, v, cc);
                if (audio_cat_vcm_gate(AUDIO_VCM_ARROW_FUSE, NULL, player_bow_aiming || input_player_bow_recent(), near)) {
                    double e_tot = 0.0;
                    float pk = 0.0f;
                    for (int k = 0; k < frames; k++) {
                        for (int c = 0; c < cc; c++) {
                            float sv = vs[c][k];
                            e_tot += (double)sv * (double)sv;
                            float a = fabsf(sv);
                            if (a > pk) pk = a;
                        }
                    }
                    float rms = (float)sqrt(e_tot / (double)(frames * cc));
                    float lvl = (0.60f * rms + 0.40f * pk) * vcm_clampf(near, 0.40f, 1.35f);
                    if (lvl > arrow_fuse_frame_lvl) {
                        arrow_fuse_frame_lvl = lvl;
                        arrow_fuse_frame_sub = v->rh_vcm_sub;
                    }
                }
            }
            if (v->rh_vcm == AUDIO_VCM_EXPLOSION) {
                float sr_v = v->in.sample_rate > 0 ? (float)v->in.sample_rate : (float)r->param.sample_rate;
                float dt_v = (float)frames / (sr_v > 1000.0f ? sr_v : 48000.0f);
                float nl = 0.0f, nr = 0.0f;
                voice_pan_gains(r, m, v, cc, &nl, &nr);
                float near = nl > nr ? nl : nr;
                int sup = input_haptics_suppressed();
                int near_ok = audio_cat_vcm_gate(AUDIO_VCM_EXPLOSION, NULL, 0, near);
                if (v->rh_vcm_exp_state == 2) {
                    /* Expired echo tail: ignore. */
                } else if (sup || !near_ok) {
                    if (v->rh_vcm_fresh) {
                        /* TEMP_RH_VCM_DBG: remove before final build/commit */
                        static uint64_t dbg_skip_ns;
                        static int dbg_skip_n;
                        if (dbg_skip_n < 40 && (rh_now_ns < dbg_skip_ns || rh_now_ns - dbg_skip_ns >= 50000000ull)) {
                            dbg_skip_ns = rh_now_ns;
                            dbg_skip_n++;
                            const char *reason = sup ? "suppressed" : "far";
                            rt_log("[rh vcm dbg] exp skip reason=%s crc=%08x near=%.2f played=%llu sup=%d",
                                   reason, v->rh_crc, near, (unsigned long long)v->played, sup);
                        }
                        if (sup) v->rh_vcm_fresh = 0;
                    }
                    if (v->rh_vcm_exp_state == 1) {
                        v->rh_vcm_exp_age += dt_v;
                        if (sup || v->rh_vcm_exp_age >= 0.340f) v->rh_vcm_exp_state = 2;
                    }
                } else {
                    float pan_l = near > 1e-4f ? nl / near : 1.0f;
                    float pan_r = near > 1e-4f ? nr / near : 1.0f;
                    if (v->rh_vcm_exp_state == 0) {
                        v->rh_vcm_exp_state = 1;
                        v->rh_vcm_exp_age = 0.0f;
                        v->rh_vcm_fresh = 0;
                        double e_tot = 0.0;
                        for (int k = 0; k < frames; k++) {
                            for (int c = 0; c < cc; c++) {
                                float s = vs[c][k];
                                e_tot += (double)s * (double)s;
                            }
                        }
                        float rms = (float)sqrt(e_tot / (double)(frames * cc));
                        combat_vcm_arm_explosion(near, pan_l, pan_r, rh_now_ns, v->rh_crc, rms, v->played);
                    }
                    float win = 1.0f;
                    if (v->rh_vcm_exp_age >= 0.340f) {
                        win = 0.0f;
                        v->rh_vcm_exp_state = 2;
                    } else if (v->rh_vcm_exp_age > 0.140f) {
                        float u = (0.340f - v->rh_vcm_exp_age) / 0.200f;
                        win = u * u;
                    }
                    v->rh_vcm_exp_age += dt_v;
                    if (win > 0.0f) {
                        exp_voices++;
                        if (near > exp_max_near) exp_max_near = near;
                        float prox = win;
                        float gl = pan_l * prox;
                        float gr = pan_r * prox;
                        if (cc == 1) {
                            for (int k = 0; k < frames; k++) {
                                float x = vs[0][k];
                                exp_pcm[0][k] += x * gl;
                                exp_pcm[1][k] += x * gr;
                            }
                        } else {
                            for (int k = 0; k < frames; k++) {
                                exp_pcm[0][k] += vs[0][k] * gl;
                                exp_pcm[1][k] += vs[1][k] * gr;
                            }
                        }
                    }
                }
            } else if (v->rh_vcm == AUDIO_VCM_SURF_FAST || v->rh_vcm == AUDIO_VCM_SURF_EDGE ||
                       v->rh_vcm == AUDIO_VCM_RAIN || v->rh_vcm == AUDIO_VCM_DIVE_WIND ||
                       v->rh_vcm == AUDIO_VCM_RECALL_TICK) {
                int skip_cont = rh_suppressed ||
                                ((v->rh_vcm == AUDIO_VCM_SURF_FAST || v->rh_vcm == AUDIO_VCM_SURF_EDGE) && surf_air) ||
                                (v->rh_vcm == AUDIO_VCM_DIVE_WIND && !freefall_air);
                if (!skip_cont) {
                    float near = voice_near_gain(r, m, v, cc);
                    if (audio_cat_vcm_gate(v->rh_vcm, NULL, 0, near)) {
                        double e_tot = 0.0;
                        for (int k = 0; k < frames; k++) {
                            for (int c = 0; c < cc; c++) {
                                float sv = vs[c][k];
                                e_tot += (double)sv * (double)sv;
                            }
                        }
                        float rms = (float)sqrt(e_tot / (double)(frames * cc));
                        float lvl = rms * vcm_clampf(near, 0.25f, 1.35f);
                        if (v->rh_vcm == AUDIO_VCM_RAIN) {
                            if (lvl > rain_frame_lvl) rain_frame_lvl = lvl;
                        } else if (v->rh_vcm == AUDIO_VCM_DIVE_WIND) {
                            if (lvl > dive_frame_lvl) dive_frame_lvl = lvl;
                        } else if (v->rh_vcm == AUDIO_VCM_RECALL_TICK) {
                            recall_voices++;
                            if (lvl > recall_frame_lvl) recall_frame_lvl = lvl;
                        } else {
                            if (lvl > surf_frame_lvl) surf_frame_lvl = lvl;
                            if (v->rh_vcm == AUDIO_VCM_SURF_EDGE && lvl > 0.002f) surf_frame_edge = 1;
                            if (v->rh_vcm_mat != AUDIO_MAT_DEFAULT && lvl > 0.002f) surf_frame_mat = v->rh_vcm_mat;
                        }
                    }
                }
            } else if (v->rh_vcm_fresh) {
                uint8_t fresh = v->rh_vcm_fresh;
                int vcm_is_swing = (v->rh_vcm == AUDIO_VCM_SWING);
                int vcm_is_2d = (v->rh_vcm == AUDIO_VCM_UH_GRAB || v->rh_vcm == AUDIO_VCM_UH_GLUE ||
                                 v->rh_vcm == AUDIO_VCM_HORSE_STEP || v->rh_vcm == AUDIO_VCM_HORSE_SPUR ||
                                 v->rh_vcm == AUDIO_VCM_GLIDE_POP || v->rh_vcm == AUDIO_VCM_CLIMB_GRAB ||
                                 v->rh_vcm == AUDIO_VCM_PAD_TOGGLE || v->rh_vcm == AUDIO_VCM_ARROW_FUSE ||
                                 v->rh_vcm == AUDIO_VCM_STAMINA_LOW || v->rh_vcm == AUDIO_VCM_ABILITY_WHEEL ||
                                 v->rh_vcm == AUDIO_VCM_SENSOR);
                int vcm_is_loco = (v->rh_vcm == AUDIO_VCM_STEP_FAST || v->rh_vcm == AUDIO_VCM_STEP_SLOW ||
                                   v->rh_vcm == AUDIO_VCM_STEP_NAKED || v->rh_vcm == AUDIO_VCM_LAND ||
                                   v->rh_vcm == AUDIO_VCM_WATER || v->rh_vcm == AUDIO_VCM_WATER_DEEP || vcm_is_2d);
                int is_water_loco = (v->rh_vcm == AUDIO_VCM_WATER || v->rh_vcm == AUDIO_VCM_WATER_DEEP ||
                                     (v->rh_vcm == AUDIO_VCM_LAND && v->rh_vcm_mat == AUDIO_MAT_WATER));
                int is_water_splash = (v->rh_vcm == AUDIO_VCM_LAND && v->rh_vcm_mat == AUDIO_MAT_WATER) ||
                                      ((v->rh_vcm == AUDIO_VCM_WATER || v->rh_vcm == AUDIO_VCM_WATER_DEEP) &&
                                       (v->rh_vcm_sub == 1 || v->rh_vcm_sub == 2));
                int is_2c_foot = (v->rh_vcm == AUDIO_VCM_STEP_FAST || v->rh_vcm == AUDIO_VCM_STEP_SLOW ||
                                  v->rh_vcm == AUDIO_VCM_STEP_NAKED || v->rh_vcm == AUDIO_VCM_LAND || is_water_loco);
                int is_fuse_bond = ((v->rh_vcm == AUDIO_VCM_UH_GLUE && v->rh_vcm_sub == 2) ||
                                    v->rh_vcm == AUDIO_VCM_ARROW_FUSE);
                int is_ascend_grab = (v->rh_vcm == AUDIO_VCM_UH_GRAB && v->rh_vcm_sub >= 2 && v->rh_vcm_sub <= 5);
                int climb_reroute = on_climb &&
                    (v->rh_vcm == AUDIO_VCM_STEP_FAST || v->rh_vcm == AUDIO_VCM_STEP_SLOW ||
                     v->rh_vcm == AUDIO_VCM_STEP_NAKED || v->rh_vcm == AUDIO_VCM_LAND);
                int is_pad_toggle = (v->rh_vcm == AUDIO_VCM_PAD_TOGGLE);
                int is_sensor = (v->rh_vcm == AUDIO_VCM_SENSOR);
                /* Unconditionally respect game audio/haptics mute for sensor pings (100%). */
                int gate_ok = (v->rh_vcm == AUDIO_VCM_ABILITY_WHEEL || v->rh_vcm == AUDIO_VCM_HAZARD_ENV) ? 0
                            : is_pad_toggle ? (input_haptics_ui_allowed() && !menu_cursor_pouch())
                            : is_sensor ? (input_haptics_sensor_on() && !rh_suppressed && input_audio_vcm_gain() > 0.001f)
                            : (is_ascend_grab || is_fuse_bond) ? !ascend_sup
                            : (vcm_is_swing || vcm_is_loco) ? (input_audio_vcm_gain() > 0.001f) : !rh_suppressed;
                if (is_water_loco && !is_water_splash && player_swimming) gate_ok = 0;
                if (is_2c_foot && surf_air && !climb_reroute && v->rh_vcm != AUDIO_VCM_LAND && !is_water_splash) gate_ok = 0;
                if ((v->rh_vcm == AUDIO_VCM_STEP_FAST || v->rh_vcm == AUDIO_VCM_STEP_SLOW ||
                     v->rh_vcm == AUDIO_VCM_STEP_NAKED) && surf_active) gate_ok = 0;
                if (v->rh_vcm == AUDIO_VCM_HORSE_SPUR && !player_riding)
                    gate_ok = 0;
                if (v->rh_vcm == AUDIO_VCM_HORSE_STEP && player_riding && !(v->rh_vcm_sub & 0x40))
                    gate_ok = 0;
                int climb_mode = input_haptics_climb_mode();
                int climb_allowed = (climb_mode == INPUT_HAPTICS_LOCO_ALWAYS) ||
                                    (climb_mode == INPUT_HAPTICS_LOCO_SPRINT && player_sprinting);
                if (v->rh_vcm == AUDIO_VCM_CLIMB_GRAB) {
                    if (!climb_allowed || !on_climb ||
                        (((v->rh_vcm_sub & 0x30) == 0x30) && !player_climbing)) {
                        gate_ok = 0;
                    }
                }
                if (climb_reroute && !climb_allowed) {
                    gate_ok = 0;
                }
                if (v->rh_vcm == AUDIO_VCM_LAND && !climb_reroute && (player_climbing || player_ladder)) {
                    gate_ok = 0;
                }
                if (is_2c_foot && !is_water_loco && !climb_reroute && v->rh_vcm != AUDIO_VCM_LAND &&
                    (player_riding || player_gliding || player_swimming)) {
                    gate_ok = 0;
                }
                if (v->rh_vcm == AUDIO_VCM_ARROW_FUSE && !(player_bow_aiming || input_player_bow_recent())) {
                    gate_ok = 0;
                }
                int walk_mode = input_haptics_walk_mode();
                if (gate_ok && !is_water_loco && !climb_reroute &&
                    (v->rh_vcm == AUDIO_VCM_STEP_FAST || v->rh_vcm == AUDIO_VCM_STEP_SLOW ||
                     v->rh_vcm == AUDIO_VCM_STEP_NAKED) &&
                    (walk_mode == INPUT_HAPTICS_LOCO_OFF ||
                     (walk_mode == INPUT_HAPTICS_LOCO_SPRINT &&
                      (v->rh_vcm == AUDIO_VCM_STEP_SLOW || !player_sprinting)))) {
                    gate_ok = 0;
                    /* TEMP_RH_VCM_DBG: remove before final build/commit */
                    static uint64_t dbg_jog_ns;
                    static int dbg_jog_n;
                    if (dbg_jog_n < 30 && (rh_now_ns < dbg_jog_ns || rh_now_ns - dbg_jog_ns >= 350000000ull)) {
                        dbg_jog_ns = rh_now_ns;
                        dbg_jog_n++;
                        rt_log("[rh vcm dbg] 2c step skip reason=%s vcm=%s mat=%s sub=%u",
                               v->rh_vcm == AUDIO_VCM_STEP_SLOW ? "walk_slow" : "not_sprinting",
                               vcm_kind_name(v->rh_vcm), vcm_mat_name(v->rh_vcm_mat), (unsigned)v->rh_vcm_sub);
                    }
                }
                if (!gate_ok && is_water_loco) {
                    /* TEMP_RH_VCM_DBG: remove before final build/commit */
                    static uint64_t dbg_wg_ns;
                    static int dbg_wg_n;
                    if (dbg_wg_n < 40 && (rh_now_ns < dbg_wg_ns || rh_now_ns - dbg_wg_ns >= 80000000ull)) {
                        dbg_wg_ns = rh_now_ns;
                        dbg_wg_n++;
                        const char *reason = (player_swimming && !is_water_splash) ? "swimming"
                                           : (surf_air && v->rh_vcm != AUDIO_VCM_LAND && !is_water_splash) ? "airborne"
                                           : "suppressed_or_ducked";
                        rt_log("[rh vcm dbg] 2c water skip reason=%s vcm=%s crc=%08x",
                               reason, vcm_kind_name(v->rh_vcm), v->rh_crc);
                    }
                    v->rh_vcm_fresh = 0;
                } else if (gate_ok) {
                    double e_tot = 0.0, e_l = 0.0, e_r = 0.0;
                    float pk = 0.0f;
                    int zc_cnt = 0;
                    for (int k = 0; k < frames; k++) {
                        for (int c = 0; c < cc; c++) {
                            float s = vs[c][k];
                            e_tot += (double)s * (double)s;
                            float a = fabsf(s);
                            if (a > pk) pk = a;
                        }
                        if (k > 0 && ((vs[0][k - 1] < 0.0f) != (vs[0][k] < 0.0f))) zc_cnt++;
                        if (cc >= 2) {
                            e_l += (double)vs[0][k] * (double)vs[0][k];
                            e_r += (double)vs[1][k] * (double)vs[1][k];
                        }
                    }
                    float rms = (float)sqrt(e_tot / (double)(frames * cc));
                    float zcr = frames > 1 ? (float)zc_cnt / (float)(frames - 1) : 0.0f;
                    int is_adj_foliage = (v->rh_vcm == AUDIO_VCM_HIT_LIGHT && v->rh_vcm_sub == 1);
                    int is_bush_sprint = (v->rh_vcm == AUDIO_VCM_HIT_LIGHT && v->rh_vcm_sub == 2);
                    int sprint_or_dash_ctx = player_sprinting ||
                                             (g_combat_vcm.sprint_last_ns != 0 && rh_now_ns >= g_combat_vcm.sprint_last_ns &&
                                              rh_now_ns - g_combat_vcm.sprint_last_ns < 550000000ull) ||
                                             (g_combat_vcm.dash_last_ns != 0 && rh_now_ns >= g_combat_vcm.dash_last_ns &&
                                              rh_now_ns - g_combat_vcm.dash_last_ns < 550000000ull) ||
                                             (g_combat_vcm.swing_last_ns != 0 && rh_now_ns >= g_combat_vcm.swing_last_ns &&
                                              rh_now_ns - g_combat_vcm.swing_last_ns < 450000000ull);
                    int bush_sprint_bypass = is_bush_sprint && sprint_or_dash_ctx;
                    int foliage_bypass = 0;
                    float pre_thr = (is_adj_foliage || bush_sprint_bypass) ? 0.0006f
                                  : (v->rh_vcm == AUDIO_VCM_LAND) ? 0.0015f : 0.003f;
                    uint64_t pre_cap = (uint64_t)frames * ((is_adj_foliage || bush_sprint_bypass) ? 10ull
                                                         : (v->rh_vcm == AUDIO_VCM_LAND ? 8ull : 4ull));
                    int is_combat_deferred = (v->rh_vcm == AUDIO_VCM_HIT || v->rh_vcm == AUDIO_VCM_HIT_LIGHT ||
                                              v->rh_vcm == AUDIO_VCM_BREAK || v->rh_vcm == AUDIO_VCM_SWING);
                    int foliage_move_ctx = (player_moving || player_sprinting || player_weapon_drawn ||
                                            (g_combat_vcm.move_last_ns != 0 && rh_now_ns >= g_combat_vcm.move_last_ns &&
                                             rh_now_ns - g_combat_vcm.move_last_ns < 650000000ull) ||
                                            (g_combat_vcm.sprint_last_ns != 0 && rh_now_ns >= g_combat_vcm.sprint_last_ns &&
                                             rh_now_ns - g_combat_vcm.sprint_last_ns < 650000000ull) ||
                                            (g_combat_vcm.dash_last_ns != 0 && rh_now_ns >= g_combat_vcm.dash_last_ns &&
                                             rh_now_ns - g_combat_vcm.dash_last_ns < 550000000ull) ||
                                            (g_combat_vcm.swing_last_ns != 0 && rh_now_ns >= g_combat_vcm.swing_last_ns &&
                                             rh_now_ns - g_combat_vcm.swing_last_ns < 650000000ull));
                    foliage_bypass = (is_adj_foliage && foliage_move_ctx) || bush_sprint_bypass;
                    float live_near_all = voice_near_gain(r, m, v, cc);
                    if (live_near_all > v->rh_vcm_near) v->rh_vcm_near = live_near_all;
                    int immediate_2d = (v->rh_vcm == AUDIO_VCM_UH_GRAB || v->rh_vcm == AUDIO_VCM_UH_GLUE ||
                                        v->rh_vcm == AUDIO_VCM_HORSE_SPUR || v->rh_vcm == AUDIO_VCM_GLIDE_POP ||
                                        v->rh_vcm == AUDIO_VCM_CLIMB_GRAB || v->rh_vcm == AUDIO_VCM_PAD_TOGGLE ||
                                        v->rh_vcm == AUDIO_VCM_ARROW_FUSE || v->rh_vcm == AUDIO_VCM_STAMINA_LOW ||
                                        v->rh_vcm == AUDIO_VCM_ABILITY_WHEEL || v->rh_vcm == AUDIO_VCM_SENSOR ||
                                        climb_reroute);
                    if (is_bush_sprint && !sprint_or_dash_ctx) {
                        v->rh_vcm_fresh = 0;
                    } else if (is_combat_deferred && !foliage_bypass &&
                               v->rh_vcm_near < 0.05f && v->played < pre_cap) {
                        /* Wait briefly for spatial mix gain to ramp in before gating/triggering. */
                    } else if ((v->rh_vcm == AUDIO_VCM_HIT_LIGHT || (vcm_is_loco && !is_water_loco && !immediate_2d)) &&
                               rms < pre_thr && v->played < pre_cap) {
                        /* Pre-roll leading silence: wait for audible contact before firing snap/step/land. */
                    } else if (v->rh_vcm == AUDIO_VCM_CLIMB_GRAB && rms < 0.003f && pk < 0.010f &&
                               v->rh_vcm_near < 0.05f && v->played < pre_cap) {
                        /* Wait briefly for quiet/ramp-in climb voice before discarding. */
                    } else {
                        v->rh_vcm_fresh = 0;
                        if (vcm_is_loco) {
                            float fire_thr = (v->rh_vcm == AUDIO_VCM_LAND) ? 0.0008f : 0.0015f;
                            if (is_water_loco || immediate_2d || rms >= fire_thr) {
                                float trig_rms = is_fuse_bond ? fmaxf(rms, fmaxf(pk * 0.65f, 0.03f))
                                               : (is_water_loco || immediate_2d) ? fmaxf(rms, 0.025f) : rms;
                                float trig_near = is_ascend_grab ? fmaxf(v->rh_vcm_near, 0.65f) : v->rh_vcm_near;
                                int trig_kind = climb_reroute ? AUDIO_VCM_CLIMB_GRAB : v->rh_vcm;
                                uint8_t trig_sub = climb_reroute ? (uint8_t)(v->rh_vcm_sub & 0x03) : v->rh_vcm_sub;
                                if (trig_kind == AUDIO_VCM_CLIMB_GRAB) {
                                    if (!climb_reroute && (trig_sub & 0x04) != 0 && on_climb) {
                                        g_combat_vcm.climb_audio_ns = rh_now_ns;
                                    }
                                    if (v->rh_vcm_mat != AUDIO_MAT_DEFAULT && v->rh_vcm_mat != AUDIO_MAT_WATER) {
                                        g_combat_vcm.last_climb_mat = v->rh_vcm_mat;
                                    }
                                    if ((trig_sub & 0x03) == 0 && cc >= 2) {
                                        float rms_l = (float)sqrt(e_l / (double)frames);
                                        float rms_r = (float)sqrt(e_r / (double)frames);
                                        if (rms_l > rms_r * 1.18f) trig_sub |= 1;
                                        else if (rms_r > rms_l * 1.18f) trig_sub |= 2;
                                    }
                                    if (player_climb_dash) trig_sub |= 0x08;
                                    if (player_ladder) trig_sub |= 0x40;
                                }
                                if (trig_kind == AUDIO_VCM_GLIDE_POP && trig_sub == 0) {
                                    trig_sub = (player_gliding && g_combat_vcm.glide_wind_live) ? 3
                                             : (!player_gliding && g_combat_vcm.glide_wind_live) ? 2 : 1;
                                }
                                if (trig_kind == AUDIO_VCM_HORSE_STEP) {
                                    int is_pl_mount = (trig_sub & 0x40) != 0;
                                    int owned = (player_riding && is_pl_mount) ? 1 : 0;
                                    float energy = 0.65f * trig_rms + 0.35f * pk;
                                    float score = trig_near * (0.65f + 2.5f * energy) + (owned ? 0.65f : 0.0f);
                                    if (!horse_cand_valid || score > horse_cand_score) {
                                        horse_cand_valid = 1;
                                        horse_cand_score = score;
                                        horse_cand_mat = v->rh_vcm_mat;
                                        horse_cand_sub = trig_sub;
                                        horse_cand_near = trig_near;
                                        horse_cand_rms = trig_rms;
                                        horse_cand_pk = pk;
                                        horse_cand_owned = owned;
                                    }
                                } else {
                                    combat_vcm_trigger_loco_ex(trig_kind, v->rh_vcm_mat, trig_sub, trig_near,
                                                               trig_rms, pk, 1, player_sprinting, rh_now_ns);
                                }
                                if (is_water_loco && g_combat_vcm.water_last_ns == rh_now_ns) {
                                    water_frame_lvl = 0.0f;
                                    for (int j = 0; j < r->param.voice_count; j++) {
                                        if (j != i && r->voices[j].rh_vcm_exp_state == 1 &&
                                            (r->voices[j].rh_vcm == AUDIO_VCM_WATER ||
                                             r->voices[j].rh_vcm == AUDIO_VCM_WATER_DEEP)) {
                                            r->voices[j].rh_vcm_exp_state = 2;
                                        }
                                    }
                                }
                                if (v->rh_vcm == AUDIO_VCM_WATER || v->rh_vcm == AUDIO_VCM_WATER_DEEP) {
                                    v->rh_vcm_exp_state = 1;
                                    v->rh_vcm_exp_age = 0.0f;
                                }
                            }
                        } else if (foliage_bypass
                                       ? (rms >= 0.0004f || pk >= 0.002f)
                                       : (!(is_combat_deferred &&
                                            !audio_cat_vcm_gate(v->rh_vcm, NULL,
                                                                (v->rh_vcm == AUDIO_VCM_HIT_LIGHT) && foliage_move_ctx,
                                                                v->rh_vcm_near)) &&
                                          !(v->rh_vcm == AUDIO_VCM_HIT_LIGHT && rms < 0.0008f && pk < 0.003f))) {
                            float l_bal = 1.0f, r_bal = 1.0f;
                            if (cc >= 2) {
                                float rms_l = (float)sqrt(e_l / (double)frames);
                                float rms_r = (float)sqrt(e_r / (double)frames);
                                float hi = rms_l > rms_r ? rms_l : rms_r;
                                if (hi > 1e-4f) {
                                    l_bal = vcm_clampf(rms_l / hi, 0.72f, 1.0f);
                                    r_bal = vcm_clampf(rms_r / hi, 0.72f, 1.0f);
                                }
                            }
                            float pcm_scale = vcm_clampf(rms * 8.0f + pk * 1.8f, 0.24f, 0.88f);
                            float hit_near = ((is_adj_foliage || bush_sprint_bypass) && v->rh_vcm_near < pcm_scale)
                                                 ? pcm_scale
                                                 : v->rh_vcm_near;
                            int eff_mat = v->rh_vcm_mat;
                            if (v->rh_vcm == AUDIO_VCM_HIT_LIGHT) {
                                eff_mat = AUDIO_MAT_SOFT;
                            } else if (eff_mat == AUDIO_MAT_DEFAULT &&
                                       (v->rh_vcm == AUDIO_VCM_HIT || v->rh_vcm == AUDIO_VCM_BREAK)) {
                                eff_mat = (zcr >= 0.085f) ? AUDIO_MAT_HARD
                                        : (zcr <= 0.040f) ? AUDIO_MAT_MED : AUDIO_MAT_DEFAULT;
                            }
                            int trig_hint = bush_sprint_bypass ? 2 : (fresh == 2 ? 1 : 0);
                            combat_vcm_trigger(v->rh_vcm, eff_mat, trig_hint, hit_near, rms, l_bal, r_bal,
                                               rh_now_ns, v->rh_crc);
                        }
                    }
                } else {
                    v->rh_vcm_fresh = 0;
                }
            }
            if ((v->rh_vcm == AUDIO_VCM_WATER || v->rh_vcm == AUDIO_VCM_WATER_DEEP) &&
                v->rh_vcm_exp_state == 1 && !rh_suppressed && !player_swimming && !surf_air) {
                float sr_v = v->in.sample_rate > 0 ? (float)v->in.sample_rate : (float)r->param.sample_rate;
                float dt_v = (float)frames / (sr_v > 1000.0f ? sr_v : 48000.0f);
                float max_age = (v->rh_vcm == AUDIO_VCM_WATER_DEEP) ? 0.115f : 0.065f;
                float full_age = (v->rh_vcm == AUDIO_VCM_WATER_DEEP) ? 0.055f : 0.032f;
                float win = 1.0f;
                if (v->rh_vcm_exp_age >= max_age) {
                    win = 0.0f;
                    v->rh_vcm_exp_state = 2;
                } else if (v->rh_vcm_exp_age > full_age) {
                    float u = (max_age - v->rh_vcm_exp_age) / (max_age - full_age);
                    win = u * u;
                }
                v->rh_vcm_exp_age += dt_v;
                if (win > 0.0f) {
                    double e_tot = 0.0;
                    float pk = 0.0f;
                    for (int k = 0; k < frames; k++) {
                        for (int c = 0; c < cc; c++) {
                            float s = vs[c][k];
                            e_tot += (double)s * (double)s;
                            float a = fabsf(s);
                            if (a > pk) pk = a;
                        }
                    }
                    float w_rms = (float)sqrt(e_tot / (double)(frames * cc));
                    float lvl = (0.60f * w_rms + 0.40f * pk) * vcm_clampf(v->rh_vcm_near, 0.25f, 1.35f) * win;
                    if (lvl > water_frame_lvl) water_frame_lvl = lvl;
                }
            }
            int slip_climb_mode = input_haptics_climb_mode();
            int slip_climb_ok = (slip_climb_mode == INPUT_HAPTICS_LOCO_ALWAYS) ||
                                (slip_climb_mode == INPUT_HAPTICS_LOCO_SPRINT && player_sprinting);
            if (slip_climb_ok && v->rh_vcm == AUDIO_VCM_CLIMB_GRAB && ((v->rh_vcm_sub & 0x30) == 0x30) &&
                player_climbing && !rh_suppressed && !surf_active) {
                float near = voice_near_gain(r, m, v, cc);
                if (audio_cat_vcm_gate(AUDIO_VCM_CLIMB_GRAB, NULL, 0, near)) {
                    double e_tot = 0.0;
                    float pk = 0.0f;
                    for (int k = 0; k < frames; k++) {
                        for (int c = 0; c < cc; c++) {
                            float sv = vs[c][k];
                            e_tot += (double)sv * (double)sv;
                            float a = fabsf(sv);
                            if (a > pk) pk = a;
                        }
                    }
                    float rms = (float)sqrt(e_tot / (double)(frames * cc));
                    float lvl = (0.60f * rms + 0.40f * pk) * vcm_clampf(near, 0.35f, 1.35f);
                    if (lvl > climb_slip_frame_lvl) climb_slip_frame_lvl = lvl;
                }
            }
            if (rh != RENHDRUM_SND_NONE && input_haptics_extended() && input_haptics_speaker_on()) {
                float mix_g = voice_near_gain(r, m, v, cc);
                int mask = rh_effective_audio_route(rh);
                if ((mask & RENHDRUM_ROUTE_PAD) && mix_g >= 0.02f) {
                    float mono[MAX_FRAME];
                    float g = vcm_clampf(mix_g, 0.0f, 1.0f);
                    /* RenHDrum 0.7.2 halved speaker full-scale (0.5); compensate 2x with smooth soft-limiting. */
                    const int spk_comp = (rh_dll_version() >= 0x000702u);
                    const float g_eff = spk_comp ? (g * 2.0f) : g;
                    float pk = 0.0f;
                    const float inv_cc = g_eff / (float)cc;
                    if (cc == 1) {
                        for (int k = 0; k < frames; k++) {
                            float s = vs[0][k] * g_eff;
                            float a = fabsf(s);
                            if (spk_comp && a > 0.75f) {
                                float ex = a - 0.75f;
                                a = 0.75f + 0.25f * (ex / (0.25f + ex));
                                s = (s < 0.0f) ? -a : a;
                            }
                            mono[k] = s;
                            if (a > pk) pk = a;
                        }
                    } else {
                        for (int k = 0; k < frames; k++) {
                            float sum = 0.0f;
                            for (int c = 0; c < cc; c++) sum += vs[c][k];
                            float s = sum * inv_cc;
                            float a = fabsf(s);
                            if (spk_comp && a > 0.75f) {
                                float ex = a - 0.75f;
                                a = 0.75f + 0.25f * (ex / (0.25f + ex));
                                s = (s < 0.0f) ? -a : a;
                            }
                            mono[k] = s;
                            if (a > pk) pk = a;
                        }
                    }
                    if (pk >= 0.0005f) {
                        int pushed = rh_game_audio_push((uint32_t)(i + 1), rh, mono, (size_t)frames, 1,
                                                        (int)r->param.sample_rate);
                        {
                            /* TEMP_RH_VCM_DBG: remove before final build/commit */
                            static uint64_t dbg_spk_ns;
                            static int dbg_spk_n;
                            if (dbg_spk_n < 24 && (rh_now_ns < dbg_spk_ns || rh_now_ns - dbg_spk_ns >= 250000000ull)) {
                                char snm[128] = "";
                                if (v->rh_crc != 0) rh_sound_name_of(v->rh_crc, snm, sizeof snm);
                                dbg_spk_ns = rh_now_ns;
                                dbg_spk_n++;
                                rt_log("[rh vcm dbg] spk push name='%s' cls=%s mix=%.2f pk=%.3f routing=%d raw_mask=0x%x eff_mask=0x%x pushed=%d",
                                       snm[0] ? snm : "?", rh_class_name(rh), mix_g, pk, input_speaker_routing(),
                                       rh_game_audio_route(rh), mask, pushed);
                            }
                        }
                        if (rh_snd_log_enabled()) {
                            plat_mutex_lock(&rh_log_lock);
                            rh_log_pushed_frames += (uint64_t)frames;
                            plat_mutex_unlock(&rh_log_lock);
                        }
                    }
                }
                if (!(mask & RENHDRUM_ROUTE_MAIN)) vvol = 0.0f;
            }
        }
#endif
        if (v->in.splitter_id != SPLITTER_UNUSED && v->in.splitter_id < (uint32_t)m->nsplit) {
            const SplitInfo *s = &m->split[v->in.splitter_id];
            for (int c = 0; c < cc; c++) for (int k = c; k < s->ndest; k += cc) {
                SplitDest *d = &m->dest[s->ids[k]];
                if (!d->used || !mix_valid(r, d->dest)) continue;
                const float *source=splitter_filter(d,vs[c],filtered,frames);
                for (int b = 0; b < r->mixes[d->dest].buffer_count && b < 24; b++) accumulate(m, m->offset[d->dest] + b, source, d->vol[b] * vvol, frames);
            }
        } else if (mix_valid(r, v->in.mix_id)) {
            for (int c = 0; c < cc; c++) {
                int32_t id = v->in.channel_ids[c]; if (id < 0 || id >= r->param.voice_count * 6) continue;
                const AudrenChannelIn *ch = &r->channels[id];
                for (int b = 0; b < r->mixes[v->in.mix_id].buffer_count && b < 24; b++) accumulate(m, m->offset[v->in.mix_id] + b, vs[c], ch->mix[b] * vvol, frames);
            }
        }
    }
#ifdef _WIN32
    if (rh_on) {
        for (int h = AUDIO_HAZARD_GLOOM; h <= AUDIO_HAZARD_SHOCK; h++) {
            uint32_t bit = 1u << h;
            if (haz_live_mask & bit) {
                atomic_store_explicit(&g_hazard_ns[h], rh_now_ns, memory_order_release);
                audio_hazard_supersede(h, rh_now_ns, haz_live_mask);
            } else if (!(haz_started_mask & bit)) {
                uint64_t cur_t = atomic_load_explicit(&g_hazard_ns[h], memory_order_acquire);
                if (cur_t != 0) {
                    if (!(g_haz_prev_oneshot_mask & bit)) {
                        /* Looping / spatial / BGM hazard voice stopped, reset, left range, or fell silent: clear immediately. */
                        atomic_store_explicit(&g_hazard_ns[h], 0, memory_order_release);
                    } else {
                        /* Discrete player-hit oneshot voice ended: cap remaining hold to <= 160 ms (brief shock/hit flash). */
                        uint64_t ttl = audio_hazard_ttl_ns(h);
                        uint64_t max_rem = (h == AUDIO_HAZARD_SHOCK) ? 140000000ull : 160000000ull;
                        if (ttl > max_rem && rh_now_ns > ttl - max_rem) {
                            uint64_t cap_t = rh_now_ns - (ttl - max_rem);
                            if (cur_t > cap_t) {
                                atomic_store_explicit(&g_hazard_ns[h], cap_t, memory_order_release);
                            }
                        }
                    }
                }
            }
        }
        atomic_store_explicit(&g_hazard_live_mask, haz_live_mask, memory_order_release);
        g_haz_prev_live_mask = haz_live_mask;
        g_haz_prev_oneshot_mask = (g_haz_prev_oneshot_mask & haz_started_mask) | haz_oneshot_mask;
    }
    if (rh_on) {
        uint32_t step_seq = input_ability_wheel_step_seq();
        uint32_t conf_seq = input_ability_wheel_confirm_seq();
        if (ui_haptics_ok) {
            if (conf_seq != g_combat_vcm.wheel_last_confirm_seq) {
                g_combat_vcm.wheel_last_confirm_seq = conf_seq;
                g_combat_vcm.wheel_last_step_seq = step_seq;
                combat_vcm_trigger_2d(AUDIO_VCM_ABILITY_WHEEL, AUDIO_MAT_DEFAULT, 2, 1.0f, 0.16f, 0.30f, 1, rh_now_ns);
            } else if (step_seq != g_combat_vcm.wheel_last_step_seq) {
                g_combat_vcm.wheel_last_step_seq = step_seq;
                combat_vcm_trigger_2d(AUDIO_VCM_ABILITY_WHEEL, AUDIO_MAT_DEFAULT, 1, 1.0f, 0.08f, 0.15f, 1, rh_now_ns);
            }
        } else {
            g_combat_vcm.wheel_last_step_seq = step_seq;
            g_combat_vcm.wheel_last_confirm_seq = conf_seq;
        }
    }
    if (rh_on && horse_cand_valid) {
        if (player_riding) {
            int mount_recent = (g_combat_vcm.horse_mount_ns != 0 && rh_now_ns >= g_combat_vcm.horse_mount_ns &&
                                rh_now_ns - g_combat_vcm.horse_mount_ns < 2500000000ull);
            float mount_floor = mount_recent ? fmaxf(0.42f, g_combat_vcm.horse_mount_near * 0.72f) : 0.42f;
            if (horse_cand_owned && horse_cand_near >= mount_floor) {
                float alpha = (horse_cand_near > g_combat_vcm.horse_mount_near) ? 0.55f : 0.08f;
                g_combat_vcm.horse_mount_near = mount_recent
                    ? (g_combat_vcm.horse_mount_near + alpha * (horse_cand_near - g_combat_vcm.horse_mount_near))
                    : horse_cand_near;
                g_combat_vcm.horse_mount_ns = rh_now_ns;
                combat_vcm_trigger_loco_ex(AUDIO_VCM_HORSE_STEP, horse_cand_mat, horse_cand_sub,
                                           horse_cand_near, horse_cand_rms, horse_cand_pk, 1, 0, rh_now_ns);
            }
        } else {
            combat_vcm_trigger_loco_ex(AUDIO_VCM_HORSE_STEP, horse_cand_mat, horse_cand_sub,
                                       horse_cand_near, horse_cand_rms, horse_cand_pk, 0, 0, rh_now_ns);
        }
    }
    if (rh_on) {
        if (recall_voices > 0 && !rh_suppressed && input_audio_vcm_gain() > 0.001f) {
            if (recall_frame_lvl > g_combat_vcm.recall_base_ema * 1.45f && recall_frame_lvl >= 0.012f) {
                combat_vcm_trigger_loco(AUDIO_VCM_RECALL_TICK, AUDIO_MAT_HARD, 0, 0.85f,
                                        recall_frame_lvl, 0, rh_now_ns);
            }
            g_combat_vcm.recall_base_ema += 0.18f * (recall_frame_lvl - g_combat_vcm.recall_base_ema);
        } else {
            g_combat_vcm.recall_base_ema = 0.0f;
        }
    }
    if (rh_on && !rh_suppressed && !player_swimming && !surf_active && input_audio_vcm_gain() > 0.001f) {
        if (player_gliding || air_fall_ms >= 140) g_combat_vcm.real_air_ns = rh_now_ns;
        if (player_landing && !g_combat_vcm.prev_verb_land && g_combat_vcm.real_air_ns != 0 &&
            rh_now_ns >= g_combat_vcm.real_air_ns && (rh_now_ns - g_combat_vcm.real_air_ns) < 450000000ull) {
            g_combat_vcm.land_fb_pending = 1;
            g_combat_vcm.land_fb_due_ns = rh_now_ns + 45000000ull;
        }
        if (g_combat_vcm.land_fb_pending && rh_now_ns >= g_combat_vcm.land_fb_due_ns) {
            g_combat_vcm.land_fb_pending = 0;
            int recent_land = g_combat_vcm.land_last_ns != 0 && rh_now_ns >= g_combat_vcm.land_last_ns &&
                              (rh_now_ns - g_combat_vcm.land_last_ns) < 180000000ull;
            int recent_water = g_combat_vcm.water_last_ns != 0 && rh_now_ns >= g_combat_vcm.water_last_ns &&
                               (rh_now_ns - g_combat_vcm.water_last_ns) < 180000000ull;
            if (!recent_land && !recent_water) {
                int fb_mat = g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED;
                combat_vcm_trigger_loco(AUDIO_VCM_LAND, fb_mat, 0, 0.70f, 0.03f, player_sprinting, rh_now_ns);
            }
        }
        if (player_jumping && !g_combat_vcm.prev_jumping && !player_riding && !player_gliding && !on_climb) {
            int fb_mat = g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED;
            combat_vcm_trigger_jump(fb_mat, rh_now_ns);
        }
        if (player_sprinting && !g_combat_vcm.prev_sprinting && !surf_air) {
            int fb_mat = g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED;
            combat_vcm_trigger_dash(fb_mat, rh_now_ns);
        }
        if (player_gliding && !g_combat_vcm.prev_gliding) {
            if (g_combat_vcm.glide_pop_ns == 0 || rh_now_ns < g_combat_vcm.glide_pop_ns ||
                rh_now_ns - g_combat_vcm.glide_pop_ns >= 120000000ull) {
                combat_vcm_trigger_loco(AUDIO_VCM_GLIDE_POP, AUDIO_MAT_SOFT, 1, 0.85f, 0.04f, 0, rh_now_ns);
            }
        } else if (!player_gliding && g_combat_vcm.prev_gliding && surf_air && !player_landing) {
            if (g_combat_vcm.glide_pop_ns == 0 || rh_now_ns < g_combat_vcm.glide_pop_ns ||
                rh_now_ns - g_combat_vcm.glide_pop_ns >= 120000000ull) {
                combat_vcm_trigger_loco(AUDIO_VCM_GLIDE_POP, AUDIO_MAT_SOFT, 2, 0.85f, 0.03f, 0, rh_now_ns);
            }
        }
        int fb_climb_mode = input_haptics_climb_mode();
        int fb_climb_ok = (fb_climb_mode == INPUT_HAPTICS_LOCO_ALWAYS) ||
                          (fb_climb_mode == INPUT_HAPTICS_LOCO_SPRINT && player_sprinting);
        if (fb_climb_ok && on_climb && !g_combat_vcm.prev_climbing) {
            if (g_combat_vcm.climb_last_ns == 0 || rh_now_ns < g_combat_vcm.climb_last_ns ||
                rh_now_ns - g_combat_vcm.climb_last_ns >= 90000000ull) {
                int fb_mat = g_combat_vcm.last_climb_mat ? g_combat_vcm.last_climb_mat
                           : (g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED);
                combat_vcm_trigger_loco(AUDIO_VCM_CLIMB_GRAB, fb_mat, player_ladder ? 0x40 : 0,
                                        0.90f, 0.04f, 0, rh_now_ns);
            }
        }
        if (fb_climb_ok && player_climb_dash && !g_combat_vcm.prev_climb_dash && on_climb) {
            int fb_mat = g_combat_vcm.last_climb_mat ? g_combat_vcm.last_climb_mat
                       : (g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED);
            combat_vcm_trigger_loco(AUDIO_VCM_CLIMB_GRAB, fb_mat, 0x08 | (player_ladder ? 0x40 : 0),
                                    0.90f, 0.04f, 0, rh_now_ns);
        }
        if (fb_climb_ok && g_combat_vcm.prev_climbing && !player_climbing && !player_ladder &&
            surf_air && !player_gliding && !player_landing) {
            int fb_mat = g_combat_vcm.last_climb_mat ? g_combat_vcm.last_climb_mat
                       : (g_combat_vcm.last_ground_mat ? g_combat_vcm.last_ground_mat : AUDIO_MAT_MED);
            combat_vcm_trigger_climb_detach(fb_mat, player_low_stamina, rh_now_ns);
        }
        g_combat_vcm.prev_verb_land = player_landing;
        g_combat_vcm.prev_gliding = player_gliding;
        g_combat_vcm.prev_jumping = player_jumping;
        g_combat_vcm.prev_sprinting = player_sprinting;
        g_combat_vcm.prev_climbing = (player_climbing || player_ladder);
        g_combat_vcm.prev_climb_dash = player_climb_dash;
    } else {
        g_combat_vcm.land_fb_pending = 0;
        g_combat_vcm.prev_verb_land = 0;
        g_combat_vcm.prev_gliding = 0;
        g_combat_vcm.prev_jumping = 0;
        g_combat_vcm.prev_sprinting = 0;
        g_combat_vcm.prev_climbing = 0;
        g_combat_vcm.prev_climb_dash = 0;
    }
    if (rh_on && !rh_suppressed && player_low_stamina && input_audio_vcm_gain() > 0.001f &&
        (!g_combat_vcm.loco_active || g_combat_vcm.loco_kind == AUDIO_VCM_STAMINA_LOW)) {
        int on_wall = (player_climbing || player_ladder);
        uint64_t gap = g_combat_vcm.stamina_beat
            ? (on_wall ? 320000000ull : 360000000ull)
            : (on_wall ? 160000000ull : 180000000ull);
        if (g_combat_vcm.stamina_low_ns == 0 || rh_now_ns < g_combat_vcm.stamina_low_ns ||
            rh_now_ns - g_combat_vcm.stamina_low_ns >= gap) {
            g_combat_vcm.stamina_beat = !g_combat_vcm.stamina_beat;
            combat_vcm_trigger_loco(AUDIO_VCM_STAMINA_LOW, AUDIO_MAT_DEFAULT, on_wall ? 1 : 0,
                                    1.0f, 0.04f, 0, rh_now_ns);
        }
    }
    float glide_gust_lvl = fmaxf(glide_phys_gust, vcm_clampf(glide_gust_snd_lvl * 12.0f, 0.0f, 1.0f));
    float glide_pan_frame = (glide_l_lvl + glide_r_lvl) > 1e-4f
        ? vcm_clampf((glide_r_lvl - glide_l_lvl) / (glide_l_lvl + glide_r_lvl), -1.0f, 1.0f)
        : 0.0f;
    combat_vcm_step(rh_on, (float)frames / (float)r->param.sample_rate,
                    (float)r->param.sample_rate, exp_pcm, frames, exp_voices, exp_max_near,
                    surf_frame_lvl, surf_frame_edge, surf_frame_mat, surf_active, surf_air, surf_speed,
                    rain_frame_lvl, water_frame_lvl, uh_hum_frame_lvl, uh_hum_frame_sub, glide_frame_lvl,
                    glide_gust_lvl, glide_pan_frame, arrow_fuse_frame_lvl, arrow_fuse_frame_sub,
                    player_bow_aiming, climb_slip_frame_lvl, player_climbing,
                    dive_frame_lvl, player_gliding, freefall_air,
                    player_fast_dive, fall_speed, air_fall_ms, ascend_sup, player_fuse_aim);
#endif
    /* submixes: deepest first, including active splitter destinations, so every mix finishes before it folds */
    int order[256], n = 0, depth[256];
    uint8_t visiting[256] = {0};
    for (int i = 0; i < 256; i++) depth[i] = -1;
    for (int i = 1; i < mc && n < 256; i++) if (r->mixes[i].in_use) { mix_depth(r, i, depth, visiting); order[n++] = i; }
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) if (depth[order[b]] > depth[order[a]]) { int t = order[a]; order[a] = order[b]; order[b] = t; }
    for (int a = 0; a < n; a++) {
        mix_effects(r, order[a]);
        const AudrenMixIn *x = &r->mixes[order[a]]; int src = m->offset[order[a]];
        if (x->dest_splitter_id != SPLITTER_UNUSED && x->dest_splitter_id < (uint32_t)m->nsplit) {
            const SplitInfo *s = &m->split[x->dest_splitter_id];
            for (int c = 0; c < x->buffer_count && c < 24; c++) for (int k = c; k < s->ndest; k += x->buffer_count) {
                SplitDest *d = &m->dest[s->ids[k]];
                if (!d->used || !mix_valid(r, d->dest)) continue;
                const float *source=splitter_filter(d,mixbuf(m,src+c),filtered,frames);
                for (int b = 0; b < r->mixes[d->dest].buffer_count && b < 24; b++) accumulate(m, m->offset[d->dest] + b, source, d->vol[b] * x->volume, frames);
            }
        } else if (mix_valid(r, x->dest_mix_id)) {
            for (int c = 0; c < x->buffer_count && c < 24; c++)
                for (int b = 0; b < r->mixes[x->dest_mix_id].buffer_count && b < 24; b++) accumulate(m, m->offset[x->dest_mix_id] + b, mixbuf(m, src + c), x->mix[c][b] * x->volume, frames);
        }
    }
    if (r->mixes[0].in_use) mix_effects(r, 0);
    /* device sink */
    const AudrenSinkIn *sink = NULL;int circular=0;
    for (int i = 0; i < r->param.sink_count; i++) if (r->sinks[i].in_use) {
        if(r->sinks[i].type!=SINK_CIRCULAR){m->sink_address[i]=0;m->sink_size[i]=m->sink_offset[i]=m->sink_old[i]=m->sink_written[i]=0;}
        if (r->sinks[i].type == SINK_DEVICE && !sink) sink = &r->sinks[i];
        else if (r->sinks[i].type == SINK_CIRCULAR){mix_circular_sink(r,i);circular=1;}
    } else {m->sink_address[i]=0;m->sink_size[i]=m->sink_offset[i]=m->sink_old[i]=m->sink_written[i]=0;}
    const int oc = m->channels;
    float *out=m->output_scratch;
    memset(out, 0, sizeof(float) * (size_t)oc * (size_t)frames);
    if (sink && sink->input_count >= 1 && sink->input_count <= 6) {
        if (!(m->reported & (1u << 6))) {
            m->reported |= 1u << 6;
            rt_log("audio: device sink has %u inputs, output %s", sink->input_count, oc == 6 ? "5.1" : "stereo");
        }
        const float gain = host_volume() * atomic_load(&device_volume) * (r->mixes[0].in_use ? r->mixes[0].volume : 1.0f);
        const float *ch[6] = {0};
        float raw[2 * MAX_FRAME];
        for (uint32_t c = 0; c < sink->input_count; c++) if (sink->inputs[c] >= 0 && sink->inputs[c] < m->nbuf) ch[c] = mixbuf(m, sink->inputs[c]);
        for (int k = 0; k < frames; k++) {
            float s[OUT_MAX] = {0};   /* FL FR C LFE RL RR */
            if (sink->input_count >= 6 && oc == 6) {
                for (int c = 0; c < 6; c++) s[c] = ch[c] ? ch[c][k] : 0;
            } else if (sink->input_count >= 6) {   /* 5.1 -> stereo; the LFE is left out, as the Switch's downmix does */
                float ff = sink->downmix_enabled ? sink->downmix[0] : 1.0f, cf = sink->downmix_enabled ? sink->downmix[1] : 0.7071f, sf = sink->downmix_enabled ? sink->downmix[2] : 0.7071f;
                float C = ch[2] ? ch[2][k] : 0;
                s[0] = ff * (ch[0] ? ch[0][k] : 0) + cf * C + sf * (ch[4] ? ch[4][k] : 0);
                s[1] = ff * (ch[1] ? ch[1][k] : 0) + cf * C + sf * (ch[5] ? ch[5][k] : 0);
            } else if (sink->input_count >= 2) { s[0] = ch[0] ? ch[0][k] : 0; s[1] = ch[1] ? ch[1][k] : 0; }
            else s[0] = s[1] = ch[0] ? ch[0][k] : 0;
            raw[2 * k] = s[0] * gain; raw[2 * k + 1] = s[1] * gain;   /* TOTK_AUDIO_DUMP: the front pair before clipping */
            for (int c = 0; c < oc; c++) {
                float x = s[c] * gain;
                out[oc * k + c] = x > 1 ? 1 : x < -1 ? -1 : x;
            }
        }
        sink_dump(raw, frames);
    } else if (!sink && !circular) report_once(m, 5, "no device sink in use", r->param.sink_count);
    level_note(r, m, out, frames);
    output_push(m, out, frames);
}

// ---- IAudioDevice: one output device, stereo or 5.1 (output_channels)
static const char device_name[] = "AudioTvOutput";

static void put_name(const IpcBuffer *b, IpcResponse *rs, int pointer) {
    if (!b->size) return;
    char *dst = ipc_guest(b->addr, b->size);
    size_t n = b->size < sizeof device_name ? b->size : sizeof device_name;
    memset(dst, 0, b->size);
    memcpy(dst, device_name, n);
    if (pointer) rs->xout[rs->nxout++] = (IpcBuffer){b->addr, b->size, b->index};
}

static IpcBuffer out_buffer(const IpcRequest *rq, int *pointer) {
    *pointer = !(rq->nb && rq->b[0].size) && rq->nc && rq->c[0].size;
    return *pointer ? rq->c[0] : rq->nb ? rq->b[0] : (IpcBuffer){0};
}

void audio_device_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    static uint32_t change_event;   // device change events: never signalled, the device does not change
    int pointer;
    switch (rq->cmd) {
    case 0: case 6: case 14: {   // ListAudioDeviceName(Auto), ListAudioOutputDeviceName [13.0.0+]
        IpcBuffer b = out_buffer(rq, &pointer);
        int32_t n = b.size >= 0x100 ? 1 : 0;
        if (n) put_name(&b, rs, pointer);
        IPC_OUT(rs, n);
        return;
    }
    case 1: case 7: {   // SetAudioDeviceOutputVolume(Auto)
        float v = IPC_ARG(rq, float, 0);
        atomic_store(&device_volume, isfinite(v) ? v : 0.0f);
        return;
    }
    case 2: case 8: { float v = atomic_load(&device_volume); IPC_OUT(rs, v); return; }   // GetAudioDeviceOutputVolume(Auto)
    case 3: case 10: case 13: {   // GetActiveAudioDeviceName(Auto), GetActiveAudioOutputDeviceName [13.0.0+]
        IpcBuffer b = out_buffer(rq, &pointer);
        put_name(&b, rs, pointer);
        return;
    }
    case 5: { int32_t n = output_channels(); IPC_OUT(rs, n); return; }   // GetActiveChannelCount
    case 4: case 11: case 12: {   // QueryAudioDeviceSystemEvent, ...InputEvent, ...OutputEvent
        uint32_t ev = __atomic_load_n(&change_event, __ATOMIC_ACQUIRE);
        if (!ev) {
            uint32_t mine = kern_event_new(), expected = 0;
            if (__atomic_compare_exchange_n(&change_event, &expected, mine, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                ev = mine;
            else
                ev = expected;   // the loser's event stays unused (no host-side close yet)
        }
        rs->copy[rs->ncopy++] = kern_event_readable(ev);
        return;
    }
    default: ipc_unimplemented(s, rq);
    }
}
