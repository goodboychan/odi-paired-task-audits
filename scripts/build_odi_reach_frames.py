"""Replay one paired FetchReach start from the committed follow-up traces and render it.

Outputs (paper/odi2026/poster/assets/reach_frames/): still frames of the FP32 arm and the
device arm at the poster's steps, a side-by-side GIF of the whole episode, a labelled
filmstrip for the project page, and a manifest that records the start selected, the
distances per frame and the replay check.

Differential arm: after every replayed action the simulator's achieved gripper position
must equal the position the trace recorded at that step; the run halts otherwise. The
environment id and the success radius are read from the artifact-family configuration.

Run inside the MuJoCo environment:

    MUJOCO_GL=egl .venv_mujoco/bin/python scripts/build_odi_reach_frames.py
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'paper/odi2026/poster/assets/reach_frames'
SOURCES = {
    'config': 'configs/iclr27_e21_fetchreach_artifact_family_v1.json',
    'fp32_trace': 'data/iclr27/action_timing_intervention_v1/cohort_v2/0/trace.jsonl',
    'device_trace': 'data/iclr27/action_timing_intervention_v1/cohort_v2/1/trace.jsonl',
    'fp32_result': 'data/iclr27/action_timing_intervention_v1/cohort_v2/0/result.json',
    'device_result': 'data/iclr27/action_timing_intervention_v1/cohort_v2/1/result.json',
}
POSTER_STEPS = (0, 10, 50)
STILL_SIZE = (720, 540)
GIF_SIZE = (400, 300)
GIF_FPS = 10
GIF_HOLD_LAST = 15
CAMERA = {'distance': 1.05, 'azimuth': 160.0, 'elevation': -22.0, 'lookat': [1.32, 0.75, 0.5]}
GOAL_MARKER_SCALE = 2.5
COLORS = {'fp32': (28, 78, 128), 'device': (217, 72, 15)}
LABELS = {'fp32': 'FP32 policy', 'device': 'Hailo-8 artifact'}
REPLAY_TOLERANCE_M = 1e-6
FONT = ROOT / '.venv_mujoco/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf'


def require(condition, message):
    if not condition:
        raise SystemExit('build_odi_reach_frames: ' + message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_trace(key):
    episodes = {}
    with open(ROOT / SOURCES[key]) as handle:
        for line in handle:
            row = json.loads(line)
            episodes.setdefault(row['episode_seed'], []).append(row)
    for rows in episodes.values():
        rows.sort(key=lambda r: r['step'])
        require([r['step'] for r in rows] == list(range(len(rows))), 'trace steps are not contiguous')
    return episodes


def select_start(device, success_m):
    """The failing start whose final distance is the median of the failing starts (upper median)."""
    failing = {seed: rows[-1]['distance'] for seed, rows in device.items() if rows[-1]['distance'] >= success_m}
    require(failing, 'no failing start in the device arm')
    order = sorted(failing, key=lambda s: (failing[s], s))
    return order[len(order) // 2], len(failing)


def replay(env, mujoco, rows, capture_steps):
    """Replay the recorded actions from the recorded initial state; return frames and the worst position error."""
    u = env.unwrapped
    env.reset(seed=0)
    state = rows[0]['initial_state']
    u.data.qpos[:] = state['qpos']
    u.data.qvel[:] = state['qvel']
    mujoco.mj_forward(u.model, u.data)
    u.goal = np.array(state['goal'], dtype=np.float64)
    frames = {0: env.render()}
    worst = 0.0
    distances = [float(rows[0]['initial_distance'])]
    for k, row in enumerate(rows):
        obs, _, _, _, _ = env.step(np.asarray(row['action'], dtype=np.float32))
        err = float(np.max(np.abs(obs['achieved_goal'] - np.asarray(row['achieved_goal']))))
        worst = max(worst, err)
        distances.append(float(row['distance']))
        if k + 1 in capture_steps:
            frames[k + 1] = env.render()
    return frames, worst, distances


def label(image, arm, step, distance_cm, font_px):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(image).convert('RGB')
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(FONT), font_px)
    color = COLORS[arm]
    w, h = im.size
    border = max(3, font_px // 6)
    draw.rectangle([0, 0, w - 1, h - 1], outline=color, width=border)
    draw.rectangle([border, border, w - border - 1, border + int(font_px * 1.7)], fill=color)
    draw.text((border + font_px // 2, border + int(font_px * 0.3)), LABELS[arm], fill=(255, 255, 255), font=font)
    text = 'step %2d   %.1f cm to goal' % (step, distance_cm)
    tw = draw.textlength(text, font=font)
    draw.rectangle([border, h - border - int(font_px * 1.7), border + tw + font_px, h - border - 1], fill=(255, 255, 255))
    draw.text((border + font_px // 2, h - border - int(font_px * 1.45)), text, fill=color, font=font)
    return im


def main():
    try:
        import gymnasium as gym
        import gymnasium_robotics
        import imageio
        import mujoco
        from PIL import Image
    except ImportError as exc:
        raise SystemExit('build_odi_reach_frames: run with .venv_mujoco/bin/python (%s)' % exc)
    gym.register_envs(gymnasium_robotics)
    config = json.loads((ROOT / SOURCES['config']).read_text())
    env_id = config['environment']['id'] if isinstance(config['environment'], dict) else config['environment']
    success_m = float(config['environment']['success_distance_m']) if isinstance(config['environment'], dict) else float(config['success_distance_m'])
    for key in ('fp32_result', 'device_result'):
        result = json.loads((ROOT / SOURCES[key]).read_text())
        require(result['complete'], key + ' incomplete')
    fp32, device = read_trace('fp32_trace'), read_trace('device_trace')
    require(set(fp32) == set(device), 'the two arms do not share their starts')
    seed, n_failing = select_start(device, success_m)
    horizon = len(device[seed])
    require(horizon == 50 and len(fp32[seed]) == 50, 'episode length is not 50')

    frames, errors, distances = {}, {}, {}
    for size in (STILL_SIZE, GIF_SIZE):
        env = gym.make(env_id, render_mode='rgb_array', width=size[0], height=size[1], default_camera_config=CAMERA)
        u = env.unwrapped
        site = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_SITE, 'target0')
        require(site >= 0, 'goal site target0 not found')
        u.model.site_size[site] = u.model.site_size[site] * GOAL_MARKER_SCALE
        steps = set(POSTER_STEPS) if size == STILL_SIZE else set(range(horizon + 1))
        for arm, rows in (('fp32', fp32[seed]), ('device', device[seed])):
            f, worst, d = replay(env, mujoco, rows, steps)
            frames[(arm, size)] = f
            errors[(arm, size)] = worst
            distances[arm] = d
            require(worst <= REPLAY_TOLERANCE_M, 'replay of %s departs from the trace by %.3g m' % (arm, worst))
        env.close()
    final = {arm: distances[arm][-1] for arm in ('fp32', 'device')}
    require(final['device'] >= success_m > final['fp32'], 'selected start is not an FP32 success and device failure')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob('*'):
        old.unlink()
    files = {}
    for arm in ('fp32', 'device'):
        for step in POSTER_STEPS:
            name = '%s_step%02d.png' % (arm, step)
            Image.fromarray(frames[(arm, STILL_SIZE)][step]).save(OUT_DIR / name, optimize=True)
            files[name] = {'arm': arm, 'step': step, 'distance_cm': round(100 * distances[arm][step], 2)}
    # labelled filmstrip for the project page: one row per arm, the poster's steps
    strip_rows = []
    for arm in ('fp32', 'device'):
        strip_rows.append(np.concatenate([np.asarray(label(frames[(arm, STILL_SIZE)][s], arm, s, 100 * distances[arm][s], 30)) for s in POSTER_STEPS], axis=1))
    Image.fromarray(np.concatenate(strip_rows, axis=0)).save(OUT_DIR / 'filmstrip.png', optimize=True)
    # side-by-side GIF of the whole episode
    gif_frames = []
    for step in range(horizon + 1):
        pair = [np.asarray(label(frames[(arm, GIF_SIZE)][step], arm, step, 100 * distances[arm][step], 18)) for arm in ('fp32', 'device')]
        gif_frames.append(np.concatenate(pair, axis=1))
    gif_frames.extend([gif_frames[-1]] * GIF_HOLD_LAST)
    imageio.mimsave(OUT_DIR / 'reach_fp32_vs_artifact.gif', gif_frames, duration=1000 / GIF_FPS, loop=0)
    manifest = {
        'environment': env_id, 'success_distance_m': success_m, 'horizon': horizon,
        'selection': {'rule': 'device-arm failing start (final distance >= success radius) with the upper-median final distance; ties by seed',
                      'episode_seed': seed, 'failing_starts': n_failing, 'starts': len(device)},
        'final_distance_cm': {arm: round(100 * v, 2) for arm, v in final.items()},
        'distance_cm_per_step': {arm: [round(100 * v, 2) for v in distances[arm]] for arm in ('fp32', 'device')},
        'replay_max_abs_error_m': {'%s_%dx%d' % (arm, size[0], size[1]): errors[(arm, size)] for (arm, size) in errors},
        'replay_tolerance_m': REPLAY_TOLERANCE_M,
        'poster_steps': list(POSTER_STEPS), 'camera': CAMERA, 'goal_marker_scale': GOAL_MARKER_SCALE,
        'still_size': list(STILL_SIZE), 'gif': {'size_per_arm': list(GIF_SIZE), 'fps': GIF_FPS, 'hold_last_frames': GIF_HOLD_LAST},
        'renderer': {'mujoco': mujoco.__version__, 'gymnasium_robotics': gymnasium_robotics.__version__, 'gl': os.environ.get('MUJOCO_GL', ''), 'python': platform.python_version()},
        'sources': {k: {'path': v, 'sha256': sha256(ROOT / v)} for k, v in SOURCES.items()},
        'files': files,
    }
    for name in ('filmstrip.png', 'reach_fp32_vs_artifact.gif'):
        manifest['files'][name] = {}
    for name, info in manifest['files'].items():
        info['sha256'] = sha256(OUT_DIR / name)
        info['bytes'] = (OUT_DIR / name).stat().st_size
    (OUT_DIR / 'reach_frames_manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    print('seed %d (%d failing of %d starts); final distance fp32 %.1f cm, device %.1f cm; replay max error %.2e m' % (
        seed, n_failing, len(device), 100 * final['fp32'], 100 * final['device'], max(errors.values())))
    for name, info in sorted(manifest['files'].items()):
        print('  %-28s %7.1f KB' % (name, info['bytes'] / 1024))


if __name__ == '__main__':
    main()
