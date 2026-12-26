import pickle
import sys
import warnings
from unittest.mock import patch

import ale_py
import gymnasium
import numpy as np
import pytest
from ale_py.env import AtariEnv
from gymnasium.utils.env_checker import check_env, data_equivalence
from utils import tetris_env, tetris_rom_path  # noqa: F401

_VALID_WARNINGS = [
    "we recommend using a symmetric and normalized space",
    "This will error out when the continuous actions are discretized to illegal action spaces",
    "is out of date. You should consider upgrading to version",
]

REGISTERED_ENVS = [
    env_id
    for env_id, spec in gymnasium.registry.items()
    if spec.entry_point == "ale_py.env:AtariEnv"
]
UNIQUE_GAMES = [
    env_id
    for env_id, spec in gymnasium.registry.items()
    if spec.entry_point == "ale_py.env:AtariEnv" and spec.version == 5
]


def test_roms_register():
    registered_v0_roms = list(filter(lambda env_id: "v0" in env_id, REGISTERED_ENVS))
    assert len(registered_v0_roms) == 124
    registered_no_frameskip_v0_roms = list(
        filter(lambda env_id: "NoFrameskip-v0" in env_id, REGISTERED_ENVS)
    )
    assert len(registered_no_frameskip_v0_roms) == 62
    registered_v4_roms = list(filter(lambda env_id: "v4" in env_id, REGISTERED_ENVS))
    assert len(registered_v4_roms) == 124
    registered_no_frameskip_v4_roms = list(
        filter(lambda env_id: "NoFrameskip-v4" in env_id, REGISTERED_ENVS)
    )
    assert len(registered_no_frameskip_v4_roms) == 62
    registered_v5_roms = list(filter(lambda env_id: "v5" in env_id, REGISTERED_ENVS))
    assert len(registered_v5_roms) == 104
    assert len(REGISTERED_ENVS) == len(registered_v0_roms) + len(
        registered_v4_roms
    ) + len(registered_v5_roms)


@pytest.mark.parametrize("env_id", UNIQUE_GAMES)
@pytest.mark.parametrize("continuous", [True, False])
def test_check_env(env_id, continuous):
    with warnings.catch_warnings(record=True) as caught_warnings:
        env = gymnasium.make(env_id, continuous=continuous).unwrapped
        check_env(env, skip_render_check=True)

        env.close()

    for warning in caught_warnings:
        if not any((snippet in warning.message.args[0]) for snippet in _VALID_WARNINGS):
            raise ValueError(warning.message.args[0])


def test_gym_make(tetris_env):
    assert isinstance(tetris_env, gymnasium.Env)


@pytest.mark.parametrize("tetris_env", [{"render_mode": "rgb_array"}], indirect=True)
def test_gym_render_kwarg(tetris_env):
    tetris_env.reset()
    _, _, _, _, info = tetris_env.step(0)
    assert "rgb" not in info
    rgb_array = tetris_env.render()
    assert isinstance(rgb_array, np.ndarray)
    assert rgb_array.shape[-1] == 3


def test_gym_close_releases_ale(tetris_env):
    # The `human` render mode's window belongs to the ALE interface and is only
    # destroyed with it, so closing the environment has to release the interface.
    tetris_env.reset()
    env = tetris_env.unwrapped
    ale = env.ale
    refcount = sys.getrefcount(ale)

    tetris_env.close()
    assert not hasattr(env, "ale")
    assert sys.getrefcount(ale) == refcount - 1

    # Closing an already closed environment is allowed.
    tetris_env.close()


@pytest.mark.parametrize(
    "tetris_env", [{"max_num_frames_per_episode": 10, "frameskip": 1}], indirect=True
)
def test_gym_truncate_on_max_episode_steps(tetris_env):
    tetris_env.reset()

    is_truncated = False
    for _ in range(9):
        _, _, _, is_truncated, _ = tetris_env.step(0)
    assert not is_truncated
    _, _, _, is_truncated, _ = tetris_env.step(0)
    assert is_truncated


@pytest.mark.parametrize("tetris_env", [{"mode": 0, "difficulty": 0}], indirect=True)
def test_gym_mode_difficulty_kwarg(tetris_env):
    pass


@pytest.mark.parametrize("tetris_env", [{"obs_type": "ram"}], indirect=True)
def test_gym_ram_obs(tetris_env):
    tetris_env.reset()
    obs, _, _, _, _ = tetris_env.step(0)
    space = tetris_env.observation_space

    assert isinstance(space, gymnasium.spaces.Box)
    assert np.all(space.low == 0)
    assert np.all(space.high == 255)
    assert space.shape == (128,)

    assert isinstance(obs, np.ndarray)
    assert np.all(obs >= 0) and np.all(obs <= 255)
    assert obs.shape == (128,)


@pytest.mark.parametrize("tetris_env", [{"obs_type": "grayscale"}], indirect=True)
def test_gym_img_grayscale_obs(tetris_env):
    tetris_env.reset()
    obs, _, _, _, _ = tetris_env.step(0)
    space = tetris_env.observation_space

    assert isinstance(space, gymnasium.spaces.Box)
    assert np.all(space.low == 0)
    assert np.all(space.high == 255)
    assert len(space.shape) == 2
    assert space.dtype == np.uint8

    assert isinstance(obs, np.ndarray)
    assert np.all(obs >= 0) and np.all(obs <= 255)
    assert len(obs.shape) == 2


@pytest.mark.parametrize("tetris_env", [{"obs_type": "rgb"}], indirect=True)
def test_gym_img_rgb_obs(tetris_env):
    tetris_env.reset()
    obs, _, _, _, _ = tetris_env.step(0)
    space = tetris_env.observation_space

    assert isinstance(space, gymnasium.spaces.Box)
    assert np.all(space.low == 0)
    assert np.all(space.high == 255)
    assert len(space.shape) == 3
    assert space.shape[-1] == 3
    assert space.dtype == np.uint8

    assert isinstance(obs, np.ndarray)
    assert len(obs.shape) == 3
    assert np.all(obs >= 0) and np.all(obs <= 255)
    assert obs.shape[-1] == 3


def test_gym_keys_to_action():
    env = gymnasium.make("ALE/MsPacman-v5").unwrapped
    assert len(env._action_set) == len(env.get_keys_to_action())
    for keys, action in env.get_keys_to_action().items():
        assert isinstance(keys, tuple)
        assert all(isinstance(key, str) for key in keys)
        assert action in env.action_space
    env.close()

    env = gymnasium.make("ALE/MsPacman-v5", continuous=True).unwrapped
    with pytest.raises(
        AttributeError,
        match="`get_keys_to_action` can't be provided for this Atari environment as `continuous=True`.",
    ):
        env.get_keys_to_action()
    env.close()


@pytest.mark.parametrize("tetris_env", [{"full_action_space": True}], indirect=True)
def test_gym_action_meaning(tetris_env):
    action_meanings = [
        "NOOP",
        "FIRE",
        "UP",
        "RIGHT",
        "LEFT",
        "DOWN",
        "UPRIGHT",
        "UPLEFT",
        "DOWNRIGHT",
        "DOWNLEFT",
        "UPFIRE",
        "RIGHTFIRE",
        "LEFTFIRE",
        "DOWNFIRE",
        "UPRIGHTFIRE",
        "UPLEFTFIRE",
        "DOWNRIGHTFIRE",
        "DOWNLEFTFIRE",
    ]

    assert tetris_env.unwrapped.get_action_meanings() == action_meanings


@pytest.mark.parametrize("tetris_env", [{"full_action_space": True}], indirect=True)
def test_gym_action_space(tetris_env):
    assert tetris_env.action_space.n == 18


@pytest.mark.parametrize("tetris_env", [{"continuous": True}], indirect=True)
def test_continuous_action_space(tetris_env):
    assert isinstance(tetris_env.action_space, gymnasium.spaces.Box)
    assert len(tetris_env.action_space.shape) == 1
    assert tetris_env.action_space.shape[0] == 3
    np.testing.assert_array_almost_equal(
        tetris_env.action_space.low, np.array([0.0, -np.pi, 0.0])
    )
    np.testing.assert_array_almost_equal(
        tetris_env.action_space.high, np.array([1.0, np.pi, 1.0])
    )


def test_gym_reset_with_infos(tetris_env):
    pack = tetris_env.reset(seed=0)

    assert isinstance(pack, tuple)
    assert len(pack) == 2

    _, info = pack

    assert isinstance(info, dict)
    assert "seeds" in info
    assert "lives" in info
    assert "episode_frame_number" in info
    assert "frame_number" in info


@pytest.mark.parametrize(
    "frameskip", [0, -1, 4.0, (-1, 5), (0, 5), (5, 2), (4, 4), (1, 2, 3)]
)
def test_frameskip_warnings(tetris_rom_path, frameskip):
    with patch("ale_py.roms.Tetris", create=True, new_callable=lambda: tetris_rom_path):
        with pytest.raises(gymnasium.error.Error):
            AtariEnv("Tetris", frameskip=frameskip)


def test_terminal_signal(tetris_env):
    tetris_env.reset()
    while True:
        _, _, terminal, _, _ = tetris_env.step(tetris_env.action_space.sample())
        emulator_terminal = tetris_env.unwrapped.ale.game_over()
        assert emulator_terminal == terminal
        if terminal:
            break


def test_render_exception(tetris_env):
    tetris_env.reset()

    with pytest.raises(TypeError):
        tetris_env.render(mode="human")

    with pytest.raises(TypeError):
        tetris_env.unwrapped.render(mode="human")


def test_gym_compliance(tetris_env):
    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(tetris_env.unwrapped, skip_render_check=True)

    assert len(caught_warnings) == 0, [w.message for w in caught_warnings]


def test_sound_obs():
    env = gymnasium.make("ALE/MsPacman-v5", sound_obs=True)

    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(env.unwrapped, skip_render_check=True)

    assert caught_warnings == [], [caught.message.args[0] for caught in caught_warnings]


@pytest.mark.parametrize("env_id", UNIQUE_GAMES)
def test_clone_restore(env_id, seed=0):
    """Serializing a state, restoring it and serializing again must not change the bytes."""
    env = gymnasium.make(
        "ALE/MontezumaRevenge-v5", frameskip=1, repeat_action_probability=0.0
    )
    env.reset(seed=seed)
    env.action_space.seed(seed)

    for point in range(20):
        before = env.unwrapped.clone_state(include_rng=True).serialize()
        env.unwrapped.restore_state(ale_py.ALEState(before))
        after = env.unwrapped.clone_state(include_rng=True).serialize()

        assert before == after, (
            f"{env_id}: restoring a state and re-cloning it produced a different "
            f"serialization at snapshot point {point}"
        )

        for _ in range(5):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
                break

    env.close()


@pytest.mark.parametrize("use_pickle", (False, True))
def test_clone_pickle_restore_new_env(use_pickle):
    env_a = gymnasium.make(
        "ALE/MontezumaRevenge-v5", frameskip=1, repeat_action_probability=0.0
    )
    env_a.reset()
    for _ in range(10):
        env_a.step(env_a.action_space.sample())

    ram_before = np.array(env_a.unwrapped.ale.getRAM(), dtype=np.uint8)
    if use_pickle:
        state = pickle.loads(pickle.dumps(env_a.unwrapped.ale.cloneState()))
    else:
        state = env_a.unwrapped.ale.cloneState()

    env_b = gymnasium.make(
        "ALE/MontezumaRevenge-v5", frameskip=1, repeat_action_probability=0.0
    )
    env_b.reset()
    env_b.unwrapped.ale.restoreState(state)
    ram_after = np.array(env_b.unwrapped.ale.getRAM(), dtype=np.uint8)

    env_a.close()
    env_b.close()
    np.testing.assert_array_equal(ram_before, ram_after)


@pytest.mark.parametrize("env_id", UNIQUE_GAMES)
def test_restore_reproduces_the_trajectory(env_id):
    """A restored state must replay a fixed action stream exactly as the live state did."""
    env = gymnasium.make(env_id, frameskip=1, repeat_action_probability=0.0)

    seed = np.random.randint(1e6)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    num_initial_steps = np.random.randint(20)
    for _ in range(num_initial_steps):
        env.step(env.action_space.sample())

    snapshot = env.unwrapped.clone_state(include_rng=True)
    actions = [env.action_space.sample() for _ in range(200)]

    def roll():
        trace = []
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(action)
            trace.append((obs, reward, terminated, truncated, info))
            if terminated or truncated:
                break
        return trace

    reference = roll()
    env.unwrapped.restore_state(snapshot)
    replay = roll()
    env.close()

    assert len(reference) == len(replay), (
        f"{env_id}: the restored state ended the episode after {len(replay)} steps, the "
        f"live state after {len(reference)}"
    )

    for step, (ref, alt) in enumerate(zip(reference, replay)):
        assert data_equivalence(ref[1:], alt[1:]), (
            f"{env_id}: (reward, terminated, truncated, info) diverged {step + 1} steps "
            f"after the restore: {ref[1:]} vs {alt[1:]}"
        )
        # First frame after a restore any pixel the emulated frame does not redraw still holds
        # what the pre-restore trajectory left there.
        if step > 0:
            assert data_equivalence(ref[0], alt[0]), (
                f"{env_id}: the observation diverged {step + 1} steps after the restore "
                f"({int((ref[0] != alt[0]).sum())} values differ)"
            )


def test_determinism(
    env_id="ALE/Pong-v5", reset_seed=123, action_seed=123, rollout_length=100
):
    """Check rollout determinism."""
    env_1 = gymnasium.make(env_id)
    env_2 = gymnasium.make(env_id)

    obs_1, info_1 = env_1.reset(seed=reset_seed)
    obs_2, info_2 = env_2.reset(seed=reset_seed)

    assert data_equivalence(obs_1, obs_2)
    assert data_equivalence(info_1, info_2)

    env_1.action_space.seed(action_seed)
    for t in range(rollout_length):
        action = env_1.action_space.sample()

        obs_1, reward_1, terminated_1, truncated_1, info_1 = env_1.step(action)
        obs_2, reward_2, terminated_2, truncated_2, info_2 = env_2.step(action)

        assert data_equivalence(obs_1, obs_2)
        assert data_equivalence(reward_1, reward_2)
        assert data_equivalence(terminated_1, terminated_2)
        assert data_equivalence(truncated_1, truncated_2)
        assert data_equivalence(info_1, info_2)

    env_1.close()
    env_2.close()
