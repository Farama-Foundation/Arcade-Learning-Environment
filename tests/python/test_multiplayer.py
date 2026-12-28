"""Tests for the multiplayer (MA-ALE) API: modes, act, lives, and guards."""

import pickle

import ale_py
import numpy as np
import pytest
from ale_py import ALEInterface, roms

ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)

MULTIPLAYER_ROMS = [
    "backgammon",
    "boxing",
    "combat",
    "double_dunk",
    "entombed",
    "fishing_derby",
    "flag_capture",
    "ice_hockey",
    "joust",
    "mario_bros",
    "maze_craze",
    "othello",
    "pong",
    "space_invaders",
    "space_war",
    "surround",
    "tennis",
    "video_checkers",
    "warlords",
    "wizard_of_wor",
]
# Paddle games support continuous actions (paddle strengths) and up to 4 players
PADDLE_ROMS = ["pong", "warlords"]
# ROMs without any single-player modes: they start in a multiplayer mode
MULTIPLAYER_ONLY_ROMS = ["combat", "maze_craze"]
SINGLE_PLAYER_CAPABLE_ROMS = [
    rom for rom in MULTIPLAYER_ROMS if rom not in MULTIPLAYER_ONLY_ROMS
]

PADDLE_STEPS = 200
SMOKE_STEPS = 300


def make_ale(game, mode=None, seed=42, **settings):
    ale = ALEInterface()
    ale.setInt("random_seed", seed)
    ale.setFloat("repeat_action_probability", 0.0)
    for key, value in settings.items():
        if isinstance(value, bool):
            ale.setBool(key, value)
        elif isinstance(value, int):
            ale.setInt(key, value)
        else:
            ale.setFloat(key, value)
    ale.loadROM(roms.get_rom_path(game))
    if mode is not None:
        ale.setMode(mode)
    ale.reset_game()
    return ale


def available_modes(game):
    """Maps the number of players to the game's modes for that player count."""
    ale = ALEInterface()
    ale.loadROM(roms.get_rom_path(game))
    return {n: list(ale.getAvailableModes(n)) for n in range(1, 5)}


MODES = {game: available_modes(game) for game in MULTIPLAYER_ROMS}
# Every (game, mode, num_players) for 2+ players
MULTIPLAYER_MODES = [
    pytest.param(game, mode, n, id=f"{game}-mode{mode}-{n}p")
    for game in MULTIPLAYER_ROMS
    for n in (2, 3, 4)
    for mode in MODES[game][n]
]
# The first mode for each (game, num_players) with 2+ players
FIRST_MULTIPLAYER_MODES = [
    pytest.param(game, MODES[game][n][0], n, id=f"{game}-{n}p")
    for game in MULTIPLAYER_ROMS
    for n in (2, 3, 4)
    if MODES[game][n]
]


def random_actions(ale, rng, num_players):
    action_set = ale.getMinimalActionSet()
    return [action_set[i] for i in rng.integers(0, len(action_set), num_players)]


@pytest.fixture
def pong():
    return make_ale("pong")


def test_multiplayer_rom_list_complete():
    """MULTIPLAYER_ROMS must list exactly the ROMs with multiplayer modes."""
    found = []
    for rom in roms.get_all_rom_ids():
        # loading an unsupported ROM ends the process
        if ALEInterface.isSupportedROM(roms.get_rom_path(rom)) is None:
            continue
        ale = ALEInterface()
        ale.loadROM(roms.get_rom_path(rom))
        if any(ale.getAvailableModes(n) for n in (2, 3, 4)):
            found.append(rom)
    assert sorted(found) == sorted(MULTIPLAYER_ROMS)


@pytest.mark.parametrize("game", MULTIPLAYER_ROMS)
def test_mode_lists_disjoint(game):
    """1/2/3/4-player mode lists must not share mode numbers."""
    all_modes = [mode for modes in MODES[game].values() for mode in modes]
    assert len(all_modes) == len(set(all_modes))


@pytest.mark.parametrize("game", MULTIPLAYER_ROMS)
def test_get_available_modes_player_counts(game):
    ale = make_ale(game)
    assert list(ale.getAvailableModes(1)) == list(ale.getAvailableModes())
    assert bool(MODES[game][3]) == (game == "warlords")
    assert MODES[game][2] or MODES[game][4]
    if game in PADDLE_ROMS:
        assert MODES[game][4], "paddle multiplayer games support 4 players"
    else:
        assert MODES[game][4] == [], "joystick games support at most 2 players"
    for invalid in (0, 5, -1):
        with pytest.raises(RuntimeError):
            ale.getAvailableModes(invalid)


@pytest.mark.parametrize("game", MULTIPLAYER_ROMS)
def test_default_mode(game):
    """Games start in a single-player mode unless they have none."""
    ale = make_ale(game)
    if game in MULTIPLAYER_ONLY_ROMS:
        assert MODES[game][1] == []
        assert ale.numPlayersActive() == 2
    else:
        assert ale.numPlayersActive() == 1


@pytest.mark.parametrize("game", MULTIPLAYER_ROMS)
def test_num_players_follows_mode(game):
    ale = make_ale(game)
    for num_players, modes in MODES[game].items():
        for mode in modes:
            ale.setMode(mode)
            assert ale.numPlayersActive() == num_players


@pytest.mark.parametrize("game, mode, num_players", MULTIPLAYER_MODES)
def test_multiplayer_mode_smoke(game, mode, num_players):
    """Every multiplayer mode can be set, reset and played with random actions."""
    ale = make_ale(game, mode)
    assert ale.numPlayersActive() == num_players
    rng = np.random.default_rng(0)
    for _ in range(SMOKE_STEPS):
        rewards = ale.act(random_actions(ale, rng, num_players))
        assert len(rewards) == num_players
        assert len(ale.allLives()) == num_players
        if ale.game_over():
            break


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_act_size_validation(game, mode, num_players):
    ale = make_ale(game, mode)
    with pytest.raises(RuntimeError):
        ale.act([0] * (num_players - 1))
    with pytest.raises(RuntimeError):
        ale.act([0] * (num_players + 1))
    with pytest.raises(RuntimeError):
        ale.act([0] * num_players, [1.0])  # paddle strength size mismatch


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_act_rejects_player_b_actions(game, mode, num_players):
    """Multiplayer actions must use the PLAYER_A action range."""
    ale = make_ale(game, mode)
    with pytest.raises(RuntimeError):
        ale.act([0] * (num_players - 1) + [18])  # 18 == PLAYER_B_NOOP


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_single_act_rejected_in_multiplayer_mode(game, mode, num_players):
    """act(action) only drives player 1, so it must error in multiplayer modes."""
    ale = make_ale(game, mode)
    with pytest.raises(RuntimeError, match="multiplayer mode"):
        ale.act(0)
    with pytest.raises(RuntimeError, match="multiplayer mode"):
        ale.act(0, 0.5)


@pytest.mark.parametrize("game", MULTIPLAYER_ROMS)
def test_lives_api(game):
    ale = make_ale(game)
    for num_players, modes in MODES[game].items():
        if not modes:
            continue
        ale.setMode(modes[0])
        ale.reset_game()
        lives = ale.allLives()
        assert len(lives) == num_players
        if num_players == 1:
            assert ale.lives() == lives[0]
        else:
            with pytest.raises(RuntimeError):
                ale.lives()


def test_two_player_rewards_antisymmetric(pong):
    """Pong is zero-sum: player 2's reward is the negative of player 1's."""
    pong.setMode(pong.getAvailableModes(2)[0])
    pong.reset_game()
    total = np.zeros(2)
    for _ in range(3000):
        rewards = pong.act([3, 3])
        assert rewards[0] == -rewards[1]
        total += rewards
        if pong.game_over():
            break
    assert total[0] != 0, "expected at least one point to be scored"


@pytest.mark.parametrize(
    "game, mode, num_players",
    [p for p in FIRST_MULTIPLAYER_MODES if p.values[0] in PADDLE_ROMS],
)
def test_multiplayer_paddle_strength(game, mode, num_players):
    """Paddle strength must scale movement in multiplayer modes."""

    def ram_after(strengths):
        ale = make_ale(game, mode)
        for _ in range(PADDLE_STEPS):
            ale.act([3] * num_players, strengths)  # RIGHT for every player
        return ale.getRAM().copy()

    full = ram_after([1.0] * num_players)
    full_default = ram_after(None)
    zero = ram_after([0.0] * num_players)
    assert np.array_equal(
        full, full_default
    ), "omitting paddle_strengths must equal strength 1.0"
    assert not np.array_equal(
        full, zero
    ), "strength 0.0 should stop the paddles from moving"


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_multiplayer_state_roundtrip(game, mode, num_players):
    """clone/restoreState must preserve the player count and MP determinism."""
    ale = make_ale(game, mode, repeat_action_probability=0.25)
    rng = np.random.default_rng(0)
    # Sticky actions repeat the last action applied, which is not part of the
    # state (a documented limitation of restoreState). Ending both the steps
    # before the clone and the replayed steps with the same action makes the
    # restored episode independent of it (several, as a sticky action can
    # delay the switch).
    noops = [[ale_py.Action.NOOP] * num_players] * 10
    for _ in range(50):
        ale.act(random_actions(ale, rng, num_players))
    for noop in noops:
        ale.act(noop)
    state = ale.cloneState(include_rng=True)
    actions = [random_actions(ale, rng, num_players) for _ in range(20)] + noops
    first = [list(ale.act(a)) for a in actions]
    ram_first = ale.getRAM().copy()
    ale.restoreState(state)
    assert ale.numPlayersActive() == num_players
    second = [list(ale.act(a)) for a in actions]
    assert first == second
    assert np.array_equal(ram_first, ale.getRAM())


@pytest.mark.parametrize("game", MULTIPLAYER_ONLY_ROMS)
def test_vector_env_rejects_multiplayer_modes(game):
    """The vector env steps with single-player APIs; MP modes must error."""
    pytest.importorskip("gymnasium")
    from ale_py.vector_env import AtariVectorEnv

    with pytest.raises(ValueError, match="single-player"):
        AtariVectorEnv(game=game, num_envs=1)


@pytest.mark.parametrize("game", ["breakout"] + SINGLE_PLAYER_CAPABLE_ROMS)
@pytest.mark.parametrize("frameskip", [1, 4])
def test_single_element_act_matches_act(game, frameskip):
    """In single-player modes act([a], [s]) must be identical to act(a, s).

    Uses sticky actions so the RNG stream is exercised, and random paddle
    strengths so paddle games exercise continuous actions.
    """

    def run(step):
        ale = make_ale(
            game, seed=123, frame_skip=frameskip, repeat_action_probability=0.25
        )
        action_set = ale.getMinimalActionSet()
        rng = np.random.default_rng(0)
        rewards = []
        for _ in range(1000):
            action = action_set[rng.integers(0, len(action_set))]
            strength = float(rng.uniform(0.0, 1.0))
            rewards.append(step(ale, action, strength))
            if ale.game_over():
                ale.reset_game()
        return rewards, ale.getRAM().copy(), ale.getScreen().copy()

    single = run(lambda ale, a, s: ale.act(a, s))
    vector = run(lambda ale, a, s: ale.act([a], [s])[0])
    assert single[0] == vector[0]
    assert np.array_equal(single[1], vector[1])
    assert np.array_equal(single[2], vector[2])


@pytest.mark.parametrize("game", SINGLE_PLAYER_CAPABLE_ROMS)
def test_single_element_act_rejects_player_b_actions(game):
    """The PLAYER_B range is rejected for act(list) in every mode."""
    ale = make_ale(game)
    with pytest.raises(RuntimeError):
        ale.act([18])


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_multiplayer_sound_obs(game, mode, num_players):
    """Multiplayer act must update the audio buffer like single-player act."""
    ale = make_ale(game, mode, sound_obs=True)
    rng = np.random.default_rng(0)
    heard = False
    for _ in range(SMOKE_STEPS):
        ale.act(random_actions(ale, rng, num_players))
        if np.any(ale.getAudio()):
            heard = True
            break
    assert heard, "audio buffer never updated in a multiplayer mode"


# Every configuration PettingZoo's Atari environments create, as
# (environment, game, num_players, mode); mode None selects the first mode for
# num_players. PettingZoo hard-codes Multi-Agent-ALE mode numbers, so these
# must remain valid and select the same game variants.
PETTINGZOO_PONG_MODES = {
    2: {"classic": 4, "two_paddles": 10, "soccer": 14, "foozpong": 19,
        "hockey": 27, "handball": 35, "volleyball": 39, "basketball": 45},
    4: {"classic": 6, "two_paddles": 11, "soccer": 16, "foozpong": 21,
        "hockey": 29, "quadrapong": 33, "handball": 37, "volleyball": 41,
        "basketball": 49},
}  # fmt: skip
PETTINGZOO_CONFIGS = (
    [
        (f"pong-{version}", "pong", n, mode)
        for n, versions in PETTINGZOO_PONG_MODES.items()
        for version, mode in versions.items()
    ]
    + [(name, name, 2, None) for name in (
        "boxing", "double_dunk", "flag_capture", "ice_hockey", "joust",
        "mario_bros", "othello", "space_war", "surround", "tennis",
        "video_checkers", "wizard_of_wor",
    )]  # fmt: skip
    + [("warlords", "warlords", 4, None)]
    + [("combat_plane", "combat", 2, m) for m in (15, 16, 21, 22)]
    + [("combat_tank", "combat", 2, m) for m in (1, 2, 8, 9, 10, 11, 13, 14)]
    + [("entombed_competitive", "entombed", 2, 2)]
    + [("entombed_cooperative", "entombed", 2, 3)]
    + [("maze_craze", "maze_craze", 2, m) for m in (*range(0, 8), *range(44, 48))]
    + [("space_invaders", "space_invaders", 2, m) for m in range(33, 65)]
)
# (RAM address, expected value for a mode) for games whose mode numbers differ
# from the variant in RAM, checked against Multi-Agent-ALE's setMode. (Othello's
# variant byte is overwritten once the game starts, so it can't be checked here.)
MA_ALE_VARIANT_RAM = {
    "pong": (0x96, lambda m: m - 1),
    "space_invaders": (0xDC, lambda m: m - 1),
}


@pytest.mark.parametrize(
    "game, num_players, mode",
    [
        pytest.param(g, n, m, id=f"{env}-{n}p-mode{m}")
        for env, g, n, m in PETTINGZOO_CONFIGS
    ],
)
def test_pettingzoo_configurations(game, num_players, mode):
    """Replays what PettingZoo's ParallelAtariEnv does with each configuration."""
    ale = ALEInterface()
    ale.setFloat("repeat_action_probability", 0.0)
    ale.setInt("random_seed", 0)
    ale.loadROM(roms.get_rom_path(game))
    all_modes = ale.getAvailableModes(num_players)
    if mode is None:
        mode = all_modes[0]
    assert mode in all_modes
    ale.setMode(mode)
    assert ale.numPlayersActive() == num_players
    ale.reset_game()
    if game in MA_ALE_VARIANT_RAM:
        address, variant = MA_ALE_VARIANT_RAM[game]
        assert ale.getRAM()[address - 0x80] == variant(mode)

    action_mapping = np.asarray(ale.getMinimalActionSet())
    rng = np.random.default_rng(0)
    for _ in range(100):
        actions = rng.integers(0, len(action_mapping), num_players, dtype=np.int32)
        rewards = ale.act(action_mapping[actions])
        assert len(rewards) == num_players
        if ale.game_over():
            break
        assert len(ale.allLives()) == num_players


@pytest.mark.parametrize("game", PADDLE_ROMS)
def test_multiplayer_does_not_leak_into_single_player(game):
    """A multiplayer episode must not change later single-player emulation.

    Multiplayer modes drive paddles 2 and 3, which single-player modes never
    touch, so resetting into a single-player mode must restore them.
    """

    def single_player_run(ale):
        ale.setMode(MODES[game][1][0])
        ale.reset_game()
        action_set = ale.getMinimalActionSet()
        rng = np.random.default_rng(1)
        rewards = [
            ale.act(action_set[rng.integers(len(action_set))]) for _ in range(300)
        ]
        return rewards, ale.getRAM().copy(), ale.getScreen().copy()

    fresh = single_player_run(make_ale(game))

    ale = make_ale(game, MODES[game][4][0])
    rng = np.random.default_rng(0)
    for _ in range(300):
        ale.act(random_actions(ale, rng, 4))
    after_multiplayer = single_player_run(ale)

    assert fresh[0] == after_multiplayer[0]
    assert np.array_equal(fresh[1], after_multiplayer[1])
    assert np.array_equal(fresh[2], after_multiplayer[2])


@pytest.mark.parametrize("game", SINGLE_PLAYER_CAPABLE_ROMS)
def test_single_player_state_restores_into_multiplayer_mode(game):
    """A single-player state restored into a multiplayer-mode interface plays as single-player.

    Single-player states carry no multiplayer settings, so restoring one must
    reset them (e.g. a game's two-player flag) rather than keep the current ones.
    """
    ale = make_ale(game)
    action_set = ale.getMinimalActionSet()
    rng = np.random.default_rng(0)
    for _ in range(50):
        ale.act(action_set[rng.integers(len(action_set))])
    state = ale.cloneState()
    actions = [action_set[i] for i in rng.integers(len(action_set), size=100)]
    expected = [ale.act(a) for a in actions], ale.getRAM().copy()

    multi = make_ale(game, (MODES[game][2] or MODES[game][4])[0])
    multi.act([0] * multi.numPlayersActive())
    multi.restoreState(state)
    assert multi.numPlayersActive() == 1
    actual = [multi.act(a) for a in actions], multi.getRAM().copy()
    assert expected[0] == actual[0]
    assert np.array_equal(expected[1], actual[1])


# Behaviour that deliberately differs from Multi-Agent-ALE because MA-ALE has a
# bug there. See "Differences from Multi-Agent-ALE" in
# docs/multi-agent-environments.md.


@pytest.mark.parametrize(
    "mode, num_players",
    [
        pytest.param(mode, n, id=f"mode{mode}-{n}p")
        for n in (1, 2, 3, 4)
        for mode in MODES["warlords"][n]
    ],
)
def test_warlords_every_mode_starts(mode, num_players):
    """Warlords ignores the reset switch for a while after select is pressed.

    Multi-Agent-ALE resets straight after selecting the mode, so every mode
    but mode 1 (the boot mode) stays on the selection screen forever: no
    reward, no elimination, no game over. A started game eliminates a
    player within a few thousand frames of random play.
    """
    ale = make_ale("warlords", mode, frame_skip=4)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        if num_players == 1:
            ale.act(random_actions(ale, rng, 1)[0])
        else:
            ale.act(random_actions(ale, rng, num_players))
        # RAM 0xEE holds a bit per eliminated player
        if ale.game_over() or ale.getRAM()[0xEE - 0x80]:
            return
    pytest.fail(f"warlords mode {mode} never started")


@pytest.mark.parametrize("game", ["mario_bros", "wizard_of_wor"])
def test_eliminated_player_reports_negative_lives(game):
    """A player out of lives while the other plays on reports -1 lives.

    Like Multi-Agent-ALE (and Warlords/Joust here), so PettingZoo, which
    retires an agent once its lives are negative, retires them.
    """
    ale = make_ale(game, MODES[game][2][0], seed=0, frame_skip=4)
    rng = np.random.default_rng(0)
    eliminated_while_playing = False
    history = []
    while not ale.game_over():
        ale.act(random_actions(ale, rng, 2))
        lives = list(ale.allLives())
        history.append(lives)
        assert len(history) < 20000, "episode did not end"
        if not ale.game_over() and min(lives) < 0 and max(lives) > 0:
            eliminated_while_playing = True
        # once eliminated, a player stays eliminated until the game ends
        if not ale.game_over() and len(history) > 1:
            for before, after in zip(history[-2], lives):
                assert not (before < 0 and after >= 0)
    assert eliminated_while_playing
    assert history[0] == [history[0][0]] * 2 and history[0][0] > 0


@pytest.mark.parametrize("game, mode, num_players", FIRST_MULTIPLAYER_MODES)
def test_every_player_controls_the_game(game, mode, num_players):
    """Each player's actions change the emulated game."""
    if game == "backgammon":
        pytest.skip("player 2 only acts once player 1 completes a move")

    def ram_trajectory(idle_player):
        ale = make_ale(game, mode, frame_skip=4)
        rng = np.random.default_rng(1)
        rams = []
        # turn-based games: player 2 only acts once player 1 has moved
        steps = 2000 if game in ("othello", "video_checkers") else 500
        for _ in range(steps):
            actions = random_actions(ale, rng, num_players)
            if idle_player is not None:
                actions[idle_player] = ale_py.Action.NOOP
            ale.act(actions)
            rams.append(ale.getRAM().copy())
            if ale.game_over():
                break
        return np.array(rams)

    everyone = ram_trajectory(None)
    for player in range(num_players):
        idle = ram_trajectory(player)
        assert idle.shape != everyone.shape or not np.array_equal(
            idle, everyone
        ), f"player {player + 1} has no effect"


@pytest.mark.parametrize("reward_min, reward_max", [(0, 1), (-1, 0)])
def test_multiplayer_reward_clipping(reward_min, reward_max):
    """reward_min and reward_max clip each player's reward.

    Multi-Agent-ALE has no such settings: setting them aborts the process.
    """
    mode = MODES["pong"][2][0]
    unclipped = make_ale("pong", mode, frame_skip=4)
    clipped = make_ale(
        "pong", mode, frame_skip=4, reward_min=reward_min, reward_max=reward_max
    )
    rng = np.random.default_rng(0)
    raw_rewards, clipped_rewards = [], []
    while not unclipped.game_over():
        actions = random_actions(unclipped, rng, 2)
        raw_rewards.append(unclipped.act(actions))
        clipped_rewards.append(clipped.act(actions))
    raw = np.array(raw_rewards)
    # every player both wins and loses points, so both limits are exercised
    assert (raw.min(axis=0) == -1).all() and (raw.max(axis=0) == 1).all()
    np.testing.assert_array_equal(clipped_rewards, raw.clip(reward_min, reward_max))


@pytest.mark.parametrize("game", SINGLE_PLAYER_CAPABLE_ROMS)
def test_life_loss_truncation_not_immediate(game):
    """With truncate_on_loss_of_life, an episode must not start truncated."""
    for num_players in range(1, 5):
        for mode in MODES[game][num_players][:4]:
            ale = make_ale(game, mode, truncate_on_loss_of_life=True)
            for _ in range(30):
                assert not ale.game_over(), f"mode {mode}"
                ale.act([0] * num_players)


@pytest.mark.parametrize(
    "game, num_players",
    [
        ("entombed", 2),
        ("mario_bros", 2),
        ("wizard_of_wor", 2),
        ("joust", 2),
        ("space_invaders", 2),
        ("warlords", 3),
        ("warlords", 4),
    ],
)
def test_life_loss_truncation_any_player(game, num_players):
    """Any player losing a life truncates, also from a restored state."""
    mode = MODES[game][num_players][0]
    ale = make_ale(game, mode, frame_skip=4, truncate_on_loss_of_life=True)
    restored = make_ale(game, frame_skip=4, truncate_on_loss_of_life=True)
    restored.restoreState(pickle.loads(pickle.dumps(ale.cloneState())))
    start = ale.allLives()
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        actions = random_actions(ale, rng, num_players)
        assert ale.act(actions) == restored.act(actions)
        lost = any(now < before for now, before in zip(ale.allLives(), start))
        assert ale.game_truncated() == restored.game_truncated() == lost
        if ale.game_over():
            break
    assert lost


@pytest.mark.parametrize("game", SINGLE_PLAYER_CAPABLE_ROMS)
@pytest.mark.parametrize("to_multiplayer", [True, False])
def test_state_roundtrip_with_pending_mode_change(game, to_multiplayer):
    """setMode only takes effect at reset, so states saved before it must
    restore the game being played, not one of the new mode.
    """
    single = MODES[game][1][0]
    multi = (MODES[game][2] or MODES[game][4])[0]
    before, after = (single, multi) if to_multiplayer else (multi, single)
    ale = make_ale(game, before)
    rng = np.random.default_rng(0)
    for _ in range(300):
        ale.act(random_actions(ale, rng, ale.numPlayersActive()))
    ale.setMode(after)
    num_players = ale.numPlayersActive()
    state = pickle.loads(pickle.dumps(ale.cloneState()))
    fresh = make_ale(game)
    fresh.restoreState(state)
    assert fresh.numPlayersActive() == num_players

    actions = [random_actions(ale, rng, num_players) for _ in range(100)]

    def play(interface):
        steps = [(interface.act(a), interface.game_over()) for a in actions]
        return steps, interface.getRAM().tolist()

    expected = play(ale)
    ale.restoreState(state)
    assert play(ale) == expected
    assert play(fresh) == expected


def test_num_players_requires_rom():
    ale = ALEInterface()
    for method in (
        ale.numPlayersActive,
        ale.allLives,
        lambda: ale.getAvailableModes(2),
    ):
        with pytest.raises(RuntimeError, match="ROM not set"):
            method()
