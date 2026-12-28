/* *****************************************************************************
 * A.L.E (Arcade Learning Environment)
 * Copyright (c) 2009-2013 by Yavar Naddaf, Joel Veness, Marc G. Bellemare and
 *   the Reinforcement Learning and Artificial Intelligence Laboratory
 * Released under the GNU General Public License; see License.txt for details.
 *
 * Based on: Stella  --  "An Atari 2600 VCS Emulator"
 * Copyright (c) 1995-2007 by Bradford W. Mott and the Stella team
 *
 * *****************************************************************************
 */

#include <algorithm>
#include "ale/environment/ale_state.hpp"

#include <cassert>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

#include "ale/emucore/System.hxx"
#include "ale/emucore/Event.hxx"
#include "ale/emucore/Deserializer.hxx"
#include "ale/emucore/Serializer.hxx"
#include "ale/emucore/Random.hxx"
#include "ale/common/Constants.h"
#include "ale/games/RomSettings.hpp"

namespace ale {
using namespace stella;   // System, Event, Deserializer, Serializer, Random

/** Default constructor - loads settings from system */
ALEState::ALEState()
    : m_paddle_min(PADDLE_MIN),
      m_paddle_max(PADDLE_MAX),
      m_frame_number(0),
      m_episode_frame_number(0),
      m_mode(0),
      m_difficulty(0),
      m_num_players(1) {
        startGame();
        for (int i = 0; i < 4; i++) {
          m_paddle[i] = PADDLE_DEFAULT_VALUE;
        }
      }

ALEState::ALEState(const ALEState& rhs, const std::string& serialized)
    : m_paddle_min(rhs.m_paddle_min),
      m_paddle_max(rhs.m_paddle_max),
      m_frame_number(rhs.m_frame_number),
      m_episode_frame_number(rhs.m_episode_frame_number),
      m_serialized_state(serialized),
      m_mode(rhs.m_mode),
      m_difficulty(rhs.m_difficulty),
      m_num_players(rhs.m_num_players),
      m_num_started_players(rhs.m_num_started_players),
      m_start_lives(rhs.m_start_lives) {
        for (int i = 0; i < 4; i++) {
          m_paddle[i] = rhs.m_paddle[i];
        }
      }

// Sentinel marking the multiplayer (v2) serialization format. Negative so it
// can never collide with the first field of the legacy format, which was a
// (positive) paddle position.
static constexpr int kStateFormatV2 = -0x0A1E0002;

ALEState::ALEState(const std::string& serialized) {
  Deserializer des(serialized);
  try {
    int first = des.getInt();
    if (first == kStateFormatV2) {
      for (int i = 0; i < 4; i++) {
        this->m_paddle[i] = des.getInt();
      }
      this->m_frame_number = des.getInt();
      this->m_episode_frame_number = des.getInt();
      this->m_mode = des.getInt();
      this->m_difficulty = des.getInt();
      this->m_num_players = des.getInt();
      this->m_num_started_players = des.getInt();
      if (m_num_players < 1 || m_num_players > 4 || m_num_started_players < 1 ||
          m_num_started_players > 4) {
        throw "invalid number of players";
      }
      for (int& lives : this->m_start_lives) {
        lives = des.getInt();
      }
    } else {
      // Legacy (pre-multiplayer) format: two paddle values, no player count.
      this->m_paddle[0] = first;
      this->m_paddle[1] = des.getInt();
      this->m_paddle[2] = PADDLE_DEFAULT_VALUE;
      this->m_paddle[3] = PADDLE_DEFAULT_VALUE;
      this->m_frame_number = des.getInt();
      this->m_episode_frame_number = des.getInt();
      this->m_mode = des.getInt();
      this->m_difficulty = des.getInt();
      this->m_num_players = 1;
      startGame();
    }
    this->m_serialized_state = des.getString();
    this->m_paddle_min = des.getInt();
    this->m_paddle_max = des.getInt();
  } catch (const char*) {
    // The Deserializer reports truncated or corrupt data by throwing a C string.
    throw std::runtime_error("Failed to deserialize ALEState; the data is truncated or corrupt");
  }
}

/** Restores ALE to the given previously saved state. */
void ALEState::load(OSystem* osystem, RomSettings* settings, Random* rng, std::string md5,
                    const ALEState& rhs) {
  assert(rhs.m_serialized_state.length() > 0);

  // Deserialize the stored string into the emulator state
  Deserializer deser(rhs.m_serialized_state);

  // A failed load leaves the emulator partially restored, so it must not pass silently.
  const char* incompatible =
      "Failed to restore emulator state; it may be corrupted, or have been saved by an "
      "incompatible ALE version or for a different ROM";
  if (!osystem->console().system().loadState(md5, deser)) {
    throw std::runtime_error(incompatible);
  }
  try {
    settings->loadState(deser);
    bool rng_included = deser.getBool();
    if (rng_included) {
      rng->loadState(deser);
    }
    // Multiplayer-only settings follow the historic format (see save()).
    if (rhs.m_num_started_players > 1) {
      settings->loadMultiplayerState(deser);
    } else {
      settings->resetMultiplayerState();
    }
  } catch (const char*) {
    // The Deserializer reports truncated or corrupt data by throwing a C string.
    throw std::runtime_error(incompatible);
  }

  // Copy over other member variables
  for (int i = 0; i < 4; i++) {
    m_paddle[i] = rhs.m_paddle[i];
  }
  m_paddle_min = rhs.m_paddle_min;
  m_paddle_max = rhs.m_paddle_max;
  m_frame_number = rhs.m_frame_number;
  m_episode_frame_number = rhs.m_episode_frame_number;
  m_mode = rhs.m_mode;
  m_difficulty = rhs.m_difficulty;
  m_num_players = rhs.m_num_players;
  m_num_started_players = rhs.m_num_started_players;
  m_start_lives = rhs.m_start_lives;

  // Paddles 2 and 3 are only driven by multiplayer actions, so restoring a
  // single-player state must also undo any multiplayer play before it (the
  // paddle events are not part of the state). In single-player use they are
  // already in this state, so this changes nothing there.
  if (m_num_started_players == 1) {
    releaseMultiplayerPaddles(osystem->event());
  }
}

ALEState ALEState::save(OSystem* osystem, RomSettings* settings, std::optional<Random*> rng,
                        std::string md5) {
  // Use the emulator's built-in serialization to save the state
  Serializer ser;

  osystem->console().system().saveState(md5, ser);
  settings->saveState(ser);
  ser.putBool(rng.has_value());
  if (rng.has_value()) {
    rng.value()->saveState(ser);
  }
  // Multiplayer-only settings go last, and only in states of multiplayer games, so that
  // single-player states are identical to those of releases without
  // multiplayer support.
  if (m_num_started_players > 1) {
    settings->saveMultiplayerState(ser);
  }

  // Now make a copy of this state, also storing the emulator serialization
  return ALEState(*this, ser.get_str());
}

void ALEState::incrementFrame(int steps /* = 1 */) {
  m_frame_number += steps;
  m_episode_frame_number += steps;
}

void ALEState::resetEpisodeFrameNumber() { m_episode_frame_number = 0; }

std::string ALEState::serialize() {
  Serializer ser;

  if (this->m_num_players == 1 && this->m_num_started_players == 1) {
    // Single-player states keep the legacy format, so they are byte-identical
    // to (and exchangeable with) those of releases without multiplayer support.
    // Paddles 2 and 3 are only driven in multiplayer modes.
    ser.putInt(this->m_paddle[0]);
    ser.putInt(this->m_paddle[1]);
    ser.putInt(this->m_frame_number);
    ser.putInt(this->m_episode_frame_number);
    ser.putInt(this->m_mode);
    ser.putInt(this->m_difficulty);
  } else {
    ser.putInt(kStateFormatV2);
    for (int i = 0; i < 4; i++) {
      ser.putInt(this->m_paddle[i]);
    }
    ser.putInt(this->m_frame_number);
    ser.putInt(this->m_episode_frame_number);
    ser.putInt(this->m_mode);
    ser.putInt(this->m_difficulty);
    ser.putInt(this->m_num_players);
    ser.putInt(this->m_num_started_players);
    for (int lives : this->m_start_lives) {
      ser.putInt(lives);
    }
  }
  ser.putString(this->m_serialized_state);
  ser.putInt(this->m_paddle_min);
  ser.putInt(this->m_paddle_max);

  return ser.get_str();
}

/* ***************************************************************************
 *  Calculates the Paddle resistance, based on the given x val
 * ***************************************************************************/
int ALEState::calcPaddleResistance(int x_val) {
  return x_val; // this is different from the original stella implemebtation
}

void ALEState::resetPaddles(Event* event) {
  int paddle_default = (m_paddle_min + m_paddle_max) / 2;
  if (m_num_started_players == 1) {
    // Single-player modes only drive paddles 0 and 1. Paddles 2 and 3 are put
    // back to their power-on state (resistance 0, as the Event constructor
    // sets it) rather than centred: their resistance changes what paddle games
    // read from INPT2/INPT3, so a multiplayer episode played earlier on this
    // interface must not leak into single-player emulation.
    setPaddle(event, paddle_default, 0);
    setPaddle(event, paddle_default, 1);
    releaseMultiplayerPaddles(event);
  } else {
    // Multiplayer modes centre all four paddles, matching Multi-Agent-ALE.
    for (int i = 0; i < 4; i++) {
      setPaddle(event, paddle_default, i);
    }
  }
}

void ALEState::releaseMultiplayerPaddles(Event* event) {
  m_paddle[2] = PADDLE_DEFAULT_VALUE;
  m_paddle[3] = PADDLE_DEFAULT_VALUE;
  event->set(Event::PaddleTwoResistance, 0);
  event->set(Event::PaddleThreeResistance, 0);
}

void ALEState::setPaddle(Event* event, int paddle_val, int paddle_num) {
  m_paddle[paddle_num] = paddle_val;

  // Compute the "resistance" (this is for vestigal clarity)
  int resistance = calcPaddleResistance(paddle_val);

  Event::Type paddle_resists[] = {
    Event::PaddleZeroResistance,
    Event::PaddleOneResistance,
    Event::PaddleTwoResistance,
    Event::PaddleThreeResistance
  };
  // Update the events with the new resistances
  event->set(paddle_resists[paddle_num], resistance);
}

void ALEState::setPaddleLimits(int paddle_min_val, int paddle_max_val) {
  m_paddle_min = paddle_min_val;
  m_paddle_max = paddle_max_val;
  // Don't update paddle positions as this will send an event. Wait for next
  // paddle update and the positions will be clamped to the new min/max.
}

namespace {
// The switches held by each PLAYER_A action, indexed by the action value.
enum Switch { UP = 1, DOWN = 2, LEFT = 4, RIGHT = 8, FIRE = 16 };
constexpr int kActionSwitches[] = {
    0, FIRE, UP, RIGHT, LEFT, DOWN,
    UP | RIGHT, UP | LEFT, DOWN | RIGHT, DOWN | LEFT,
    UP | FIRE, RIGHT | FIRE, LEFT | FIRE, DOWN | FIRE,
    UP | RIGHT | FIRE, UP | LEFT | FIRE, DOWN | RIGHT | FIRE, DOWN | LEFT | FIRE};

int switchesOf(int action) {
  return action >= PLAYER_A_NOOP && action <= PLAYER_A_DOWNLEFTFIRE ? kActionSwitches[action] : 0;
}
}  // namespace

void ALEState::applyPaddle(Event* event, int player, int action, float strength) {
  static constexpr Event::Type kFire[] = {Event::PaddleZeroFire, Event::PaddleOneFire,
                                          Event::PaddleTwoFire, Event::PaddleThreeFire};
  const int held = switchesOf(action);
  int delta = 0;
  if (held & RIGHT) delta = static_cast<int>(-PADDLE_DELTA * fabs(strength));
  else if (held & LEFT) delta = static_cast<int>(PADDLE_DELTA * fabs(strength));

  setPaddle(event, std::min(std::max(m_paddle[player] + delta, m_paddle_min), m_paddle_max), player);
  if (held & FIRE) event->set(kFire[player], 1);
  if (action == RESET) event->set(Event::ConsoleReset, 1);
}

void ALEState::applyJoystick(Event* event, int player, int action) {
  static constexpr Event::Type kEvents[2][5] = {
      {Event::JoystickZeroUp, Event::JoystickZeroDown, Event::JoystickZeroLeft,
       Event::JoystickZeroRight, Event::JoystickZeroFire},
      {Event::JoystickOneUp, Event::JoystickOneDown, Event::JoystickOneLeft,
       Event::JoystickOneRight, Event::JoystickOneFire}};
  const int held = switchesOf(action);
  for (int i = 0; i < 5; i++) {
    if (held & (1 << i)) event->set(kEvents[player][i], 1);
  }
  if (action == RESET) event->set(Event::ConsoleReset, 1);
}

void ALEState::pressSelect(Event* event) {
  resetKeys(event);
  event->set(Event::ConsoleSelect, 1);
}

void ALEState::setDifficultySwitches(Event* event, unsigned int value) {
  // The difficulty switches stay in their position from time step to time step.
  // This means we don't call resetKeys() when setting their values.
  event->set(Event::ConsoleLeftDifficultyA, value & 1);
  event->set(Event::ConsoleLeftDifficultyB, !(value & 1));
  event->set(Event::ConsoleRightDifficultyA, (value & 2) >> 1);
  event->set(Event::ConsoleRightDifficultyB, !((value & 2) >> 1));
}

/* ***************************************************************************
    Function resetKeys
    Unpresses all control-relevant keys
 * ***************************************************************************/
void ALEState::resetKeys(Event* event) {
  event->set(Event::ConsoleReset, 0);
  event->set(Event::ConsoleSelect, 0);
  event->set(Event::JoystickZeroFire, 0);
  event->set(Event::JoystickZeroUp, 0);
  event->set(Event::JoystickZeroDown, 0);
  event->set(Event::JoystickZeroRight, 0);
  event->set(Event::JoystickZeroLeft, 0);
  event->set(Event::JoystickOneFire, 0);
  event->set(Event::JoystickOneUp, 0);
  event->set(Event::JoystickOneDown, 0);
  event->set(Event::JoystickOneRight, 0);
  event->set(Event::JoystickOneLeft, 0);

  // also reset paddle fire
  event->set(Event::PaddleZeroFire, 0);
  event->set(Event::PaddleOneFire, 0);
  event->set(Event::PaddleTwoFire, 0);
  event->set(Event::PaddleThreeFire, 0);

  // Set the difficulty switches accordingly for this time step.
  setDifficultySwitches(event, m_difficulty);
}

bool ALEState::equals(ALEState& rhs) {
  return (rhs.m_serialized_state == this->m_serialized_state &&
          std::equal(rhs.m_paddle,rhs.m_paddle+4,this->m_paddle) &&
          rhs.m_frame_number == this->m_frame_number &&
          rhs.m_episode_frame_number == this->m_episode_frame_number &&
          rhs.m_mode == this->m_mode &&
          rhs.m_difficulty == this->m_difficulty &&
          rhs.m_num_players == this->m_num_players &&
          rhs.m_num_started_players == this->m_num_started_players &&
          rhs.m_start_lives == this->m_start_lives);
}

}  // namespace ale
