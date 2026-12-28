/* *****************************************************************************
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License version 2
 * as published by the Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
 * *****************************************************************************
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

#include "ale/games/supported/Othello.hpp"

#include "ale/games/RomUtils.hpp"

namespace ale {
using namespace stella;

OthelloSettings::OthelloSettings() { reset(); }

RomSettings* OthelloSettings::clone() const {
  return new OthelloSettings(*this);
}

void OthelloSettings::step(const System& system) {
  int white_score = getDecimalScore(0xce, &system);
  int black_score = getDecimalScore(0xd0, &system);
  int score = white_score - black_score;
  m_reward = score - m_score;
  m_score = score;

  // Player indicator is 0xff if white's turn, 0x01 if black's turn, and 0x00
  // if the game is over. Also it is 0x00 in other situations, but only
  // temporarily.
  if (readRam(&system, 0xc0) == 0) {
    ++m_no_input;
  } else {
    m_no_input = 0;
  }

  // The game is over when there are no more valid moves not necessarily when
  // the board is full of counters. We must also wait for the counters to reach
  // their final colour for scoring. We detect this when the turn indicator
  // is 0, signalling no more player input.
  m_terminal = m_no_input > 50;

  // othello is zero-sum between the players
  m_reward_p2 = -m_reward;

  if (two_player_mode) {
    if (m_reward != 0) {
      // the reward is non-zero every time there is a turn change
      turn_same_count = 0;
    }
    turn_same_count += 1;
    // time out the current player's move to disallow stalling
    if (max_turn_time > 0 && turn_same_count >= max_turn_time) {
      unsigned char active_player = readRam(&system, 0xc0);
      if (active_player == 0xff) {
        m_reward = -1;
      } else {
        m_reward_p2 = -1;
      }
      turn_same_count = 0;
    }
  }
}

bool OthelloSettings::isTerminal() const { return m_terminal; }

reward_t OthelloSettings::getReward() const { return m_reward; }

reward_t OthelloSettings::getPlayerReward(int player) const {
  return player == 0 ? m_reward : m_reward_p2;
}

bool OthelloSettings::isMinimal(const Action& a) const {
  switch (a) {
    case PLAYER_A_NOOP:
    case PLAYER_A_FIRE:
    case PLAYER_A_UP:
    case PLAYER_A_RIGHT:
    case PLAYER_A_LEFT:
    case PLAYER_A_DOWN:
    case PLAYER_A_UPRIGHT:
    case PLAYER_A_UPLEFT:
    case PLAYER_A_DOWNRIGHT:
    case PLAYER_A_DOWNLEFT:
      // The joystick is used to move the active square on the board, then
      // fire selects that square. It does not make sense to press fire and
      // move at the same time.
      return true;
    default:
      return false;
  }
}

void OthelloSettings::reset() {
  m_reward = 0;
  m_reward_p2 = 0;
  m_score = 0;
  m_terminal = false;
  m_no_input = 0;
  turn_same_count = 0;
}

void OthelloSettings::saveState(Serializer& ser) {
  ser.putInt(m_reward);
  ser.putInt(m_score);
  ser.putBool(m_terminal);
  ser.putInt(m_no_input);
}

void OthelloSettings::loadState(Deserializer& ser) {
  m_reward = ser.getInt();
  m_score = ser.getInt();
  m_terminal = ser.getBool();
  m_no_input = ser.getInt();
}

// Multiplayer-only state, serialized only in multiplayer states so that
// single-player states keep the historic format (see RomSettings).
void OthelloSettings::saveMultiplayerState(Serializer& ser) {
  ser.putInt(m_reward_p2);
  ser.putInt(turn_same_count);
  ser.putBool(two_player_mode);
}

void OthelloSettings::loadMultiplayerState(Deserializer& ser) {
  m_reward_p2 = ser.getInt();
  turn_same_count = ser.getInt();
  two_player_mode = ser.getBool();
}

void OthelloSettings::resetMultiplayerState() {
  m_reward_p2 = 0;
  turn_same_count = 0;
  two_player_mode = false;
}

// According to https://atariage.com/manual_html_page.php?SoftwareLabelID=931
// The left difficulty switch must be kept in position 'b' for normal gameplay,
// whilst the right difficulty switch determines whether white (player) or black
// (computer) makes the first move.
DifficultyVect OthelloSettings::getAvailableDifficulties() {
  return {0, 2};
}

// According to https://atariage.com/manual_html_page.php?SoftwareLabelID=931
// there are three one player game modes which set the skill level as
// beginner, intermediate and expert.
ModeVect OthelloSettings::getAvailableModes() {
  return {0, 1, 2};
}

// Mode 4 is the two-player game. It keeps Multi-Agent-ALE's numbering, the
// variant value in RAM 0xde, whereas the single-player modes 0-2 are ALE's
// historic numbering (variant - 1).
ModeVect OthelloSettings::getMultiplayerModes(int num_players) {
  if (num_players != 2) {
    return {};
  }
  return {4};
}

void OthelloSettings::setMode(
    game_mode_t m, System& system,
    std::unique_ptr<StellaEnvironmentWrapper> environment) {
  if (m < 3 || m == 4) {
    two_player_mode = (m == 4);
    // The single-player modes are numbered variant - 1, the two-player mode
    // by the variant itself.
    unsigned char target = two_player_mode ? 3 : m;
    // Read the mode we are currently in.
    unsigned char mode = readRam(&system, 0xde) - 1;

    // Press select until the correct mode is reached.
    while (mode != target) {
      environment->pressSelect(2);
      mode = readRam(&system, 0xde) - 1;
    }

    // Reset the environment to apply changes.
    environment->softReset();
  } else {
    throw std::runtime_error("This game mode is not supported.");
  }
}

void OthelloSettings::modifyEnvironmentSettings(Settings& settings) {
  max_turn_time = settings.getInt("max_turn_time");
  if (max_turn_time == -1) {
    // times out a stalled move after 10 seconds by default
    const int DEFAULT_STALL_LIMIT = 60 * 10;
    max_turn_time = DEFAULT_STALL_LIMIT;
  }
}

}  // namespace ale
