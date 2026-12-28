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

#include "ale/games/supported/SpaceWar.hpp"

#include "ale/games/RomUtils.hpp"

namespace ale {
using namespace stella;

SpaceWarSettings::SpaceWarSettings() { reset(); }

RomSettings* SpaceWarSettings::clone() const {
  return new SpaceWarSettings(*this);
}

void SpaceWarSettings::step(const System& system) {
  int score = getDecimalScore(0xa7, &system);
  m_reward = score - m_score;
  m_score = score;
  if (is_two_player) {
    // In two-player modes the reward is the score difference, making the
    // game zero-sum between the players.
    int score_p2 = getDecimalScore(0xa8, &system);
    m_reward -= (score_p2 - m_score_p2);
    m_score_p2 = score_p2;
  }
  // Game terminates either when a player gets 10 points or the 10 minute
  // timer expires. The timer counts up every 256 vsyncs, incrementing from 0x74
  // until it wraps around to 0x00. 35840 vsyncs ~= 600 seconds = 10 minutes.
  int timer = readRam(&system, 0x80);
  m_terminal = m_score == 10 || m_score_p2 == 10 || timer == 0;
}

bool SpaceWarSettings::isTerminal() const { return m_terminal; }

reward_t SpaceWarSettings::getReward() const { return m_reward; }

// space war is zero-sum: player 2's reward is the negative of player 1's
reward_t SpaceWarSettings::getPlayerReward(int player) const {
  return player == 0 ? m_reward : -m_reward;
}

bool SpaceWarSettings::isMinimal(const Action& a) const {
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
    case PLAYER_A_UPFIRE:
    case PLAYER_A_RIGHTFIRE:
    case PLAYER_A_LEFTFIRE:
    case PLAYER_A_DOWNFIRE:
    case PLAYER_A_UPRIGHTFIRE:
    case PLAYER_A_UPLEFTFIRE:
    case PLAYER_A_DOWNRIGHTFIRE:
    case PLAYER_A_DOWNLEFTFIRE:
      return true;
    default:
      return false;
  }
}

void SpaceWarSettings::reset() {
  m_reward = 0;
  m_score = 0;
  m_score_p2 = 0;
  m_terminal = false;
}

void SpaceWarSettings::saveState(Serializer& ser) {
  ser.putInt(m_reward);
  ser.putInt(m_score);
  ser.putBool(m_terminal);
}

void SpaceWarSettings::loadState(Deserializer& ser) {
  m_reward = ser.getInt();
  m_score = ser.getInt();
  m_terminal = ser.getBool();
}

// Multiplayer-only state, serialized only in multiplayer states so that
// single-player states keep the historic format (see RomSettings).
void SpaceWarSettings::saveMultiplayerState(Serializer& ser) {
  ser.putInt(m_score_p2);
  ser.putBool(is_two_player);
}

void SpaceWarSettings::loadMultiplayerState(Deserializer& ser) {
  m_score_p2 = ser.getInt();
  is_two_player = ser.getBool();
}

void SpaceWarSettings::resetMultiplayerState() {
  m_score_p2 = 0;
  is_two_player = false;
}

// According to https://atariage.com/manual_html_page.php?SoftwareLabelID=470
// game modes 1-7 are Space War (shooting) games, modes 8-13 are 2-player games
// and 14-17 are 1-player Space Shuttle (docking) games. In modes 1-5 it is not
// possible to obtain score high enough to end the game (10) without input from
// the second player, as player one will run out of missiles that will not be
// replenished. We therefore remove the first five modes but the rest [6-17] are
// valid, with the second (inert) player acting as a distractor when present.
// Two-player modes 1-5 are the Space War shooting games that require a
// second player (see the single-player comment above).
ModeVect SpaceWarSettings::getMultiplayerModes(int num_players) {
  if (num_players != 2) {
    return {};
  }
  return {1, 2, 3, 4, 5};
}

ModeVect SpaceWarSettings::getAvailableModes() {
  return {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
}

void SpaceWarSettings::setMode(
    game_mode_t m, System& system,
    std::unique_ptr<StellaEnvironmentWrapper> environment) {
  if (isModeSupported(m) || (m >= 1 && m <= 5)) {
    is_two_player = (m >= 1 && m <= 5);
    // Press select until the correct mode is reached.
    while (getDecimalScore(0xa7, &system) != static_cast<int>(m)) {
      environment->pressSelect(2);
    }

    // Reset the environment to apply changes.
    environment->softReset();
  } else {
    throw std::runtime_error("This game mode is not supported.");
  }
}

}  // namespace ale
