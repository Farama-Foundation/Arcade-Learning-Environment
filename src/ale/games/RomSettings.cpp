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
 *
 * RomSettings.cpp
 *
 * The interface to describe games as RL environments. It provides terminal and
 *  reward information.
 * *****************************************************************************
 */

#include "ale/games/RomSettings.hpp"

#include <algorithm>

namespace ale {
using namespace stella;   // System

RomSettings::RomSettings() {}

bool RomSettings::isLegal(const Action& a) const {
  return true;
}

ActionVect RomSettings::getMinimalActionSet() {
  ActionVect actions;
  for (int a = 0; a < PLAYER_B_NOOP; a++) {
    if (isMinimal((Action)a) && isLegal((Action)a)) {
      actions.push_back((Action)a);
    }
  }
  return actions;
}

ActionVect RomSettings::getAllActions() {
  ActionVect actions;
  for (int a = 0; a < PLAYER_B_NOOP; a++) {
    if (isLegal((Action)a)) {
      actions.push_back((Action)a);
    }
  }
  return actions;
}

ActionVect RomSettings::getStartingActions() {
  return ActionVect();
}

ModeVect RomSettings::getAvailableModes() {
  return ModeVect(1, 0);
}

void RomSettings::setMode(game_mode_t m, System&, std::unique_ptr<StellaEnvironmentWrapper>) {
  // By default, 0 is the only available mode
  if (m != 0) {
    throw std::runtime_error("This mode is not currently available for this game");
  }
}

game_mode_t RomSettings::getDefaultMode() {
  // By default, return the first available mode, or 0 if none are listed
  ModeVect available_modes = getAvailableModes();
  if (available_modes.empty()) {
    // Fall back to the fewest players the game supports
    for (int num_players = 2; num_players <= 4 && available_modes.empty(); num_players++) {
      available_modes = getModes(num_players);
    }
  }
  return available_modes.empty() ? 0 : available_modes[0];
}

DifficultyVect RomSettings::getAvailableDifficulties() {
  return DifficultyVect(1, 0);
}

bool RomSettings::isModeSupported(game_mode_t m) {
  auto modes = getAvailableModes();
  return std::find(modes.begin(), modes.end(), m) != modes.end();
}

ModeVect RomSettings::getMultiplayerModes(int) { return {}; }

reward_t RomSettings::getPlayerReward(int player) const {
  if (player != 0) {
    throw std::logic_error("getPlayerReward must be overridden by games with multiplayer modes");
  }
  return getReward();
}

int RomSettings::getPlayerLives(int) { return lives(); }

ModeVect RomSettings::getModes(int num_players) {
  return num_players == 1 ? getAvailableModes() : getMultiplayerModes(num_players);
}

}  // namespace ale
