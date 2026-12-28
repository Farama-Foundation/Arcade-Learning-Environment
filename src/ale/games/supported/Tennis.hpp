/* *****************************************************************************
 * The method lives() is based on Xitari's code, from Google Inc.
 *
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

#ifndef __TENNIS_HPP__
#define __TENNIS_HPP__

#include "ale/games/RomSettings.hpp"

namespace ale {

/* RL wrapper for Tennis */
class TennisSettings : public RomSettings {
 public:
  TennisSettings();

  // reset
  void reset() override;

  // is end of game
  bool isTerminal() const override;

  // get the most recently observed reward
  reward_t getReward() const override;
  reward_t getPlayerReward(int player) const override;

  // the rom-name
  const char* rom() const override { return "tennis"; }

  // The md5 checksum of the ROM that this game supports
  const char* md5() const override { return "42cdd6a9e42a3639e190722b8ea3fc51"; }

  // get the available number of modes
  unsigned int getNumModes() const { return 2; }

  // create a new instance of the rom
  RomSettings* clone() const override;

  // is an action part of the minimal set?
  bool isMinimal(const Action& a) const override;

  // process the latest information from ALE
  void step(const stella::System& system) override;

  // saves the state of the rom settings
  void saveState(stella::Serializer& ser) override;

  // loads the state of the rom settings
  void loadState(stella::Deserializer& ser) override;

  // Multiplayer-only state (see RomSettings::saveMultiplayerState)
  void saveMultiplayerState(stella::Serializer& ser) override;
  void loadMultiplayerState(stella::Deserializer& ser) override;
  void resetMultiplayerState() override;

  int lives() override { return 0; }

  // returns a list of mode that the game can be played in
  // in this game, there are 2 available modes
  ModeVect getAvailableModes() override;
  ModeVect getMultiplayerModes(int num_players) override;

  // reads the anti-stalling timeout from the environment settings
  void modifyEnvironmentSettings(stella::Settings& settings) override;

  // set the mode of the game
  // the given mode must be one returned by the previous function
  void setMode(game_mode_t, stella::System& system,
               std::unique_ptr<StellaEnvironmentWrapper> environment) override;

  // returns a list of difficulties that the game can be played in
  // in this game, there are 4 available difficulties
  DifficultyVect getAvailableDifficulties() override;

 private:
  bool m_terminal;
  reward_t m_reward;
  reward_t m_reward_p2;
  int m_prev_delta_points;
  int m_prev_delta_score;
  bool two_player_mode = false;
  // Serve anti-stalling state (two-player modes only): serving players
  // could otherwise stall the game forever by never serving.
  int turn_counter = 0;
  int no_serve_counter = 0;
  int max_turn_time = 0;
};

}  // namespace ale

#endif  // __TENNIS_HPP__
