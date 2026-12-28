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

#ifndef __WIZARDOFWOR_HPP__
#define __WIZARDOFWOR_HPP__

#include "ale/games/RomSettings.hpp"

namespace ale {

/* RL wrapper for Wizard of Wor */
class WizardOfWorSettings : public RomSettings {
 public:
  WizardOfWorSettings();

  // reset
  void reset() override;

  // is end of game
  bool isTerminal() const override;

  // get the most recently observed reward
  reward_t getReward() const override;
  reward_t getPlayerReward(int player) const override;

  // the rom-name
  const char* rom() const override { return "wizard_of_wor"; }

  // The md5 checksum of the ROM that this game supports
  const char* md5() const override { return "7e8aa18bc9502eb57daaf5e7c1e94da7"; }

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

  // In two-player modes the game continues until both players are out of
  // lives, so a player who is out while the other plays on reports -1
  // (eliminated), as Warlords and Joust do.
  int lives() override { return livesOf(m_lives); }
  int getPlayerLives(int player) override {
    return player == 0 ? lives() : livesOf(m_lives_p2);
  }

  // returns a list of mode that the game can be played in
  ModeVect getAvailableModes() override;
  ModeVect getMultiplayerModes(int num_players) override;

  // set the mode of the game
  void setMode(game_mode_t m, stella::System& system,
               std::unique_ptr<StellaEnvironmentWrapper> environment) override;

  // returns a list of difficulties that the game can be played in
  // in this game, there are 2 available difficulties
  DifficultyVect getAvailableDifficulties() override;

 private:
  int livesOf(int lives) const {
    if (isTerminal()) return 0;
    return (is_two_player && lives == 0) ? -1 : lives;
  }

  bool m_terminal;
  reward_t m_reward;
  reward_t m_score;
  int m_lives;
  reward_t m_reward_p2;
  reward_t m_score_p2;
  int m_lives_p2;
  bool is_two_player = false;
};

}  // namespace ale

#endif  // __WIZARDOFWOR_HPP__
