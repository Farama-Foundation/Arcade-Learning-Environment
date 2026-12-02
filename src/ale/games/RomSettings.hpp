/* *****************************************************************************
 * The line 78 is based on Xitari's code, from Google Inc.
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
 *
 * RomSettings.hpp
 *
 * The interface to describe games as RL environments. It provides terminal and
 *  reward information.
 * *****************************************************************************
 */

#ifndef __ROMSETTINGS_HPP__
#define __ROMSETTINGS_HPP__

#include <algorithm>
#include <memory>
#include <stdexcept>

#include "ale/common/Constants.h"
#include "ale/emucore/Serializer.hxx"
#include "ale/emucore/Deserializer.hxx"
#include "ale/emucore/Settings.hxx"
#include "ale/environment/stella_environment_wrapper.hpp"

namespace ale {

namespace stella{
class System;
}

// rom support interface
class RomSettings {
 public:
  RomSettings();

  virtual ~RomSettings() {}

  // reset
  virtual void reset() {}

  // This method is called with the collection of settings that will be used to
  // create the Stella emulator for the environment. Overriders may modify these
  // settings when this is needed for the correct behavior of the ROM in Stella.
  virtual void modifyEnvironmentSettings(stella::Settings& settings) {}

  // is end of game
  virtual bool isTerminal() const = 0;

  // get the most recently observed reward
  virtual reward_t getReward() const = 0;

  // the rom-name
  virtual const char* rom() const = 0;

  // the md5 of the supported ROM version
  virtual const char* md5() const = 0;

  // create a new instance of the rom
  virtual RomSettings* clone() const = 0;

  // is an action part of the minimal set?
  virtual bool isMinimal(const Action& a) const = 0;

  // process the latest information from ALE
  virtual void step(const stella::System& system) = 0;

  // saves the state of the rom settings
  virtual void saveState(stella::Serializer& ser) = 0;

  // loads the state of the rom settings
  virtual void loadState(stella::Deserializer& ser) = 0;

  // is an action legal (default: yes)
  virtual bool isLegal(const Action& a) const;

  // Remaining lives.
  virtual int lives() {
    return isTerminal() ? 0 : 1;
  }

  // Returns a restricted (minimal) set of actions. If not overriden, this is all actions.
  virtual ActionVect getMinimalActionSet();

  // Returns the set of all legal actions
  ActionVect getAllActions();

  // Returns a list of actions that are required to start the game.
  // By default this is an empty list.
  virtual ActionVect getStartingActions();

  // Returns a list of mode that the game can be played in.
  // By default, there is only one available mode.
  virtual ModeVect getAvailableModes();

  // Set the mode of the game. The given mode must be
  // one returned by the previous function.
  virtual void setMode(
      game_mode_t, stella::System& system,
      std::unique_ptr<StellaEnvironmentWrapper> environment);

  // Return the default mode for the game.
  virtual game_mode_t getDefaultMode();

  // Returns a list of difficulties that the game can be played in.
  // By default, there is only one available difficulty.
  virtual DifficultyVect getAvailableDifficulties();

  //two player methods. all fail when on a single player game
  virtual reward_t getRewardP2() const;
  virtual int livesP2();
  virtual ModeVect get2PlayerModes();

  // methods for 4 player games. all raise an error when called by default
  virtual reward_t getRewardP3() const;
  virtual reward_t getRewardP4() const;
  virtual int livesP3();
  virtual int livesP4();
  virtual ModeVect get3PlayerModes();
  virtual ModeVect get4PlayerModes();

  // Multiplayer-only settings state, such as the second player's score or a
  // game's two-player flag. ALEState writes it after the rest of the state and
  // only when the state is of a multiplayer mode, so single-player states keep
  // the format of ALE releases without multiplayer support and can be
  // exchanged with them. When a single-player state is restored,
  // resetMultiplayerState() is called instead of loadMultiplayerState() and
  // must put these fields back to their single-player values.
  virtual void saveMultiplayerState(stella::Serializer&) {}
  virtual void loadMultiplayerState(stella::Deserializer&) {}
  virtual void resetMultiplayerState() {}

  // Indexed per-player accessors (player is 0-based). These dispatch to the
  // per-player methods above so game settings only need to override those.
  // Player 0's lives are lives(), as in single-player modes; players 1-3
  // report their own counter where the game has one, and player 0's otherwise.
  reward_t getReward(int player) const;
  int lives(int player);
  ModeVect getModes(int num_players);

 protected:
  // Helper function that checks if our settings support this given mode.
  bool isModeSupported(game_mode_t m);
};

}  // namespace ale

#endif  // __ROMSETTINGS_HPP__
