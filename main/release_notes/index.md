# ALE Release Notes

## v0.12.1

*Released on 2026-08-16 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.12.1) - [PyPI](https://pypi.org/project/ale-py/v0.12.1/)*

<h2>ALE v0.12.1</h2>
<p>This release fixes partial reset for the <code>AtariVectorEnv</code> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4983276970" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/716" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/pull/716/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/716">#716</a>), adds checks for frameskip values (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4841095219" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/710" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/pull/710/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/710">#710</a> and <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5164948385" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/731" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/pull/731/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/731">#731</a>), and documentation on how to start some environments (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4981911798" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/715" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/pull/715/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/715">#715</a>).<br>
Plus, as v0.12.0 was accidentally released outside ROMs installed within the wheels, v0.12.0 on PyPI will be yanked.</p>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.12.0...v0.12.1"><tt>v0.12.0...v0.12.1</tt></a></p>

## ALE v0.12.0

*Released on 2026-05-29 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.12.0) - [PyPI](https://pypi.org/project/ale-py/v0.12.0/)*

<p>This release modernises ALE's build and binding infrastructure, broadens platform support (including running ALE in the browser via WebAssembly), extends the XLA vectoriser to GPUs, and continues to optimise the C++ <code>AtariVectorEnv</code>.</p>
<h3>Bug Fixes and deprecations</h3>
<p>For users using continuous actions, these have been fixed to accurately map both axes correctly, as previously moving down-left would incorrectly take the wrong action (see <a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/638">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/638</a> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/markub3327/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/markub3327">@markub3327</a> for more details).  Additionally, python 3.9 and macos x86_64 have been deprecated in favor of python 3.14 and macos arm64.</p>
<h3>Build system, bindings and AtariVectorEnv</h3>
<ul>
<li><strong>Migrate to <code>scikit-build-core</code></strong> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/644">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/644</a>). This replaces the large, hard-to-maintain <code>setup.py</code> with the modern <code>scikit-build-core</code> backend, simplifying configuration and making cross-compilation (and Windows builds) considerably easier.</li>
<li><strong>Switch from pybind11 to nanobind</strong> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/646">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/646</a>). nanobind is a more modern C++↔Python binding library that produces smaller wheels with lower memory footprint and overhead.</li>
<li><strong>Add WebAssembly support</strong> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/655">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/655</a>). ALE can now be compiled to WASM and distributed as an NPM package / standalone bundle, allowing demos to run directly in the browser without a Python install. An example website is included in <code>docs/wasm/example</code>.</li>
<li><strong>Add XLA GPU support</strong> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/648">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/648</a>). The XLA <code>VectorEnv</code> integration, previously CPU-only, now also runs on GPU for accelerated batched environment execution. Note: GPU XLA requires NumPy 2.X.</li>
<li><strong>Minimise data copies in the vectoriser</strong> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/652">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/652</a>). Reduces observation copies from three down to one (the theoretical minimum) by writing preprocessed observations directly into the output array and, on autoreset, only updating the sub-environments whose episode ended. Memory transfer was the largest bottleneck in the vectoriser. Note: we are still exploring how to optimise the vectoriser's throughput as significant further gains are believed possible.</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.11.2...v0.12.0"><tt>v0.11.2...v0.12.0</tt></a></p>

## ALE v0.11.2

*Released on 2025-07-12 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.11.2) - [PyPI](https://pypi.org/project/ale-py/v0.11.2/)*

<ul>
<li>Fix audio and rendering for Windows and Linux by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/unexploredtest/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/unexploredtest">@unexploredtest</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/628">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/628</a>)</li>
</ul>
<h3>Optimise AtariVectorEnv</h3>
<ul>
<li>Optimising frame stack with contiguous memory by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/618">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/618</a>)</li>
<li>Optimise <code>StateBufferQueue</code> to use Semaphore not mutexes by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/pseudo-rnd-thoughts/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/pseudo-rnd-thoughts">@pseudo-rnd-thoughts</a> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/619">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/619</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.11.1...v0.11.2"><tt>v0.11.1...v0.11.2</tt></a></p>

## ALE v0.11.1

*Released on 2025-05-29 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.11.1) - [PyPI](https://pypi.org/project/ale-py/v0.11.1/)*

<p>In v0.11.0, <code>AtariVectorEnv</code> was added, providing a C++ based vectorizer as an experimental feature.<br>
This release fills out the implementation with many, many bug fixes and adds a couple of features.</p>
<p>See the documentation for using the vector environment and parameters - <a href="https://ale.farama.org/vector-environment/" rel="nofollow">https://ale.farama.org/vector-environment/</a></p>
<h2>Bug fixes for <code>AtariVectorEnv</code></h2>
<ul>
<li>Vector environment wouldn't seed correctly if equal to 0 (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/603">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/603</a>)</li>
<li>Fix the vector continuous action implementations (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/607">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/607</a>)</li>
<li>Terminate an episode if episodic_life is enabled (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/611">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/611</a>)</li>
<li>Correctly end frame skips (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/613">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/613</a>)</li>
<li>For async mode ensure that only the batch size number of results are returned (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/612">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/612</a>)</li>
</ul>
<h2>Features added to <code>AtariVectorEnv</code></h2>
<ul>
<li>Add RGB obs support (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/606">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/606</a>)</li>
<li>Parametrize testing for each ROMs (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/615">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/615</a>)</li>
<li>Add same-step autoreset mode (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/614">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/614</a>)</li>
<li>Add XLA support - experimental feature (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/604">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/604</a>)</li>
</ul>
<h2>Other changes</h2>
<ul>
<li>Remove environment IDs for <code>Deterministic</code> and <code>RAM</code> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/561">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/561</a>)</li>
<li>Change <code>get_keys_to_action</code> from <code>dict[ale_py.Action, tuple[int, ...]</code> to <code>dict[str, tuple[int, ...]]</code> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/608">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/608</a>)</li>
<li>Add Linux ARM64 wheels (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/609">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/609</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.11.0...v0.11.1"><tt>v0.11.0...v0.11.1</tt></a></p>

## ALE v0.11.0

*Released on 2025-04-26 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.11.0) - [PyPI](https://pypi.org/project/ale-py/v0.11.0/)*

<p>This release adds (an experiment) built-in vectorisation environment, available through <code>gymnasium.make_vec("ALE/{game_name}-v5", num_envs)</code> or <code>ale_py.AtariVectorEnv("{rom_name}", num_envs)</code>.</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

envs = gym.make_vec(&quot;ALE/Pong-v5&quot;)
observations, infos = envs.reset()

for i in range(100):
  actions = envs.action_space.sample()
  observations, rewards, terminations, truncations, infos = envs.step(actions)

envs.close()"><pre><span class="pl-k">import</span> <span class="pl-s1">gymnasium</span> <span class="pl-k">as</span> <span class="pl-s1">gym</span>
<span class="pl-k">import</span> <span class="pl-s1">ale_py</span>

<span class="pl-s1">gym</span>.<span class="pl-c1">register_envs</span>(<span class="pl-s1">ale_py</span>)

<span class="pl-s1">envs</span> <span class="pl-c1">=</span> <span class="pl-s1">gym</span>.<span class="pl-c1">make_vec</span>(<span class="pl-s">"ALE/Pong-v5"</span>)
<span class="pl-s1">observations</span>, <span class="pl-s1">infos</span> <span class="pl-c1">=</span> <span class="pl-s1">envs</span>.<span class="pl-c1">reset</span>()

<span class="pl-k">for</span> <span class="pl-s1">i</span> <span class="pl-c1">in</span> <span class="pl-en">range</span>(<span class="pl-c1">100</span>):
  <span class="pl-s1">actions</span> <span class="pl-c1">=</span> <span class="pl-s1">envs</span>.<span class="pl-c1">action_space</span>.<span class="pl-c1">sample</span>()
  <span class="pl-s1">observations</span>, <span class="pl-s1">rewards</span>, <span class="pl-s1">terminations</span>, <span class="pl-s1">truncations</span>, <span class="pl-s1">infos</span> <span class="pl-c1">=</span> <span class="pl-s1">envs</span>.<span class="pl-c1">step</span>(<span class="pl-s1">actions</span>)

<span class="pl-s1">envs</span>.<span class="pl-c1">close</span>()</pre></div>
<p>Vectorisation is a crucial feature of RL to help increase the sample rate of environments through sampling multiple sub-environments at the same time.<br>
<a href="https://gymnasium.farama.org/api/vector/" rel="nofollow">Gymnasium</a> provides a generalised vectorisation capability, however, is relatively slow due its python implementation.<br>
For faster implementations, <a href="https://github.com/sail-sg/envpool">EnvPool</a> provide C++ vectorisation that significantly increase the sample speed but it no longer maintained.<br>
Inspired by the <code>EnvPool</code> implementation, we've implemented an asynchronous vectorisation environment in C++, in particular, the <a href="https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing" rel="nofollow">standard Atari preprocessing</a> including frame skipping, frame stacking, observation resizing, etc.</p>
<p>For full documentation of the vector environment, see <a href="https://ale.farama.org/v0.11.0/vector-environment" rel="nofollow">this page</a>.</p>
<p>We will continue building out this vectorisation to include <a href="https://github.com/openxla/xla">XLA</a> support, improved preprocessing and auto resetting.</p>
<p>As this is an experimental feature, we wish to hear about any bugs, problems or features to add. Raise an issue on GitHub or ask a question on the <a href="https://discord.gg/bnJ6kubTg6" rel="nofollow">Farama Discord server</a>.</p>

## ALE v0.10.2

*Released on 2025-02-14 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.10.2) - [PyPI](https://pypi.org/project/ale-py/v0.10.2/)*

<h3>Fixed performance regression for CPP users</h3>
<p>A single-argument <code>act</code> function was missing, causing the <code>paddle_strength</code> introduced in v0.10.0 to default to zero rather than one. As Gymnasium passed this variable to act, this was only an issue for users directly interacting with <code>ale_interface</code>.  For more details, see <a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/595">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/595</a>.</p>

## ALE v0.10.1

*Released on 2024-09-28 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.10.1) - [PyPI](https://pypi.org/project/ale-py/v0.10.1/)*

<p>Revert change to requirements that <code>numpy &lt; 2.0</code>, now <code>numpy &gt; 1.20</code> and add support for building from source distribution, <code>tar.gz</code> (though not recommended).</p>

## ALE v0.10.0

*Released on 2024-09-24 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.10.0) - [PyPI](https://pypi.org/project/ale-py/v0.10.0/)*

<p>In v0.10, ALE now has its own dedicated website, <a href="https://ale.farama.org/" rel="nofollow">https://ale.farama.org/</a> with Atari's documentation being moved from Gymnasium.</p>
<p>We have moved the project main code from <code>src</code> into <code>src/ale</code> to help incorporate ALE into C++ projects and in the Python API, we have updated <code>get_keys_to_action</code> to work with <code>gymnasium.utils.play</code> by changing the key for no-op from <code>None</code> to the <code>e</code> key.</p>
<p>Furthermore, we have updated the API to support continuous actions by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jjshoots/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jjshoots">@jjshoots</a> and <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/psc-g/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/psc-g">@psc-g</a>, see <a href="https://arxiv.org/pdf/2410.23810" rel="nofollow">https://arxiv.org/pdf/2410.23810</a> for the impact.</p>
<p>Previously, users could interact with the ALE interface with only discrete actions linked to joystick controls, ie:</p>
<ul>
<li>All left actions (<code>LEFTDOWN</code>, <code>LEFTUP</code>, <code>LEFT...</code>) -&gt; paddle left max</li>
<li>All right actions (<code>RIGHTDOWN</code>, <code>RIGHTUP</code>, <code>RIGHT...</code>) -&gt; paddle right max</li>
<li>Up... etc.</li>
<li>Down... etc.</li>
</ul>
<p>However, for games using paddles, this loses the ability to specify non-max values for moving left or right. Therefore, this release adds to both the Python and C++ interfaces the ability to use continuous actions (FYI, this only impacts environments with paddles, otherwise they can't make use of this change).</p>
<h3>C++ interface changes</h3>
<p><em>Old Discrete ALE interface</em></p>
<div class="highlight highlight-source-c++ notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="reward_t ALEInterface::act(Action action)"><pre><span class="pl-c1">reward_t</span> <span class="pl-en">ALEInterface::act</span>(Action action)</pre></div>
<p><em>New Mixed Discrete-Continuous ALE interface</em></p>
<div class="highlight highlight-source-c++ notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="reward_t ALEInterface::act(Action action, float paddle_strength = 1.0)"><pre><span class="pl-c1">reward_t</span> <span class="pl-en">ALEInterface::act</span>(Action action, <span class="pl-k">float</span> paddle_strength = <span class="pl-c1">1.0</span>)</pre></div>
<p>Games where the paddle is not used simply have the <code>paddle_strength</code> parameter ignored.<br>
This mirrors the real-world scenario where you have a paddle connected, but the game doesn't react to it when the paddle is turned.<br>
This maintains backwards compatibility.</p>
<h3>Python interface changes</h3>
<p><em>Old Discrete ALE Python Interface</em></p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="ale.act(action: int)"><pre><span class="pl-s1">ale</span>.<span class="pl-c1">act</span>(<span class="pl-s1">action</span>: <span class="pl-s1">int</span>)</pre></div>
<p><em>New Mixed Discrete-Continuous ALE Python Interface</em></p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="ale.act(action: int, strength: float = 1.0)"><pre><span class="pl-s1">ale</span>.<span class="pl-c1">act</span>(<span class="pl-s1">action</span>: <span class="pl-s1">int</span>, <span class="pl-s1">strength</span>: <span class="pl-s1">float</span> <span class="pl-c1">=</span> <span class="pl-c1">1.0</span>)</pre></div>
<p>The continuous action space is implemented at the Python level within the Gymnasium environment.</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="if continuous:
    # action is expected to be a [2,] array of floats
    x, y = action[0] \* np.cos(action[1]), action[0] \* np.sin(action[1])
    action_idx = self.map_action_idx(
        left_center_right=(
            -int(x &lt; self.continuous_action_threshold)
            + int(x &gt; self.continuous_action_threshold)
        ),
        down_center_up=(
            -int(y &lt; self.continuous_action_threshold)
            + int(y &gt; self.continuous_action_threshold)
        ),
        fire=(action[-1] &gt; self.continuous_action_threshold),
    )
    ale.act(action_idx, action[1])"><pre><span class="pl-k">if</span> <span class="pl-s1">continuous</span>:
    <span class="pl-c"># action is expected to be a [2,] array of floats</span>
    <span class="pl-s1">x</span>, <span class="pl-s1">y</span> <span class="pl-c1">=</span> <span class="pl-s1">action</span>[<span class="pl-c1">0</span>] <span class="pl-c1">\*</span> <span class="pl-s1">np</span>.<span class="pl-c1">cos</span>(<span class="pl-s1">action</span>[<span class="pl-c1">1</span>]), <span class="pl-s1">action</span>[<span class="pl-c1">0</span>] <span class="pl-c1">\*</span> <span class="pl-s1">np</span>.<span class="pl-c1">sin</span>(<span class="pl-s1">action</span>[<span class="pl-c1">1</span>])
    <span class="pl-s1">action_idx</span> <span class="pl-c1">=</span> <span class="pl-s1">self</span>.<span class="pl-c1">map_action_idx</span>(
        <span class="pl-s1">left_center_right</span><span class="pl-c1">=</span>(
            <span class="pl-c1">-</span><span class="pl-en">int</span>(<span class="pl-s1">x</span> <span class="pl-c1">&lt;</span> <span class="pl-s1">self</span>.<span class="pl-c1">continuous_action_threshold</span>)
            <span class="pl-c1">+</span> <span class="pl-en">int</span>(<span class="pl-s1">x</span> <span class="pl-c1">&gt;</span> <span class="pl-s1">self</span>.<span class="pl-c1">continuous_action_threshold</span>)
        ),
        <span class="pl-s1">down_center_up</span><span class="pl-c1">=</span>(
            <span class="pl-c1">-</span><span class="pl-en">int</span>(<span class="pl-s1">y</span> <span class="pl-c1">&lt;</span> <span class="pl-s1">self</span>.<span class="pl-c1">continuous_action_threshold</span>)
            <span class="pl-c1">+</span> <span class="pl-en">int</span>(<span class="pl-s1">y</span> <span class="pl-c1">&gt;</span> <span class="pl-s1">self</span>.<span class="pl-c1">continuous_action_threshold</span>)
        ),
        <span class="pl-s1">fire</span><span class="pl-c1">=</span>(<span class="pl-s1">action</span>[<span class="pl-c1">-</span><span class="pl-c1">1</span>] <span class="pl-c1">&gt;</span> <span class="pl-s1">self</span>.<span class="pl-c1">continuous_action_threshold</span>),
    )
    <span class="pl-s1">ale</span>.<span class="pl-c1">act</span>(<span class="pl-s1">action_idx</span>, <span class="pl-s1">action</span>[<span class="pl-c1">1</span>])</pre></div>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.9.1...v0.10.0"><tt>v0.9.1...v0.10.0</tt></a></p>

## ALE v0.9.1

*Released on 2024-08-01 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.9.1) - [PyPI](https://pypi.org/project/ale-py/v0.9.1/)*

<p>This release adds support for NumPy 2.0 by updating the PyBind 11 version to 2.13.1 used to compile the wheels, see <a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/535">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/535</a> for the changes.</p>
<p>We have added support for users to use their own PyBind version if already installed when compiling</p>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.9.0...v0.9.1"><tt>v0.9.0...v0.9.1</tt></a></p>

## ALE v0.9.0

*Released on 2024-05-20 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.9.0) - [PyPI](https://pypi.org/project/ale-py/v0.9.0/)*

<p>Previously, ALE implemented only a <a href="https://github.com/openai/gym">Gym</a> based environment, however, as Gym is no longer maintained (the last commit was 18 months ago). We have updated <code>ale-py</code> to use <a href="https://github.com/farama-Foundation/gymnasium">Gymnasium</a> <code>&gt;= 1.0.0a1</code> (a maintained fork of Gym) as the sole backend environment implementation. For more information on Gymnasium’s API, see their <a href="https://gymnasium.farama.org/main/introduction/basic_usage/" rel="nofollow">introduction page</a>.</p>
<div class="highlight highlight-source-python notranslate position-relative overflow-auto" data-snippet-clipboard-copy-content="import gymnasium as gym
import ale_py

gym.register_envs(ale_py)  # unnecessary but prevents IDEs from complaining

env = gym.make(&quot;ALE/Pong-v5&quot;, render_mode=&quot;human&quot;)

obs, info = env.reset()
episode_over = False
while not episode_over:
	action = policy(obs)  # replace with actual policy
	obs, reward, terminated, truncated, info = env.step(action)
	episode_over = terminated or truncated
env.close()"><pre><span class="pl-k">import</span> <span class="pl-s1">gymnasium</span> <span class="pl-k">as</span> <span class="pl-s1">gym</span>
<span class="pl-k">import</span> <span class="pl-s1">ale_py</span>

<span class="pl-s1">gym</span>.<span class="pl-c1">register_envs</span>(<span class="pl-s1">ale_py</span>)  <span class="pl-c"># unnecessary but prevents IDEs from complaining</span>

<span class="pl-s1">env</span> <span class="pl-c1">=</span> <span class="pl-s1">gym</span>.<span class="pl-c1">make</span>(<span class="pl-s">"ALE/Pong-v5"</span>, <span class="pl-s1">render_mode</span><span class="pl-c1">=</span><span class="pl-s">"human"</span>)

<span class="pl-s1">obs</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">reset</span>()
<span class="pl-s1">episode_over</span> <span class="pl-c1">=</span> <span class="pl-c1">False</span>
<span class="pl-k">while</span> <span class="pl-c1">not</span> <span class="pl-s1">episode_over</span>:
	<span class="pl-s1">action</span> <span class="pl-c1">=</span> <span class="pl-en">policy</span>(<span class="pl-s1">obs</span>)  <span class="pl-c"># replace with actual policy</span>
	<span class="pl-s1">obs</span>, <span class="pl-s1">reward</span>, <span class="pl-s1">terminated</span>, <span class="pl-s1">truncated</span>, <span class="pl-s1">info</span> <span class="pl-c1">=</span> <span class="pl-s1">env</span>.<span class="pl-c1">step</span>(<span class="pl-s1">action</span>)
	<span class="pl-s1">episode_over</span> <span class="pl-c1">=</span> <span class="pl-s1">terminated</span> <span class="pl-c1">or</span> <span class="pl-s1">truncated</span>
<span class="pl-s1">env</span>.<span class="pl-c1">close</span>()</pre></div>
<p>An important change in this update is that the Atari ROMs are packaged within the PyPI installation such that users no longer require <code>pip install "gym[accept-rom-license]"</code> (AutoROM) or <code>ale-import-roms</code> for downloading or loading ROMs. This should significantly simplify installing Atari for users. For users who wish to load ROMs from an alternative folder, use the <code>ALE_ROM_DIR</code> system environment variable to specify a folder directory.</p>
<p>Importantly, Gymnasium 1.0.0 removes a registration plugin system that ale-py utilises where atari environments would be registered behind the scenes. As a result, projects will need to import <code>ale_py</code>, to register all the atari environments, before an atari environment can be created with <code>gymnasium.make</code>. We understand this will cause annoyance to some users, however, the previous method brought significant complexity behind the scenes that the development team believed caused more issues than help.</p>
<h2>Other changes</h2>
<ul>
<li>Added Python 3.12 support.</li>
<li>Replace interactive exit by <code>sys.exit</code> (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/498">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/498</a>)</li>
<li>Fix C++ documentation example links(<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/501">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/501</a>)</li>
<li>Add support for gcc 13 (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/503">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/503</a>)</li>
<li>Unpin cmake dependency and remove wheel from build system (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/493">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/493</a>)</li>
<li>Add missing imports for cstdint (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/486">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/486</a>)</li>
<li>Allow installing without git (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/492">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/492</a>)</li>
<li>Update to require <code>importlib-resources</code> for &lt; 3.9  (<a href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/491">https://github.com/Farama-Foundation/Arcade-Learning-Environment/pull/491</a>)</li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/compare/v0.8.1...v0.9.0"><tt>v0.8.1...v0.9.0</tt></a></p>

## v0.8.1: Arcade Learning Environment 0.8.1

*Released on 2023-02-17 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.8.1) - [PyPI](https://pypi.org/project/ale-py/v0.8.1/)*

<h3>Added</h3>
<ul>
<li>Added type stubs for the native ALE Python module generated via pybind11. You'll now get type hints in your IDE.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed <code>render_mode</code> attribute on legacy Gym environment (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/younik/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/younik">@younik</a>)</li>
<li>Fixed a bug which could parse invalid ROM names containing numbers, e.g., TicTacToe3D or Pitfall2</li>
<li>Changed the ROM identifier of VideoChess &amp; VideoCube to match VideoCheckers &amp; VideoPinball.<br>
Specifically, the environment ID changed from <code>Videochess</code> -&gt; <code>VideoChess</code> and <code>Videocube</code> -&gt; <code>VideoCube</code>.<br>
Most ROMs had the ID correctly as <code>video_chess.bin</code> and <code>video_cube.bin</code> but for those who didn't you can<br>
simply run <code>ale-import-roms</code> which will automatically correct this for you.</li>
<li>Reverted back to manylinux2014 (glibc 2.17) to better support older operating systems.</li>
</ul>

## v0.8.0: Arcade Learning Environment 0.8.0

*Released on 2022-09-09 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.8.0) - [PyPI](https://pypi.org/project/ale-py/v0.8.0/)*

<h3>Added</h3>
<ul>
<li>Added compliance with the Gym v26 API. This includes multiple breaking changes to the Gym API. See the <a href="https://github.com/openai/gym/releases/tag/0.26.0">Gym release</a> for additional information.</li>
<li>Reworked the ROM plugin API resulting in reduced startup time when importing <code>ale_py.roms</code>.</li>
<li>Added a truncation API to the ALE interface to query whether an episode was truncated or terminated (<code>ale.game_over(with_truncation=true/false)</code> and <code>ale.game_truncated()</code>)</li>
<li>Added proper Gym truncation on max episode frames. This no longer relies on the <code>TimeLimit</code> wrapper with the new truncation API in Gym v26.</li>
<li>Added a setting for truncating on loss-of-life.</li>
<li>Added a setting for clamping rewards.</li>
<li>Added <code>const</code> keywords to attributes in <code>ale::ALEInterface</code> (#457) (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/AlessioZanga/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/AlessioZanga">@AlessioZanga</a>).</li>
<li>Added explicit exports via <code>_\_all_\_</code> in ale-py so linting tools can better detect exports.</li>
<li>Added builds for Python 3.11.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Moved the Gym environment entrypoint from <code>gym.envs.atari:AtariEnv</code> to <code>ale_py.env.gym:AtariEnv</code>. This resolves many issues with the namespace package but does break backwards compatability for some Gym code that relied on the entry point being prefixed with <code>gym.envs.atari</code>.</li>
</ul>

## v0.7.5: Arcade Learning Environment 0.7.5

*Released on 2022-04-18 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.5) - [PyPI](https://pypi.org/project/ale-py/v0.7.5/)*

<h3>Added</h3>
<ul>
<li>Added validation for Gym's frameskip values.</li>
<li>Made ROM loading more robust with module-level <code>_\_getattr_\_</code> and <code>_\_dir_\_</code>.</li>
<li>Added <code>py.typed</code> to the Python module's root directory to support type checkers.</li>
<li>Bumped SDL to v2.0.16.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed Gym render mode metadata. (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/vwxyzjn/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/vwxyzjn">@vwxyzjn</a>)</li>
<li>Fixed Gym warnings about <code>seeding.hash_seed</code> and <code>random.randint</code>.</li>
<li>Fixed build infrastructure issues from the migration to <code>setuptools&gt;=0.61</code>.</li>
</ul>
<h3>Removed</h3>
<ul>
<li>Removed Gym's <code>.render(mode='human')</code>. Gym now uses the <code>render_mode</code> keyword argument in the environment constructor.</li>
</ul>

## v0.7.4: Arcade Learning Environment 0.7.4

*Released on 2022-02-17 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.4) - [PyPI](https://pypi.org/project/ale-py/v0.7.4/)*

<h3>Added</h3>
<ul>
<li>Proper C++ namespacing for the ALE and Stella (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tuero/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tuero">@tuero</a>)</li>
<li>vcpkg manifest. You can now install dependencies via <code>cmake</code>.</li>
<li>Support for the new Gym (0.22) <code>reset</code> API, i.e., the <code>seed</code> and <code>return_info</code> keyword arguments.</li>
<li>Moved cibuildwheel config from Github Actions to pyproject.toml.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed a bug with the terminal signal in ChopperCommand <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1024917498" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/434" data-hovercard-type="issue" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/issues/434/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/434">#434</a></li>
<li>Fixed warnings with <code>importlib-metadata</code> on Python &lt; 3.9.</li>
<li>Reverted the Gym <code>v5</code> defaults to align with the post-DQN literature. That is, moving from a frameskip of 5 -&gt; 4, and full action set -&gt; minimal action set.</li>
</ul>

## v0.7.3: Arcade Learning Environment 0.7.3

*Released on 2021-11-02 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.3) - [PyPI](https://pypi.org/project/ale-py/v0.7.3/)*

<p>This update includes a minor addition that allows users to load ROMs from a directory specified by the environment variable <code>ALE_PY_ROM_DIR</code>.</p>
<h3>Added</h3>
<ul>
<li>Environment variable <code>ALE_PY_ROM_DIR</code> which if specified will search for ROMs in <code>${ALE_PY_ROM_DIR}/\*.bin</code>. (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/joshgreaves/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/joshgreaves">@joshgreaves</a>)</li>
</ul>

## v0.7.2: Arcade Learning Environment 0.7.2

*Released on 2021-10-07 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.2) - [PyPI](https://pypi.org/project/ale-py/v0.7.2/)*

<p>This release includes a bug fix for Windows and Python 3.10 wheels. Note that we no longer build wheels for Python 3.6 which is considered end of life as of December 2021.</p>
<h3>Added</h3>
<ul>
<li>Package Tetris by Colin Hughes. This ROM is made publicly available by the author. This is useful for other open-source packages to be able to unit test against the ALE. (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tfboyd/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tfboyd">@tfboyd</a>)</li>
<li>Python 3.10 prebuilt wheels</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed an issue with <code>isSupportedROM</code> on Windows which was causing incorrect ROM hashes.</li>
</ul>
<h3>Removed</h3>
<ul>
<li>Python 3.6 prebuilt wheels</li>
</ul>

## v0.7.1: Arcade Learning Environment 0.7.1

*Released on 2021-09-29 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.1) - [PyPI](https://pypi.org/project/ale-py/v0.7.1/)*

<p>This release adds some niceties around Gym as well as expands upon some deprecation warnings which may have been confusing. The biggest change in this release is that the Gym environment is now installed to <code>gym.envs.atari:AtariEnv</code> which is now backwards compatible with the previous entry point.</p>
<p>Furthermore, users no longer need to import the ALE when constructing a <code>\*-v5</code> environment. We now use the new Gym environment plugin system for all environments, i.e., <code>v0, v4, v5</code>. Additionally, Gym adds new tools for downloading/installing ROMs. For more info, check out <a href="https://github.com/openai/gym/releases/tag/v0.21.0">Gym's release notes</a>.</p>
<h3>Added</h3>
<ul>
<li>Added <code>ale-import-roms --import-from-pkg {pkg}</code></li>
<li>Use <code>gym.envs.atari</code> as a namespace package to maintain backwards compatability with the <code>AtariEnv</code> entry point.</li>
<li>The ALE now uses Gym's environment plugin system in <code>gym&gt;=0.21</code> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="985771900" data-permission-text="Title is private" data-url="https://github.com/openai/gym/issues/2383" data-hovercard-type="pull_request" data-hovercard-url="/openai/gym/pull/2383/hovercard" href="https://github.com/openai/gym/pull/2383">openai/gym#2383</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="997222701" data-permission-text="Title is private" data-url="https://github.com/openai/gym/issues/2409" data-hovercard-type="pull_request" data-hovercard-url="/openai/gym/pull/2409/hovercard" href="https://github.com/openai/gym/pull/2409">openai/gym#2409</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="998452268" data-permission-text="Title is private" data-url="https://github.com/openai/gym/issues/2411" data-hovercard-type="pull_request" data-hovercard-url="/openai/gym/pull/2411/hovercard" href="https://github.com/openai/gym/pull/2411">openai/gym#2411</a>). Users no longer are required to import <code>ale_py</code> to use a <code>-v5</code> environment.</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Silence unsupported ROMs warning behind <code>ImportError</code>. To view these errors you should now supply the environment variable <code>PYTHONWARNINGS=default::ImportWarning:ale_py.roms</code>.</li>
<li>Reworked ROM error messages to provide more helpful suggestions.</li>
<li>General metadata changes to the Python package.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Add missing <code>std::</code> name qualifier when enabling SDL (@anadrome)</li>
<li>Fixed mandatory kwarg for <code>gym.envs.atari:AtariEnv.clone_state</code>.</li>
</ul>

## v0.7.0: Arcade Learning Environment 0.7.0

*Released on 2021-09-14 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.7.0) - [PyPI](https://pypi.org/project/ale-py/v0.7.0/)*

<p>This release focuses on consolidating the ALE into a cohesive package to reduce fragmentation across the community. To this end, the ALE now distributes native Python wheels, replaces the legacy Atari wrapper in OpenAI Gym, and includes additional features like out-of-the-box SDL support for visualizing your agents.</p>
<p>For a full explainer see our release blog post: <a href="https://brosa.ca/blog/ale-release-v0.7" rel="nofollow">https://brosa.ca/blog/ale-release-v0.7</a>.</p>
<h3>Added</h3>
<ul>
<li>Native support for OpenAI Gym</li>
<li>Native Python interface using pybind11 which results in a speedup for Python workloads as well as proper support for objects like <code>ALEState</code></li>
<li>Python ROM management, e.g., <code>ale-import-roms</code></li>
<li>PyPi Python wheels published as <code>ale-py</code> + we distribute SDL2 for out of the box visualization + audio support</li>
<li><code>isSupportedROM(path)</code> to check if a ROM file is supported by the ALE</li>
<li>Added new games: Atlantis2, Backgammon, BasicMath, Blackjack, Casino, Crossbow, DarkChambers, Earthworld, Entombed, ET, FlagCapture, Hangman, HauntedHouse, HumanCannonball, Klax, MarioBros, MiniatureGolf, Othello, Pacman, Pitfall2, SpaceWar, Superman, Surround, TicTacToe3D, VideoCheckers, VideoChess, VideoCube, WordZapper (thanks <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tkoeppe/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tkoeppe">@tkoeppe</a>)</li>
<li>Added (additional) mode/difficulty settings for: Lost Luggage, Turmoil, Tron Dead Discs, Pong, Mr. Do, King Kong, Frogger, Adventure (thanks <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tkoeppe/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tkoeppe">@tkoeppe</a>)</li>
<li>Added <code>cloneState(include_rng)</code> which will eventually replace <code>cloneSystemState</code> (behind the scenes <code>cloneSystemState</code> is equivalent to <code>cloneState(include_rng=True)</code>).</li>
<li>Added <code>setRAM</code> which can be useful for modifying the environment, e.g., learning a causal model over RAM transitions, altering game dynamics, etc.</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Rewrote SDL support using SDL2 primitives</li>
<li>SDL2 now renders every frame independent of frameskip</li>
<li>SDL2 renders at the proper ROM framerate (added benefit of audio sync support)</li>
<li>Rewrote entire CMake infrastructure which now supports vcpkg natively</li>
<li>C++ minimum version is now C++17</li>
<li>Changed all relative imports to absolute imports</li>
<li>Switched from Travis CI to Github Actions</li>
<li>Allow for paddle controller's min/max setting to be configurable</li>
<li>More robust version handling between C++ &amp; Python distributions</li>
<li>Updated Markdown documentation to replace TeX manual</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed bankswitching type for UA cartridges</li>
<li>Fixed a SwapPort bug in Surround</li>
<li>Fixed multiple bugs in handling invalid ROM files (thanks <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tkoeppe/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tkoeppe">@tkoeppe</a>)</li>
<li>Fixed initialization of TIA static data to make it thread safe (thanks <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tkoeppe/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tkoeppe">@tkoeppe</a>)</li>
<li>Fixed RNG initialization, this was one of the last barriers to making the ALE fully deterministic, we are now fully deterministic</li>
</ul>
<h3>Removed</h3>
<ul>
<li>Removed FIFO interface</li>
<li>Removed RL-GLUE support</li>
<li>Removed ALE CLI interface</li>
<li>Removed Java interface</li>
<li>Removed <code>ALEInterface::load()</code>, <code>ALEInterface::save()</code>. If you require this stack functionality it's easy to implement on your own using <code>ALEInterface::cloneState(include_rng)</code></li>
<li>Removed os-dependent filesystem code in favour of C++17 <code>std::fs</code></li>
<li>Removed human control mode</li>
<li>Removed old makefile build system in favour of CMake</li>
<li>Removed bspf</li>
<li>Removed unused controller types: Driving, Booster, Keyboard</li>
<li>Removed AtariVox</li>
<li>Removed Stella types (e.g., Array) in favour of STL types</li>
<li>Remove Stella debugger</li>
<li>Remove Stella CheatManager</li>
<li>Lots of code cleanups conforming to best practices (thanks <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/tkoeppe/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/tkoeppe">@tkoeppe</a>)</li>
</ul>

## v0.6.1: Arcade Learning Environment 0.6.1

*Released on 2019-11-21 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.6.1) - [PyPI](https://pypi.org/project/ale-py/v0.6.1/)*

<p>This collects a number of minor changes from 0.6.0, spanning about two years.</p>
<h3>Changed</h3>
<ul>
<li>Speedup of up to 30% by optimizing variable types (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/qstanczyk/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/qstanczyk">@qstanczyk</a>)</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed switch fall-through with Gravitar lives detection (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/lespeholt/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/lespeholt">@lespeholt</a>)</li>
</ul>

## v0.6.0: Arcade Learning Environment 0.6.0

*Released on 2017-12-01 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.6.0) - [PyPI](https://pypi.org/project/ale-py/v0.6.0/)*

<p>This is the first release of a brand new version of the ALE, including modes, difficulties, and a dozen new games.</p>
<h3>Added</h3>
<ul>
<li>Support for modes and difficulties in Atari games (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mcmachado/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mcmachado">@mcmachado</a>)</li>
<li>Frame maxpooling as a post-processing option (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/skylian/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/skylian">@skylian</a>)</li>
<li>Added support for: Turmoil, Koolaid, Tron Deadly Discs, Mr. Do, Donkey Kong, Keystone Kapers, Frogger, Sir Lancelot, Laser Gates, Lost Luggage,</li>
<li>Added MD5 list of supported ROMs</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Disabled color averaging by default</li>
<li>Replaced TinyMT with C++11 random</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fixed old color averaging scheme (PR <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="179722215" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/181" data-hovercard-type="issue" data-hovercard-url="/Farama-Foundation/Arcade-Learning-Environment/issues/181/hovercard" href="https://github.com/Farama-Foundation/Arcade-Learning-Environment/issues/181">#181</a>)</li>
<li>Fixed minimal action set in Pong</li>
<li>Fixed termination issues in Q\*Bert</li>
</ul>

## v0.5.2: Arcade Learning Environment 0.5.2

*Released on 2017-08-20 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.5.2) - [PyPI](https://pypi.org/project/ale-py/v0.5.2/)*

<p>This is a minor release of ALE 0.5, meant to reflect a number of bug fixes and PRs that have been added over the last two years. Note that a new major release (0.6) should be released within the next three months.</p>
<h3>Added</h3>
<ul>
<li>Routines for ALEState serialization (@Jragonmiris).</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Enforce flags existence (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mcmachado/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mcmachado">@mcmachado</a>).</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Fix RNG issues introduced in 0.5.0.</li>
<li>Additional bug fixes.</li>
</ul>

## v0.5.1: Arcade Learning Environment 0.5.1

*Released on 2015-10-08 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.5.1) - [PyPI](https://pypi.org/project/ale-py/v0.5.1/)*

<p>This is the official release of the Arcade Learning Environment, version 0.5.1. This version sees bug fixes from 0.5.0, additions to the C++ and Python interfaces, and additional error checking. The interfaces should be considered mostly stable, but are likely to see a few tweaks before version 1.0.</p>
<h3>Added</h3>
<ul>
<li>Added RNG serialization capability.</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Refactored Python getScreenRGB to return unpacked RGB values (<a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/spragunr/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/spragunr">@spragunr</a>).</li>
<li>Sets the default value of the color_averaging flag to be true. It was true by default in previous versions but was changed in 0.5.0. Reverted for backward compatibility.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Bug fixes from ALE 0.5.0.</li>
</ul>

## v0.5.0: Arcade Learning Environment 0.5.0

*Released on 2015-06-23 - [GitHub](https://github.com/Farama-Foundation/Arcade-Learning-Environment/releases/tag/v0.5.0) - [PyPI](https://pypi.org/project/ale-py/v0.5.0/)*

<p>This is the official release of the Arcade Learning Environment, version 0.5.0. This version sees a major code overhaul, including simpler installation, better interfaces, visualization, and optional controller stochasticity. The interfaces should be considered mostly stable, but may see a few tweaks before version 1.0.</p>
<h3>Added</h3>
<ul>
<li>Added action_repeat_stochasticity.</li>
<li>Added sound playback, visualization.</li>
<li>Added screen/sound recording ability.</li>
<li>CMake now available.</li>
<li>Incorporated Benjamin Goodrich's Python interface.</li>
<li>Added examples for shared library, Python, fifo, RL-Glue interfaces.</li>
<li>Incorporated Java agent into main repository.</li>
</ul>
<h3>Changed</h3>
<ul>
<li>Better ALEInterface.</li>
<li>Many other changes.</li>
</ul>
<h3>Fixed</h3>
<ul>
<li>Some game fixes.</li>
</ul>
<h3>Removed</h3>
<ul>
<li>Removed internal controller, now superseded by shared library interface.</li>
<li>Removed the following command-line flags: 'output_file', 'system_reset_steps', 'use_environment_distribution', 'backward_compatible_save', internal agent flags</li>
<li>The flag 'use_starting_actions' was removed and internally its value is always 'true'.</li>
<li>The flag 'disable_color_averaging' was renamed to 'color_averaging' and FALSE is its default value.</li>
</ul>
